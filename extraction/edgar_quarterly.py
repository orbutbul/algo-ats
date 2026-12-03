"""SEC EDGAR quarterly fundamentals collector (Code 33 inputs).

Pulls XBRL companyfacts, resolves revenue/EPS/income via a depth-aware
fallback chain, and writes a queryable DuckDB store with resume-safe
incremental upserts.

Examples
--------
Smoke-test a handful of names::

    python -m extraction.edgar_quarterly --tickers AAPL,MSFT,NVDA,JPM --limit 4

Backfill from a ticker file (one symbol per line), stopping cleanly on Ctrl-C::

    python -m extraction.edgar_quarterly --tickers-file universe.txt

Force re-fetch of previously OK rows::

    python -m extraction.edgar_quarterly --tickers-file universe.txt --force

Queryable outputs (default ``database/edgar_quarterly.duckdb``):

- ``quarterly`` — one row per ticker × fiscal quarter
- ``ingest_status`` — per-ticker outcome / missing-data group
- views ``v_missing_groups``, ``v_code33_ready``
"""

from __future__ import annotations

import argparse
import gzip
import json
import signal
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import duckdb

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

DATABASE_DIR = Path("database")
DEFAULT_DB_PATH = DATABASE_DIR / "edgar_quarterly.duckdb"
DEFAULT_CACHE_DIR = DATABASE_DIR / "cache" / "edgar_companyfacts"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

# SEC fair-access: keep well under 10 req/s.
DEFAULT_MIN_INTERVAL_S = 0.15

# XBRL duration buckets (days). Quarters only — excludes YTD / annual.
QUARTER_DAYS = (70, 100)

# Prefer primary forms; amendments still accepted with later `filed`.
PREFERRED_FORMS = ("10-Q", "10-K", "20-F", "40-F", "6-K", "10-Q/A", "10-K/A", "20-F/A")

USER_AGENT = "AlgoATS/0.1 (edgar_quarterly; research; contact: orbutbul@gmail.com)"

# ---------------------------------------------------------------------------
# Tag fallback chains
# Priority order is the *tie-break* when two tags have equal quarterly depth.
# The resolver still picks the tag with the most unique quarterly period ends.
# ---------------------------------------------------------------------------

REVENUE_TAGS: tuple[str, ...] = (
    # ASC 606 (post-2018) — most common for product/SaaS issuers
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    # Classic commercial / retail
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    # Generic catch-all (often wins on depth for older series)
    "Revenues",
    # Sector-specific
    "InterestAndDividendIncomeOperating",  # banks
    "PremiumsEarnedNet",  # insurance
    "RegulatedAndUnregulatedOperatingRevenue",  # utilities
    "HealthCareOrganizationRevenue",
    "OilAndGasRevenue",
    "RevenueMineralSales",
    "TotalRevenuesAndOtherIncome",
)

EPS_TAGS: tuple[str, ...] = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasic",
)

NI_TAGS: tuple[str, ...] = (
    "NetIncomeLoss",
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "NetIncomeLossAvailableToCommonStockholdersDiluted",
    "ProfitLoss",
)

GP_TAGS: tuple[str, ...] = (
    "GrossProfit",
)

OI_TAGS: tuple[str, ...] = (
    "OperatingIncomeLoss",
)

UNIT_PREF = {
    "revenue": ("USD",),
    "ni": ("USD",),
    "gp": ("USD",),
    "oi": ("USD",),
    "eps": ("USD/shares", "pure", "USD"),
}


# ---------------------------------------------------------------------------
# HTTP + interrupt
# ---------------------------------------------------------------------------

_stop_requested = False


def _install_signal_handlers() -> None:
    def _handler(signum, frame):  # noqa: ANN001
        global _stop_requested
        _stop_requested = True
        print(f"\n[stop] signal {signum} received — finishing current ticker then exiting…", flush=True)

    signal.signal(signal.SIGINT, _handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handler)


class RateLimiter:
    def __init__(self, min_interval_s: float = DEFAULT_MIN_INTERVAL_S) -> None:
        self.min_interval_s = min_interval_s
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        gap = self.min_interval_s - (now - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.monotonic()


def http_get_bytes(url: str, limiter: RateLimiter | None = None, timeout: float = 90.0) -> bytes:
    if limiter is not None:
        limiter.wait()
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Encoding": "gzip, deflate",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        enc = (resp.headers.get("Content-Encoding") or "").lower()
        if "gzip" in enc or data[:2] == b"\x1f\x8b":
            try:
                data = gzip.decompress(data)
            except OSError:
                pass
        return data


# ---------------------------------------------------------------------------
# Ticker → CIK map
# ---------------------------------------------------------------------------

def load_ticker_cik_map(
    limiter: RateLimiter | None = None,
    cache_path: Path | None = None,
) -> dict[str, str]:
    """Return ``{TICKER: zero_padded_cik}`` from SEC company_tickers.json."""
    cache_path = cache_path or (DEFAULT_CACHE_DIR / "company_tickers.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    raw: bytes | None = None
    if cache_path.exists() and (time.time() - cache_path.stat().st_mtime) < 7 * 86400:
        raw = cache_path.read_bytes()
    else:
        raw = http_get_bytes(TICKER_MAP_URL, limiter=limiter)
        cache_path.write_bytes(raw)
    payload = json.loads(raw)
    out: dict[str, str] = {}
    for row in payload.values():
        sym = str(row.get("ticker") or "").upper().strip()
        if not sym:
            continue
        out[sym] = str(row["cik_str"]).zfill(10)
    return out


# ---------------------------------------------------------------------------
# XBRL fact selection
# ---------------------------------------------------------------------------

def _parse_day(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def _duration_days(fact: dict[str, Any]) -> int | None:
    start = _parse_day(fact.get("start"))
    end = _parse_day(fact.get("end"))
    if start is None or end is None:
        return None
    return (end - start).days


def is_quarter_fact(fact: dict[str, Any]) -> bool:
    """True for ~one-quarter duration facts (excludes YTD / annual / 9-month)."""
    days = _duration_days(fact)
    if days is not None:
        return QUARTER_DAYS[0] <= days <= QUARTER_DAYS[1]
    # Instant facts (EPS sometimes) may omit start — accept Q* fiscal period.
    fp = str(fact.get("fp") or "")
    return fp.startswith("Q") and fact.get("end") is not None


def _form_rank(form: str | None) -> int:
    if not form:
        return 99
    try:
        return PREFERRED_FORMS.index(form)
    except ValueError:
        return 50


def _pick_unit(units: dict[str, list], preferred: tuple[str, ...]) -> str | None:
    for pref in preferred:
        if pref in units:
            return pref
    # fallback: largest series
    if not units:
        return None
    return max(units.items(), key=lambda kv: len(kv[1]))[0]


@dataclass
class SeriesPick:
    tag: str
    unit: str
    by_end: dict[date, dict[str, Any]] = field(default_factory=dict)

    @property
    def n_quarters(self) -> int:
        return len(self.by_end)


def collect_quarter_points(
    gaap: dict[str, Any],
    tag: str,
    unit_prefs: tuple[str, ...],
) -> SeriesPick | None:
    node = gaap.get(tag)
    if not node:
        return None
    units = node.get("units") or {}
    unit = _pick_unit(units, unit_prefs)
    if unit is None:
        return None
    best: dict[date, dict[str, Any]] = {}
    for fact in units.get(unit, []):
        if fact.get("val") is None:
            continue
        if not is_quarter_fact(fact):
            continue
        end = _parse_day(fact.get("end"))
        if end is None:
            continue
        form = fact.get("form")
        # Keep filings we understand; still allow unknown forms as weak candidates.
        filed = _parse_day(fact.get("filed")) or date.min
        cand = {
            "val": float(fact["val"]),
            "start": _parse_day(fact.get("start")),
            "end": end,
            "fp": fact.get("fp"),
            "fy": fact.get("fy"),
            "form": form,
            "filed": filed,
            "frame": fact.get("frame"),
            "accn": fact.get("accn"),
        }
        prev = best.get(end)
        if prev is None:
            best[end] = cand
            continue
        # Later filing wins (captures 10-Q/A restatements). Tie-break on form rank.
        prev_filed = prev.get("filed") or date.min
        if filed > prev_filed or (
            filed == prev_filed and _form_rank(form) < _form_rank(prev.get("form"))
        ):
            best[end] = cand
    if not best:
        return None
    return SeriesPick(tag=tag, unit=unit, by_end=best)


def resolve_best_series(
    gaap: dict[str, Any],
    tags: tuple[str, ...],
    unit_prefs: tuple[str, ...],
    min_quarters: int = 1,
) -> SeriesPick | None:
    """Legacy helper: single tag with max quarterly depth (tie-break = chain order)."""
    best: SeriesPick | None = None
    best_rank = 10**9
    for rank, tag in enumerate(tags):
        pick = collect_quarter_points(gaap, tag, unit_prefs)
        if pick is None or pick.n_quarters < min_quarters:
            continue
        if best is None:
            best, best_rank = pick, rank
            continue
        if pick.n_quarters > best.n_quarters or (
            pick.n_quarters == best.n_quarters and rank < best_rank
        ):
            best, best_rank = pick, rank
    return best


@dataclass
class StitchedSeries:
    """Per-period values resolved through a priority fallback chain."""

    by_end: dict[date, dict[str, Any]]
    primary_tag: str | None
    tag_counts: dict[str, int]

    @property
    def n_quarters(self) -> int:
        return len(self.by_end)

    @property
    def tag(self) -> str | None:
        return self.primary_tag


def stitch_series(
    gaap: dict[str, Any],
    tags: tuple[str, ...],
    unit_prefs: tuple[str, ...],
) -> StitchedSeries | None:
    """For each period end, take the first tag in ``tags`` that has a quarterly fact.

    This beats pure "deepest tag wins": AAPL's long ``SalesRevenueNet`` history
    otherwise shadows newer ASC-606 tags and leaves recent quarters empty.
    """
    picks: list[SeriesPick] = []
    for tag in tags:
        pick = collect_quarter_points(gaap, tag, unit_prefs)
        if pick is not None and pick.n_quarters:
            picks.append(pick)
    if not picks:
        return None

    ends: set[date] = set()
    for p in picks:
        ends.update(p.by_end)

    by_end: dict[date, dict[str, Any]] = {}
    tag_counts: dict[str, int] = {}
    for end in ends:
        for p in picks:
            fact = p.by_end.get(end)
            if fact is None:
                continue
            row = dict(fact)
            row["tag"] = p.tag
            by_end[end] = row
            tag_counts[p.tag] = tag_counts.get(p.tag, 0) + 1
            break

    primary = None
    if tag_counts:
        # Prefer the tag that supplied the most points; tie-break by chain order.
        def _key(item: tuple[str, int]) -> tuple[int, int]:
            tag, n = item
            try:
                rank = tags.index(tag)
            except ValueError:
                rank = 999
            return (-n, rank)

        primary = sorted(tag_counts.items(), key=_key)[0][0]
    return StitchedSeries(by_end=by_end, primary_tag=primary, tag_counts=tag_counts)


# ---------------------------------------------------------------------------
# Row assembly
# ---------------------------------------------------------------------------

@dataclass
class ExtractResult:
    ticker: str
    cik: str
    rows: list[dict[str, Any]]
    status: str
    detail: str
    revenue_tag: str | None = None
    eps_tag: str | None = None
    ni_tag: str | None = None
    gp_tag: str | None = None
    oi_tag: str | None = None
    facts_bytes: int = 0

    @property
    def n_quarters(self) -> int:
        return len(self.rows)


def extract_from_companyfacts(
    ticker: str,
    cik: str,
    payload: dict[str, Any],
    facts_bytes: int = 0,
) -> ExtractResult:
    gaap = (payload.get("facts") or {}).get("us-gaap") or {}
    if not gaap:
        # IFRS filers
        gaap = (payload.get("facts") or {}).get("ifrs-full") or {}

    rev = stitch_series(gaap, REVENUE_TAGS, UNIT_PREF["revenue"])
    eps = stitch_series(gaap, EPS_TAGS, UNIT_PREF["eps"])
    ni = stitch_series(gaap, NI_TAGS, UNIT_PREF["ni"])
    gp = stitch_series(gaap, GP_TAGS, UNIT_PREF["gp"])
    oi = stitch_series(gaap, OI_TAGS, UNIT_PREF["oi"])

    missing_bits: list[str] = []
    if rev is None:
        missing_bits.append("no_revenue")
    if eps is None:
        missing_bits.append("no_eps")
    if ni is None:
        missing_bits.append("no_ni")
    # GP/OI are optional for Code 33 (NPM can use NI/revenue; OI is bonus).

    if rev is None and eps is None and ni is None:
        return ExtractResult(
            ticker=ticker,
            cik=cik,
            rows=[],
            status="no_fundamentals",
            detail="no revenue/EPS/NI quarterly facts under known tags",
            facts_bytes=facts_bytes,
        )

    # Union of period ends from primary series.
    ends: set[date] = set()
    for series in (rev, eps, ni, gp, oi):
        if series:
            ends.update(series.by_end)

    rows: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc)
    for end in sorted(ends):
        r = rev.by_end.get(end) if rev else None
        e = eps.by_end.get(end) if eps else None
        n = ni.by_end.get(end) if ni else None
        g = gp.by_end.get(end) if gp else None
        o = oi.by_end.get(end) if oi else None
        # Prefer metadata from revenue, else NI, else EPS.
        meta = r or n or e or g or o or {}
        revenue = r["val"] if r else None
        net_income = n["val"] if n else None
        gross_profit = g["val"] if g else None
        operating_income = o["val"] if o else None
        diluted_eps = e["val"] if e else None
        npm = None
        if revenue not in (None, 0) and net_income is not None:
            npm = net_income / revenue
        op_margin = None
        if revenue not in (None, 0) and operating_income is not None:
            op_margin = operating_income / revenue
        rows.append(
            {
                "ticker": ticker,
                "cik": cik,
                "period_end": end,
                "period_start": meta.get("start"),
                "fiscal_year": meta.get("fy"),
                "fiscal_period": meta.get("fp"),
                "filed": meta.get("filed") if meta.get("filed") != date.min else None,
                "form": meta.get("form"),
                "revenue": revenue,
                "revenue_tag": (r or {}).get("tag"),
                "diluted_eps": diluted_eps,
                "eps_tag": (e or {}).get("tag"),
                "net_income": net_income,
                "ni_tag": (n or {}).get("tag"),
                "gross_profit": gross_profit,
                "gp_tag": (g or {}).get("tag"),
                "operating_income": operating_income,
                "oi_tag": (o or {}).get("tag"),
                "npm": npm,
                "op_margin": op_margin,
                "fetched_at": now,
            }
        )

    if rev is None:
        status = "no_revenue"
        detail = ",".join(missing_bits) or "no_revenue"
    elif eps is None and ni is None:
        status = "no_earnings"
        detail = "revenue present but no EPS/NI"
    elif eps is None:
        status = "ok_no_eps"  # NI may still allow NPM
        detail = "missing diluted/basic EPS tags; NI present" if ni else "missing EPS"
    else:
        status = "ok"
        detail = ""
        if gp is None:
            detail = "ok_no_gross_profit"
        if oi is None:
            detail = (detail + "|ok_no_operating_income").strip("|")
        if rev and len(rev.tag_counts) > 1:
            stitched = ",".join(f"{k}:{v}" for k, v in sorted(rev.tag_counts.items()))
            detail = (detail + f"|revenue_stitched={stitched}").strip("|")

    # Code-33 readiness: need enough revenue + earnings points to form YoY×3.
    n_rev = sum(1 for row in rows if row["revenue"] is not None)
    n_eps = sum(1 for row in rows if row["diluted_eps"] is not None)
    n_npm = sum(1 for row in rows if row["npm"] is not None)
    if status.startswith("ok") and (n_rev < 6 or (n_eps < 6 and n_npm < 6)):
        # Still store rows; flag shallow history separately.
        status = "ok_shallow_history"
        detail = f"n_rev={n_rev},n_eps={n_eps},n_npm={n_npm} (<6 limits 3 YoY prints)"

    return ExtractResult(
        ticker=ticker,
        cik=cik,
        rows=rows,
        status=status,
        detail=detail,
        revenue_tag=rev.tag if rev else None,
        eps_tag=eps.tag if eps else None,
        ni_tag=ni.tag if ni else None,
        gp_tag=gp.tag if gp else None,
        oi_tag=oi.tag if oi else None,
        facts_bytes=facts_bytes,
    )


# ---------------------------------------------------------------------------
# DuckDB store
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS quarterly (
    ticker VARCHAR NOT NULL,
    cik VARCHAR NOT NULL,
    period_end DATE NOT NULL,
    period_start DATE,
    fiscal_year INTEGER,
    fiscal_period VARCHAR,
    filed DATE,
    form VARCHAR,
    revenue DOUBLE,
    revenue_tag VARCHAR,
    diluted_eps DOUBLE,
    eps_tag VARCHAR,
    net_income DOUBLE,
    ni_tag VARCHAR,
    gross_profit DOUBLE,
    gp_tag VARCHAR,
    operating_income DOUBLE,
    oi_tag VARCHAR,
    npm DOUBLE,
    op_margin DOUBLE,
    fetched_at TIMESTAMPTZ,
    PRIMARY KEY (ticker, period_end)
);

CREATE TABLE IF NOT EXISTS ingest_status (
    ticker VARCHAR PRIMARY KEY,
    cik VARCHAR,
    status VARCHAR NOT NULL,
    detail VARCHAR,
    revenue_tag VARCHAR,
    eps_tag VARCHAR,
    ni_tag VARCHAR,
    gp_tag VARCHAR,
    oi_tag VARCHAR,
    n_quarters INTEGER,
    n_with_revenue INTEGER,
    n_with_eps INTEGER,
    n_with_npm INTEGER,
    facts_bytes INTEGER,
    last_attempt TIMESTAMPTZ,
    last_success TIMESTAMPTZ,
    attempts INTEGER DEFAULT 0
);

CREATE OR REPLACE VIEW v_missing_groups AS
SELECT status, COUNT(*) AS n_tickers,
       LIST(ticker ORDER BY ticker)[:25] AS sample_tickers
FROM ingest_status
WHERE status IS NOT NULL AND status NOT IN ('ok', 'ok_no_eps', 'ok_shallow_history', 'ok_no_gross_profit')
GROUP BY status
ORDER BY n_tickers DESC;

CREATE OR REPLACE VIEW v_status_counts AS
SELECT status, COUNT(*) AS n_tickers
FROM ingest_status
GROUP BY status
ORDER BY n_tickers DESC;

CREATE OR REPLACE VIEW v_code33_candidates AS
SELECT q.ticker, q.period_end, q.fiscal_period, q.revenue, q.diluted_eps, q.npm, q.op_margin,
       q.revenue_tag, q.eps_tag
FROM quarterly q
INNER JOIN ingest_status s ON s.ticker = q.ticker
WHERE s.status LIKE 'ok%'
ORDER BY q.ticker, q.period_end;
"""


class EdgarStore:
    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(self.db_path))
        self.con.execute(SCHEMA_SQL)

    def close(self) -> None:
        self.con.close()

    def status_of(self, ticker: str) -> dict[str, Any] | None:
        cur = self.con.execute(
            """
            SELECT ticker, cik, status, detail, revenue_tag, eps_tag, ni_tag, gp_tag, oi_tag,
                   n_quarters, n_with_revenue, n_with_eps, n_with_npm, facts_bytes,
                   last_attempt, last_success, attempts
            FROM ingest_status WHERE ticker = ?
            """,
            [ticker],
        )
        cols = [d[0] for d in cur.description]
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip(cols, row))

    def should_skip(self, ticker: str, force: bool, refresh_days: int | None) -> bool:
        if force:
            return False
        st = self.status_of(ticker)
        if st is None:
            return False
        if not str(st.get("status", "")).startswith("ok"):
            # Retry failures unless permanently no_cik
            if st.get("status") == "no_cik":
                return True
            return False
        if refresh_days is None:
            return True
        last = st.get("last_success")
        if last is None:
            return False
        if isinstance(last, str):
            last_d = datetime.fromisoformat(last.replace("Z", "+00:00"))
        else:
            last_d = last
            if getattr(last_d, "tzinfo", None) is None:
                last_d = last_d.replace(tzinfo=timezone.utc)
        age = datetime.now(timezone.utc) - last_d
        return age.days < refresh_days

    def upsert_result(self, result: ExtractResult) -> None:
        now = datetime.now(timezone.utc)
        if result.rows:
            # Delete existing periods for ticker then insert — simpler than merge for scaffold.
            self.con.execute("DELETE FROM quarterly WHERE ticker = ?", [result.ticker])
            self.con.executemany(
                """
                INSERT INTO quarterly (
                    ticker, cik, period_end, period_start, fiscal_year, fiscal_period,
                    filed, form, revenue, revenue_tag, diluted_eps, eps_tag,
                    net_income, ni_tag, gross_profit, gp_tag, operating_income, oi_tag,
                    npm, op_margin, fetched_at
                ) VALUES (
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?,
                    ?, ?, ?
                )
                """,
                [
                    [
                        r["ticker"],
                        r["cik"],
                        r["period_end"],
                        r["period_start"],
                        r["fiscal_year"],
                        r["fiscal_period"],
                        r["filed"],
                        r["form"],
                        r["revenue"],
                        r["revenue_tag"],
                        r["diluted_eps"],
                        r["eps_tag"],
                        r["net_income"],
                        r["ni_tag"],
                        r["gross_profit"],
                        r["gp_tag"],
                        r["operating_income"],
                        r["oi_tag"],
                        r["npm"],
                        r["op_margin"],
                        r["fetched_at"],
                    ]
                    for r in result.rows
                ],
            )

        n_rev = sum(1 for r in result.rows if r["revenue"] is not None)
        n_eps = sum(1 for r in result.rows if r["diluted_eps"] is not None)
        n_npm = sum(1 for r in result.rows if r["npm"] is not None)
        prev = self.status_of(result.ticker)
        attempts = int(prev.get("attempts") or 0) + 1 if prev else 1
        success_ts = now if result.status.startswith("ok") else (prev or {}).get("last_success")

        self.con.execute("DELETE FROM ingest_status WHERE ticker = ?", [result.ticker])
        self.con.execute(
            """
            INSERT INTO ingest_status (
                ticker, cik, status, detail, revenue_tag, eps_tag, ni_tag, gp_tag, oi_tag,
                n_quarters, n_with_revenue, n_with_eps, n_with_npm, facts_bytes,
                last_attempt, last_success, attempts
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                result.ticker,
                result.cik,
                result.status,
                result.detail,
                result.revenue_tag,
                result.eps_tag,
                result.ni_tag,
                result.gp_tag,
                result.oi_tag,
                result.n_quarters,
                n_rev,
                n_eps,
                n_npm,
                result.facts_bytes,
                now,
                success_ts,
                attempts,
            ],
        )
        # Checkpoint durability: DuckDB flushes on commit; force checkpoint periodically.
        self.con.execute("CHECKPOINT")

    def mark_failure(
        self,
        ticker: str,
        cik: str | None,
        status: str,
        detail: str,
    ) -> None:
        now = datetime.now(timezone.utc)
        prev = self.status_of(ticker)
        attempts = int(prev.get("attempts") or 0) + 1 if prev else 1
        self.con.execute("DELETE FROM ingest_status WHERE ticker = ?", [ticker])
        self.con.execute(
            """
            INSERT INTO ingest_status (
                ticker, cik, status, detail, n_quarters, n_with_revenue, n_with_eps,
                n_with_npm, facts_bytes, last_attempt, last_success, attempts
            ) VALUES (?, ?, ?, ?, 0, 0, 0, 0, 0, ?, ?, ?)
            """,
            [
                ticker,
                cik,
                status,
                detail[:2000],
                now,
                (prev or {}).get("last_success"),
                attempts,
            ],
        )
        self.con.execute("CHECKPOINT")


# ---------------------------------------------------------------------------
# Fetch + cache
# ---------------------------------------------------------------------------

def cache_path_for(cik: str, cache_dir: Path) -> Path:
    return cache_dir / f"CIK{cik}.json.gz"


def load_companyfacts(
    cik: str,
    limiter: RateLimiter,
    cache_dir: Path,
    use_cache: bool = True,
) -> tuple[dict[str, Any], int]:
    path = cache_path_for(cik, cache_dir)
    if use_cache and path.exists():
        raw = gzip.decompress(path.read_bytes())
        return json.loads(raw), len(raw)

    url = COMPANYFACTS_URL.format(cik=cik)
    raw = http_get_bytes(url, limiter=limiter)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw, compresslevel=6))
    return json.loads(raw), len(raw)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def iter_tickers(args: argparse.Namespace) -> list[str]:
    syms: list[str] = []
    if args.tickers:
        syms.extend(s.strip().upper() for s in args.tickers.split(",") if s.strip())
    if args.tickers_file:
        text = Path(args.tickers_file).read_text(encoding="utf-8")
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                syms.append(line.upper().replace(".", "-"))
    # de-dupe preserve order
    seen: set[str] = set()
    out: list[str] = []
    for s in syms:
        if s not in seen:
            seen.add(s)
            out.append(s)
    if args.limit is not None:
        out = out[: args.limit]
    return out


def process_ticker(
    ticker: str,
    cik_map: dict[str, str],
    store: EdgarStore,
    limiter: RateLimiter,
    cache_dir: Path,
    use_cache: bool,
) -> ExtractResult:
    cik = cik_map.get(ticker)
    if not cik:
        # try dotted / undotted variants
        alt = ticker.replace("-", ".")
        cik = cik_map.get(alt)
    if not cik:
        store.mark_failure(ticker, None, "no_cik", "ticker not in SEC company_tickers.json")
        return ExtractResult(ticker, "", [], "no_cik", "not in SEC map")

    try:
        payload, nbytes = load_companyfacts(cik, limiter, cache_dir, use_cache=use_cache)
    except urllib.error.HTTPError as e:
        status = f"http_{e.code}"
        store.mark_failure(ticker, cik, status, str(e))
        return ExtractResult(ticker, cik, [], status, str(e))
    except Exception as e:  # noqa: BLE001 — persist and continue universe
        store.mark_failure(ticker, cik, "http_error", repr(e))
        return ExtractResult(ticker, cik, [], "http_error", repr(e))

    result = extract_from_companyfacts(ticker, cik, payload, facts_bytes=nbytes)
    store.upsert_result(result)
    return result


def run_collect(args: argparse.Namespace) -> int:
    _install_signal_handlers()
    tickers = iter_tickers(args)
    if not tickers:
        print("No tickers provided. Use --tickers or --tickers-file.", file=sys.stderr)
        return 2

    limiter = RateLimiter(args.min_interval)
    store = EdgarStore(Path(args.db))
    cache_dir = Path(args.cache_dir)

    print(f"Loading SEC ticker map…", flush=True)
    cik_map = load_ticker_cik_map(limiter=limiter, cache_path=cache_dir / "company_tickers.json")
    print(f"Map size={len(cik_map):,} | universe={len(tickers):,} | db={store.db_path}", flush=True)

    ok = fail = skipped = 0
    t0 = time.time()
    try:
        for i, ticker in enumerate(tickers, 1):
            if _stop_requested:
                print(f"[stop] halted before {ticker} ({i-1}/{len(tickers)} done)", flush=True)
                break
            if store.should_skip(ticker, force=args.force, refresh_days=args.refresh_days):
                skipped += 1
                if args.verbose:
                    print(f"[{i}/{len(tickers)}] SKIP {ticker}", flush=True)
                continue
            result = process_ticker(
                ticker,
                cik_map,
                store,
                limiter,
                cache_dir,
                use_cache=not args.no_cache,
            )
            if result.status.startswith("ok"):
                ok += 1
            else:
                fail += 1
            if args.verbose or i % 25 == 0 or i == len(tickers):
                print(
                    f"[{i}/{len(tickers)}] {ticker} status={result.status} "
                    f"quarters={result.n_quarters} rev_tag={result.revenue_tag} "
                    f"eps_tag={result.eps_tag}",
                    flush=True,
                )
    finally:
        # Always print summary groups even on stop (no pandas required).
        print("\n=== ingest_status counts ===", flush=True)
        try:
            rows = store.con.execute("SELECT status, n_tickers FROM v_status_counts").fetchall()
            for status, n in rows:
                print(f"  {status}: {n}", flush=True)
            print("\n=== missing / non-ok groups (sample) ===", flush=True)
            rows = store.con.execute(
                "SELECT status, n_tickers, sample_tickers FROM v_missing_groups"
            ).fetchall()
            if not rows:
                print("  (none)", flush=True)
            for status, n, sample in rows:
                print(f"  {status}: {n} e.g. {sample}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"(summary query failed: {e})", flush=True)
        store.close()

    elapsed = time.time() - t0
    print(
        f"\nDone in {elapsed/60:.1f} min | ok={ok} fail={fail} skipped={skipped} "
        f"| stop={_stop_requested}",
        flush=True,
    )
    return 0 if not _stop_requested else 130


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tickers", help="Comma-separated tickers (e.g. AAPL,MSFT,NVDA)")
    p.add_argument("--tickers-file", help="Text file with one ticker per line")
    p.add_argument("--limit", type=int, default=None, help="Process at most N tickers")
    p.add_argument("--db", default=str(DEFAULT_DB_PATH), help="DuckDB output path")
    p.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Compressed companyfacts cache")
    p.add_argument("--no-cache", action="store_true", help="Always re-download companyfacts")
    p.add_argument("--force", action="store_true", help="Re-fetch even if status is ok")
    p.add_argument(
        "--refresh-days",
        type=int,
        default=None,
        help="Re-fetch ok tickers whose last_success is older than N days",
    )
    p.add_argument("--min-interval", type=float, default=DEFAULT_MIN_INTERVAL_S, help="Seconds between SEC HTTP calls")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return run_collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
