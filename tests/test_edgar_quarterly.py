"""Unit tests for EDGAR quarterly tag resolution (no network)."""

from __future__ import annotations

from datetime import date

from extraction.edgar_quarterly import (
    REVENUE_TAGS,
    extract_from_companyfacts,
    is_quarter_fact,
    resolve_best_series,
    stitch_series,
)


def _fact(end: str, start: str, val: float, form: str = "10-Q", fp: str = "Q1", filed: str | None = None):
    return {
        "end": end,
        "start": start,
        "val": val,
        "form": form,
        "fp": fp,
        "fy": int(end[:4]),
        "filed": filed or end,
    }


def test_is_quarter_fact_filters_ytd():
    assert is_quarter_fact(_fact("2024-03-31", "2024-01-01", 1.0))
    # ~YTD 9 months
    assert not is_quarter_fact(_fact("2024-09-30", "2024-01-01", 1.0))
    # annual
    assert not is_quarter_fact(_fact("2024-12-31", "2024-01-01", 1.0))


def test_revenue_fallback_picks_deeper_tag():
    # Shallower preferred ASC606 tag vs deeper Revenues — depth wins.
    gaap = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {
                "USD": [
                    _fact("2024-03-31", "2024-01-01", 10.0, fp="Q1"),
                    _fact("2024-06-30", "2024-04-01", 11.0, fp="Q2"),
                ]
            }
        },
        "Revenues": {
            "units": {
                "USD": [
                    _fact("2023-03-31", "2023-01-01", 1.0, fp="Q1"),
                    _fact("2023-06-30", "2023-04-01", 2.0, fp="Q2"),
                    _fact("2023-09-30", "2023-07-01", 3.0, fp="Q3"),
                    _fact("2023-12-31", "2023-10-01", 4.0, fp="Q4"),
                    _fact("2024-03-31", "2024-01-01", 5.0, fp="Q1"),
                    _fact("2024-06-30", "2024-04-01", 6.0, fp="Q2"),
                ]
            }
        },
    }
    pick = resolve_best_series(gaap, REVENUE_TAGS, ("USD",))
    assert pick is not None
    assert pick.tag == "Revenues"
    assert pick.n_quarters == 6


def test_extract_builds_npm_and_status():
    ends = [
        ("2023-03-31", "2023-01-01", "Q1"),
        ("2023-06-30", "2023-04-01", "Q2"),
        ("2023-09-30", "2023-07-01", "Q3"),
        ("2023-12-31", "2023-10-01", "Q4"),
        ("2024-03-31", "2024-01-01", "Q1"),
        ("2024-06-30", "2024-04-01", "Q2"),
    ]
    rev = [_fact(e, s, 100 + i * 10, fp=fp) for i, (e, s, fp) in enumerate(ends)]
    ni = [_fact(e, s, 10 + i, fp=fp) for i, (e, s, fp) in enumerate(ends)]
    eps = [_fact(e, s, 0.5 + i * 0.1, fp=fp) for i, (e, s, fp) in enumerate(ends)]
    # EPS diluted often instant — still ok with start present here
    payload = {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": rev}},
                "NetIncomeLoss": {"units": {"USD": ni}},
                "EarningsPerShareDiluted": {"units": {"USD/shares": eps}},
            }
        }
    }
    result = extract_from_companyfacts("TEST", "0000000001", payload, facts_bytes=123)
    assert result.status.startswith("ok")
    assert result.n_quarters == 6
    assert result.revenue_tag == "Revenues"
    assert result.eps_tag == "EarningsPerShareDiluted"
    assert all(r["npm"] is not None for r in result.rows)


def test_prefer_later_filing_for_same_period():
    gaap = {
        "Revenues": {
            "units": {
                "USD": [
                    _fact("2024-03-31", "2024-01-01", 100.0, form="10-Q", filed="2024-05-01"),
                    _fact("2024-03-31", "2024-01-01", 105.0, form="10-Q/A", filed="2024-06-01"),
                ]
            }
        }
    }
    pick = resolve_best_series(gaap, ("Revenues",), ("USD",))
    assert pick is not None
    assert pick.by_end[date(2024, 3, 31)]["val"] == 105.0


def test_stitch_prefers_chain_order_per_period():
    """Newer ASC-606 values win on overlap; older-only Revenues still fill history."""
    gaap = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {
            "units": {
                "USD": [
                    _fact("2024-03-31", "2024-01-01", 200.0, fp="Q1"),
                    _fact("2024-06-30", "2024-04-01", 210.0, fp="Q2"),
                ]
            }
        },
        "Revenues": {
            "units": {
                "USD": [
                    _fact("2023-03-31", "2023-01-01", 90.0, fp="Q1"),
                    _fact("2023-06-30", "2023-04-01", 95.0, fp="Q2"),
                    _fact("2024-03-31", "2024-01-01", 999.0, fp="Q1"),  # shadowed
                    _fact("2024-06-30", "2024-04-01", 999.0, fp="Q2"),
                ]
            }
        },
    }
    stitched = stitch_series(gaap, REVENUE_TAGS, ("USD",))
    assert stitched is not None
    assert stitched.n_quarters == 4
    assert stitched.by_end[date(2024, 3, 31)]["val"] == 200.0
    assert stitched.by_end[date(2024, 3, 31)]["tag"].startswith("RevenueFromContract")
    assert stitched.by_end[date(2023, 3, 31)]["val"] == 90.0
    assert stitched.by_end[date(2023, 3, 31)]["tag"] == "Revenues"
