"""Tests for OHLCV data quality, canonical hashing, and snapshot repair merging."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from src.data.ingest import extract_nvda_csv
from src.data.validate import (
    compute_data_sha256,
    merge_authoritative_snapshot,
    validate_bars,
    validate_snapshot,
)


def _sample_bars() -> list[dict]:
    return [
        {
            "date": "2025-03-05",
            "open": 119.0,
            "high": 122.0,
            "low": 118.0,
            "close": 120.0,
            "volume": 200000000,
        },
        {
            "date": "2025-03-06",
            "open": 120.0,
            "high": 124.0,
            "low": 119.0,
            "close": 123.0,
            "volume": 210000000,
        },
    ]


def test_valid_bars_and_zero_volume_permitted():
    bars = _sample_bars()
    bars[1]["volume"] = 0
    result = validate_bars(bars)
    assert result.is_valid is True
    assert result.as_of_valid is True
    assert len(result.valid_bars) == 2
    assert result.errors == []
    assert result.data_sha256 is not None and len(result.data_sha256) == 64


def test_rejects_null_close_negative_or_fractional_volume_and_bool():
    bars = _sample_bars()
    bars[1]["close"] = None
    assert validate_bars(bars).is_valid is False

    bars = _sample_bars()
    bars[1]["volume"] = -1
    assert validate_bars(bars).is_valid is False

    bars = _sample_bars()
    bars[1]["volume"] = 100.5
    assert validate_bars(bars).is_valid is False

    bars = _sample_bars()
    bars[1]["open"] = True
    assert validate_bars(bars).is_valid is False


def test_rejects_invalid_ohlc_relationships():
    # high < close
    bars = _sample_bars()
    bars[0]["high"] = 119.5
    assert validate_bars(bars).is_valid is False

    # low > open
    bars = _sample_bars()
    bars[0]["low"] = 119.5
    assert validate_bars(bars).is_valid is False

    # non-positive price
    bars = _sample_bars()
    bars[0]["low"] = 0.0
    assert validate_bars(bars).is_valid is False


def test_rejects_duplicate_and_out_of_order_dates():
    bars = _sample_bars()
    bars.append(dict(bars[1]))
    res = validate_bars(bars)
    assert res.is_valid is False
    assert "2025-03-06" in res.duplicate_dates
    # Duplicate date excluded from clean valid_bars
    assert [b["date"] for b in res.valid_bars] == ["2025-03-05"]

    reversed_bars = list(reversed(_sample_bars()))
    res_order = validate_bars(reversed_bars)
    assert res_order.is_valid is False


def test_canonical_sha256_matches_reference_and_returns_none_on_nan():
    bars = _sample_bars()
    reversed_bars = list(reversed(bars))
    expected_json = json.dumps(
        bars, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    expected_sha = hashlib.sha256(expected_json.encode("utf-8")).hexdigest()
    assert compute_data_sha256(reversed_bars) == expected_sha

    nan_bars = _sample_bars()
    nan_bars[1]["close"] = math.nan
    assert compute_data_sha256(nan_bars) is None
    snap = validate_snapshot(nan_bars, as_of="2025-03-06")
    assert snap.is_valid is False
    assert snap.as_of_valid is False
    assert snap.data_sha256 is None


def test_merge_authoritative_snapshot_replaces_repaired_history():
    prior = [
        {"date": "2025-03-03", "open": 10.0, "high": 12.0, "low": 9.0, "close": 11.0, "volume": 100},
        {"date": "2025-03-04", "open": 11.0, "high": 13.0, "low": 10.0, "close": 12.0, "volume": 100},
        {"date": "2025-03-05", "open": 12.0, "high": 14.0, "low": 11.0, "close": 13.0, "volume": 100},
    ]
    # Authoritative snapshot starts at 2025-03-04 and repairs its close from 12.0 -> 12.5
    snapshot = [
        {"date": "2025-03-04", "open": 11.0, "high": 13.0, "low": 10.0, "close": 12.5, "volume": 150},
        {"date": "2025-03-05", "open": 12.5, "high": 14.0, "low": 11.5, "close": 13.0, "volume": 100},
        {"date": "2025-03-06", "open": 13.0, "high": 15.0, "low": 12.0, "close": 14.0, "volume": 200},
    ]
    merged = merge_authoritative_snapshot(prior, snapshot)
    assert [b["date"] for b in merged] == ["2025-03-03", "2025-03-04", "2025-03-05", "2025-03-06"]
    assert merged[1]["close"] == 12.5


def test_extract_nvda_csv_from_multistock_fixture(tmp_path: Path):
    src_csv = tmp_path / "multi.csv"
    src_csv.write_text(
        "date,open,high,low,close,volume,Name\n"
        "2018-02-01,10.0,11.0,9.5,10.5,1000,AAL\n"
        "2018-02-01,200.0,210.0,195.0,205.0,500000,NVDA\n"
        "2018-02-02,205.0,212.0,200.0,210.0,600000,NVDA\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "nvda.csv"
    summary = extract_nvda_csv(src_csv, out_csv, max_date="2018-02-01")
    assert summary.rows == 1
    assert summary.start_date == "2018-02-01"
    assert summary.end_date == "2018-02-01"
    assert out_csv.read_text(encoding="utf-8").splitlines()[0] == "date,open,high,low,close,volume"
