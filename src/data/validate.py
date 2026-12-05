"""Strict OHLCV validation, canonical snapshot hashing, and authoritative merging."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

REQUIRED_COLUMNS: tuple[str, ...] = ("date", "open", "high", "low", "close", "volume")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class BarValidationError:
    """Single validation failure tied to a row index and date."""

    index: int
    date: str | None
    field: str
    reason: str


@dataclass
class SnapshotValidationResult:
    """Result of validating an entire snapshot of OHLCV bars."""

    is_valid: bool
    as_of_valid: bool
    valid_bars: list[dict[str, Any]] = field(default_factory=list)
    errors: list[BarValidationError] = field(default_factory=list)
    duplicate_dates: set[str] = field(default_factory=set)
    data_sha256: str | None = None

    @property
    def error_summary(self) -> str:
        return "; ".join(
            f"row={e.index} date={e.date} field={e.field}: {e.reason}"
            for e in self.errors[:10]
        )


def _is_valid_iso_date(value: Any) -> bool:
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def _parse_finite_positive(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(num) or num <= 0.0:
        return None
    return num


def _parse_nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or not stripped.isdigit():
            return None
        return int(stripped)
    return None


def compute_data_sha256(bars: Sequence[Mapping[str, Any]]) -> str | None:
    """Compute canonical SHA-256 hex of received bars sorted stably by date.

    Matches the specification reference:
    ``json.dumps(sorted_bars, sort_keys=True, separators=(',', ':'),
    ensure_ascii=False, allow_nan=False)``.
    Returns ``None`` if serialization fails (e.g., NaN/Inf values).
    """
    try:
        sorted_bars = sorted(
            (dict(bar) for bar in bars),
            key=lambda b: str(b.get("date") or ""),
        )
        canonical = json.dumps(
            sorted_bars,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_single_bar(
    bar: Mapping[str, Any], index: int = 0
) -> tuple[dict[str, Any] | None, list[BarValidationError]]:
    """Validate and normalize one OHLCV bar dictionary."""
    errors: list[BarValidationError] = []
    raw_date = bar.get("date")
    date_label = str(raw_date) if raw_date is not None else None

    for col in REQUIRED_COLUMNS:
        if col not in bar:
            errors.append(
                BarValidationError(index, date_label, col, "missing required field")
            )

    if "date" in bar and not _is_valid_iso_date(raw_date):
        errors.append(
            BarValidationError(index, date_label, "date", f"invalid ISO date: {raw_date!r}")
        )

    parsed_prices: dict[str, float] = {}
    for col in ("open", "high", "low", "close"):
        if col not in bar:
            continue
        parsed = _parse_finite_positive(bar.get(col))
        if parsed is None:
            errors.append(
                BarValidationError(
                    index, date_label, col, f"must be finite positive number, got {bar.get(col)!r}"
                )
            )
        else:
            parsed_prices[col] = parsed

    vol: int | None = None
    if "volume" in bar:
        vol = _parse_nonnegative_int(bar.get("volume"))
        if vol is None:
            errors.append(
                BarValidationError(
                    index,
                    date_label,
                    "volume",
                    f"must be nonnegative integer, got {bar.get('volume')!r}",
                )
            )

    if len(parsed_prices) == 4:
        o, h, l, c = (
            parsed_prices["open"],
            parsed_prices["high"],
            parsed_prices["low"],
            parsed_prices["close"],
        )
        if l > h:
            errors.append(
                BarValidationError(index, date_label, "low", f"low ({l}) > high ({h})")
            )
        if h < max(o, c):
            errors.append(
                BarValidationError(
                    index, date_label, "high", f"high ({h}) < max(open={o}, close={c})"
                )
            )
        if l > min(o, c):
            errors.append(
                BarValidationError(
                    index, date_label, "low", f"low ({l}) > min(open={o}, close={c})"
                )
            )

    if errors:
        return None, errors

    assert vol is not None
    normalized = {
        "date": str(raw_date),
        "open": parsed_prices["open"],
        "high": parsed_prices["high"],
        "low": parsed_prices["low"],
        "close": parsed_prices["close"],
        "volume": vol,
    }
    return normalized, []


def validate_bars(
    bars: Sequence[Mapping[str, Any]],
    *,
    require_chronological: bool = True,
) -> SnapshotValidationResult:
    """Validate a sequence of OHLCV bars for field, OHLC, uniqueness, and order rules."""
    return validate_snapshot(bars, as_of=None, require_chronological=require_chronological)


def validate_snapshot(
    bars: Sequence[Mapping[str, Any]],
    *,
    as_of: str | None = None,
    require_chronological: bool = True,
) -> SnapshotValidationResult:
    """Validate a market snapshot, checking row invariants, duplicates, order, and as_of."""
    data_sha256 = compute_data_sha256(bars)
    if not bars:
        return SnapshotValidationResult(
            is_valid=False,
            as_of_valid=False,
            valid_bars=[],
            errors=[BarValidationError(0, as_of, "bars", "snapshot is empty")],
            data_sha256=data_sha256,
        )

    errors: list[BarValidationError] = []
    seen_dates: dict[str, int] = {}
    duplicate_dates: set[str] = set()
    normalized_by_idx: dict[int, dict[str, Any]] = {}
    prev_date: str | None = None

    for idx, bar in enumerate(bars):
        norm, row_errors = validate_single_bar(bar, index=idx)
        errors.extend(row_errors)
        raw_date = bar.get("date")
        if _is_valid_iso_date(raw_date):
            date_str = str(raw_date)
            if date_str in seen_dates:
                duplicate_dates.add(date_str)
                errors.append(
                    BarValidationError(
                        idx,
                        date_str,
                        "date",
                        f"duplicate date (first seen at row {seen_dates[date_str]})",
                    )
                )
            else:
                seen_dates[date_str] = idx

            if require_chronological and prev_date is not None and date_str < prev_date:
                errors.append(
                    BarValidationError(
                        idx,
                        date_str,
                        "date",
                        f"out-of-order date {date_str} after {prev_date}",
                    )
                )
            prev_date = date_str
            if norm is not None:
                normalized_by_idx[idx] = norm

    # Exclude any date that appeared multiple times from clean valid_bars to avoid ambiguity.
    valid_bars = [
        norm
        for idx, norm in sorted(normalized_by_idx.items())
        if norm["date"] not in duplicate_dates
    ]

    if as_of is not None:
        as_of_present = any(b["date"] == as_of for b in valid_bars)
        as_of_valid = as_of_present and (as_of not in duplicate_dates)
        if not as_of_present and not any(e.date == as_of for e in errors):
            errors.append(
                BarValidationError(
                    len(bars) - 1,
                    as_of,
                    "as_of",
                    f"as_of date {as_of} missing or invalid in snapshot",
                )
            )
    else:
        as_of_valid = len(errors) == 0 and len(valid_bars) > 0

    return SnapshotValidationResult(
        is_valid=(len(errors) == 0 and len(valid_bars) > 0),
        as_of_valid=as_of_valid,
        valid_bars=valid_bars,
        errors=errors,
        duplicate_dates=duplicate_dates,
        data_sha256=data_sha256,
    )


def merge_authoritative_snapshot(
    prior_valid_bars: Sequence[Mapping[str, Any]],
    snapshot_valid_bars: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merge earlier valid history with a newer authoritative snapshot without blind appending.

    Any bar strictly earlier than ``min(snapshot_valid_bars.date)`` is retained from
    ``prior_valid_bars``; all dates from ``min(snapshot_valid_bars.date)`` onward
    are replaced by ``snapshot_valid_bars`` so repaired bars supersede earlier copies.
    """
    if not snapshot_valid_bars:
        return [dict(b) for b in prior_valid_bars]

    snap_sorted = sorted((dict(b) for b in snapshot_valid_bars), key=lambda b: b["date"])
    min_snap_date = snap_sorted[0]["date"]
    retained_prefix = [
        dict(b) for b in prior_valid_bars if str(b.get("date", "")) < min_snap_date
    ]
    merged = retained_prefix + snap_sorted
    merged.sort(key=lambda b: b["date"])
    return merged
