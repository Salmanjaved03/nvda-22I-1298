"""Dataset ingestion and normalization for NVDA OHLCV CSV files."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.data.validate import REQUIRED_COLUMNS, compute_data_sha256, validate_bars


@dataclass(frozen=True)
class IngestSummary:
    """Summary of an ingested and validated NVDA dataset."""

    rows: int
    start_date: str
    end_date: str
    data_sha256: str
    output_path: Path


def load_csv_bars(
    csv_path: str | Path,
    *,
    ticker: str = "NVDA",
    max_date: str | None = None,
) -> list[dict[str, Any]]:
    """Load raw bars from either a 6-column NVDA CSV or multi-stock 7-column CSV."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset CSV not found: {path}")

    raw_bars: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")

        field_set = set(reader.fieldnames)
        missing = [c for c in REQUIRED_COLUMNS if c not in field_set]
        if missing:
            raise ValueError(f"CSV missing required columns {missing}: {path}")

        has_name_col = "Name" in field_set
        for row in reader:
            if has_name_col and (row.get("Name") or "").strip() != ticker:
                continue
            date_val = (row.get("date") or "").strip()
            if max_date is not None and date_val > max_date:
                continue
            raw_bars.append({col: (row.get(col) or "").strip() for col in REQUIRED_COLUMNS})

    return raw_bars


def extract_nvda_csv(
    input_path: str | Path,
    output_path: str | Path,
    *,
    ticker: str = "NVDA",
    max_date: str | None = None,
) -> IngestSummary:
    """Extract, validate, normalize, and write canonical 6-column NVDA CSV."""
    raw_bars = load_csv_bars(input_path, ticker=ticker, max_date=max_date)
    raw_bars.sort(key=lambda b: str(b.get("date") or ""))

    validation = validate_bars(raw_bars, require_chronological=True)
    if not validation.is_valid:
        raise ValueError(f"Dataset validation failed: {validation.error_summary}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REQUIRED_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for bar in validation.valid_bars:
            writer.writerow(bar)

    canonical_sha = compute_data_sha256(validation.valid_bars)
    assert canonical_sha is not None
    return IngestSummary(
        rows=len(validation.valid_bars),
        start_date=validation.valid_bars[0]["date"],
        end_date=validation.valid_bars[-1]["date"],
        data_sha256=canonical_sha,
        output_path=out_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and validate canonical NVDA OHLCV CSV.")
    parser.add_argument("--input", default="all_stocks_5yr.csv", help="Source CSV path")
    parser.add_argument("--output", default="data/nvda.csv", help="Output canonical CSV path")
    parser.add_argument("--ticker", default="NVDA", help="Ticker filter when Name column exists")
    parser.add_argument("--max-date", default=None, help="Optional inclusive YYYY-MM-DD cutoff")
    args = parser.parse_args()

    summary = extract_nvda_csv(
        args.input,
        args.output,
        ticker=args.ticker,
        max_date=args.max_date,
    )
    print(
        f"Wrote {summary.rows} rows ({summary.start_date}..{summary.end_date}) "
        f"to {summary.output_path} sha256={summary.data_sha256}"
    )


if __name__ == "__main__":
    main()
