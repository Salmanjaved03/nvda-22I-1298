# Architecture & Engineering Decisions

## 1. Environment Configuration & Secret Hygiene
- **Decision:** Keep `.env.example` in Git and exclude `.env` via `.gitignore`.
- **Rationale:** `.env` stores runtime credentials (`MARKET_API_TOKEN`, `SLACK_WEBHOOK_URL`, `SESSION_ID`). Committing `.env` would expose private secrets in Git history. `.env.example` documents the exact configuration schema and non-secret defaults so operators, CI, and grading harnesses can supply environment-specific `.env` files without modifying source code.

## 2. Data Ingestion & Validation (`src/data/ingest.py`, `src/data/validate.py`)
- **Normalization:** `all_stocks_5yr.csv` contains 7 columns (`date,open,high,low,close,volume,Name`) across multiple tickers. Ingestion filters `Name == "NVDA"` (yielding 1,259 rows from `2013-02-08` to `2018-02-07`) and emits a canonical 6-column CSV (`date,open,high,low,close,volume`) matching `DATASET_PATH=/data/nvda.csv`.
- **Validation Rules:**
  - `date`: strict `YYYY-MM-DD`, unique, strictly ascending chronologically.
  - `open`, `high`, `low`, `close`: finite positive floats (`bool` rejected).
  - OHLC invariants: `low <= min(open, close)`, `high >= max(open, close)`, `low <= high`.
  - `volume`: nonnegative integer (`bool` and fractional floats rejected; `0` allowed).
- **Canonical Snapshot Hashing:** `compute_data_sha256` stably sorts bars by `date` and serializes with `json.dumps(..., sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)` to match the contract reference. Non-serializable inputs (e.g., `NaN`/`Inf`) return `None`, permitted only for `INVALID_DATA` abstentions.
- **Authoritative Snapshot Merging:** Replay `GET /v1/bars` windows may correct malformed historical rows. `merge_authoritative_snapshot` preserves valid prior bars strictly older than the snapshot start date and replaces the covered window atomically, preventing duplicate-date corruption.

## 3. Data Versioning (DVC)
- **Decision:** Version two DVC snapshots of `data/nvda.csv` backed by a committed local DVC remote (`dvc_store/`, ~75 KB total) and record dataset hashes/metadata in `evidence/data_versions.json`.
  - **Snapshot v1 (`data-v1`):** Initial training snapshot (`2013-02-08` through `2017-06-30`).
  - **Snapshot v2 (`data-v2`):** Changed/updated snapshot (`2013-02-08` through `2018-02-07`, all 1,259 rows).
- **Rationale:** Storing a lightweight local DVC remote inside the repository guarantees `dvc pull` and `dvc checkout` succeed deterministically in fresh Docker builds, CI runners, and offline evaluation without external cloud credentials.
