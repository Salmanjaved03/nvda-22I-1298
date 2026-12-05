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

## 4. Feature Engineering & Causal Design (`src/data/features.py`)
- **Causal Features (17 total):** Multi-horizon log returns (`ret_1`, `ret_2`, `ret_5`, `ret_10`, `ret_20`), intraday return, normalized high-low range, close position within range, overnight gap, 5/20-day realized return volatility, 5/20-day SMA ratios, 5/20-day volume ratio and log volume ratio, and trailing realized UP fractions (`up_frac_20`, `up_frac_60`).
- **Leakage Controls:**
  - All rolling statistics at session $t$ use only rows $\le t$; normalization (`StandardScaler`) fits strictly inside training splits via `sklearn.pipeline.Pipeline`.
  - Next-session label $y_t = \mathbb{I}(\text{close}_{t+1} > \text{close}_t)$ treats ties as `0` (`DOWN`). The final visible bar ($t = N - 1$) has no label and is excluded from training.
  - `trained_through` records $\max(\text{date}_{t+1})$ across labeled training rows (the latest date of any observation used in fitting, including target labels) so `trained_through <= as_of` always holds.

## 5. Model Selection, Calibration & Promotion Gate (`src/ml/train.py`, `src/ml/evaluate.py`)
- **Candidate Comparison:** Evaluated `logreg_c005` (`C=0.005`), `logreg_c01` (`C=0.01`), `rf_regularized` (`max_depth=3, min_samples_leaf=30`), and `hgb_regularized` (`max_depth=2, l2=5.0`) via 5-fold expanding-window `TimeSeriesSplit` optimizing Brier score against the causal 60-day UP-fraction baseline clipped to `[0.05, 0.95]`.
- **Empirical Finding & Adjustment:** An initial run using `CalibratedClassifierCV(..., method="sigmoid")` on RandomForest compressed holdout probability spread (`prob_std = 0.0026`), causing the non-degeneracy gate (`min_prob_std = 0.005`) to reject the candidate. Switching to directly regularized linear/tree estimators resolved probability collapse: `logreg_c005` achieved `0.24639` holdout Brier vs `0.25694` baseline on `data-v1` (`+4.11%` Brier skill) and `0.24518` vs `0.24830` baseline (`+1.25%` Brier skill, also beating `nvda-v1` `0.24580`) on `data-v2`.
- **Frozen Promotion Gate (`FROZEN_POLICY`):**
  1. `n_samples >= 40` (`min_validation_rows`)
  2. Finite Brier score `< 0.30`
  3. Non-degenerate predictions (`prob_std >= 0.005`)
  4. `candidate_brier <= baseline_brier + 0.005`
  5. When an incumbent is active, `candidate_brier <= incumbent_brier + 0.005` on the same chronological holdout window.
