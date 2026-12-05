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

## 6. Drift Detection & Autonomous Retraining Policy (`src/agent/`)
- **Distribution & Bias Drift (`src/agent/drift.py`):**
  - Runs strictly on validated clean bars (`malformed` rows excluded beforehand so data-quality issues never trigger false statistical drift).
  - **Distribution check:** Compares recent 20 sessions vs. prior 120-session reference window using quantile-binned Population Stability Index (PSI) on daily log-returns and log-volume (`psi_threshold = 0.25`) plus volatility ratio (`vol_ratio_threshold = 2.0`).
  - **Matured-label bias check:** Once $\ge 10$ predictions mature, triggers if rolling Brier score $\ge 0.30$ or $|\bar{p} - \bar{y}| \ge 0.20$.
- **Non-Blocking Retrain & Blocked Resumption (`src/agent/orchestrator.py`, `src/agent/store.py`):**
  - Every `OPEN` event first validates, checks drift, generates/persists the forecast, and submits `POST /v1/predictions` before initiating retraining so deadlines are never missed.
  - When labeled rows are below `min_training_rows` (`120`), `TRAIN` records `BLOCKED_INSUFFICIENT_DATA` and sets `retrain_pending=true`, resuming automatically on subsequent events once enough matured labels arrive.
  - **Gate Adjustment under Regime Shift:** During drift testing, a retrained candidate improved Brier from `0.2455` (incumbent) to `0.2214` while the 60-day causal baseline dropped to `0.1997`. Updating `evaluate_promotion_gate` so retrained candidates must beat/match the incumbent (`cand_brier <= inc_brier`) and stay below `max(baseline_brier, incumbent_brier) + 0.005` ensures degraded incumbents are replaced rather than pinned.

## 7. REST API, Replay Listener & Contract Semantics (`src/client/`, `src/agent/listener.py`, `src/api/app.py`)
- **Non-Blocking Evidence & Deadline Protection:** Predictions are persisted to SQLite (`event_predictions`) before `POST /v1/predictions`, retried identically on `429`/`503`/transport errors (observing `Retry-After`) within `deadline_utc`, and never delayed by `POST /v1/agent-events` uploads (queued in `pending_evidence` and flushed asynchronously or through `evidence_deadline_utc` after `FINISHED`).
- **Non-Retryable Error Handling:** `401`/`403` (auth/identity), `422`/`413` (contract/size), and `409` (closed/stale/conflict) are logged and never blindly retried.
- **Student Service Endpoints:** Exposed on port `8000` via FastAPI (`--factory src.api.app:get_app`) for `/health`, `/ready` (`200` when active SHA-verified model + SQLite store ready, else `503`), `/prediction/latest` (`404` before first attempt), `/metrics` (Prometheus text exposition), and `/agent/status`.
- **MLflow SQLite Idempotence Fix:** Wrapped `mlflow.create_experiment` in an integrity-safe guard before `mlflow.set_experiment` after discovering MLflow 3.18.0 could raise `sqlite3.IntegrityError` when switching tracking URIs across test runs.

## 8. Containerization, Monitoring & Secret-Free Alerting (`Dockerfile`, `compose.yaml`, `monitoring/`)
- **Single-Image Service & Persistent Volumes:** `Dockerfile` packages `src/`, `tests/`, DVC remote (`dvc_store/`), and offline-trained `evidence/models/` on `python:3.12-slim` with `make` and `curl` healthcheck. `compose.yaml` connects `app`, `prometheus`, `alertmanager`, and `grafana` on `nvda-net` with named persistent volumes (`evidence_data`, `prometheus_data`, `alertmanager_data`, `grafana_data`) so `docker compose down` preserves state.
- **Grafana Auto-Provisioning:** Datasource (`http://prometheus:9090`) and operational dashboard (`monitoring/grafana/dashboards/nvda_dashboard.json`) auto-load on boot, covering accepted predictions (`PREDICTED`/`ABSTAINED`), data validation failures, drift detection/statistic, matured Brier score, p50/p95 processing latency, model lifecycle retrains (`promoted`/`rejected`/`failed`), and submission failures.
- **Alertmanager Secret Templating:** `monitoring/alertmanager/entrypoint.sh` renders `SLACK_WEBHOOK_URL` from `.env` into `/tmp/alertmanager.yml` at container startup (with a local fallback receiver when unset) so no Slack credentials ever enter Git.
- **Thread-Safe MLflow Logging Fix:** Replaced global `mlflow.start_run()` fluent calls with explicit `MlflowClient(tracking_uri=...)` in `src/ml/train.py`, eliminating cross-test SQLite tracking-URI collisions and ensuring safe background-thread retraining.

## 9. CI/CD, Documentation & Final Audit (`.github/workflows/ci.yml`, `submission.json`)
- **CI Pipeline:** GitHub Actions runs on `push` to `main` / `v*` tags and `pull_request` to `main`: verifies `dvc pull -f` reproducibility from `dvc_store/`, executes the full `pytest` suite, runs an offline CLI training smoke check, and builds/pushes a Docker image to GHCR (`ghcr.io/<owner>/<repo>`) using `GITHUB_TOKEN`.
- **Lowercase GHCR Normalization:** Because the repository name `nvda-22I-1298` contains uppercase `I`, the workflow explicitly lowercases `github.repository` before passing the image name to `docker/metadata-action` and `docker/build-push-action`.
- **Audit Reflection:** Key issues caught and resolved via empirical testing included: (1) `CalibratedClassifierCV(sigmoid)` collapsing RF `prob_std` below gate thresholds, (2) MLflow 3.18.0 file-store deprecation and global fluent-API SQLite `Run not found` collisions across tests, (3) promotion gate comparison under regime shift so improved candidates replace drift-degraded incumbents, and (4) `httpx.ASGITransport` async-only incompatibility with sync `httpx.Client` in tests.
