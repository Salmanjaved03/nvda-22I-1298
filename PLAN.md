# NVDA Market Intelligence — Engineering Plan

## 1. Objective & Scope
Build, deploy, test, and monitor a self-operating MLOps service that predicts daily next-session direction (`UP` = 1, `DOWN` = 0, ties `DOWN`) and calibrated `probability_up` in `[0, 1]` for NVIDIA (`NVDA`) using completed daily OHLCV bars (`date,open,high,low,close,volume`).

- **Modes:** `offline` (local CSV only; zero central API calls) and `replay` (authenticated HTTP GET polling + idempotent `POST /v1/predictions` + `POST /v1/agent-events` operational evidence).
- **Non-negotiables:** Zero future leakage, strict OHLCV data validation, non-blocking evidence uploads, persistent receipts/snapshots across restarts, frozen drift/quality gates, automated Prometheus/Grafana/Alertmanager-to-Slack monitoring, and CI/CD image publishing.

---

## 2. Workspace Audit & Key Findings
1. **Input dataset (`all_stocks_5yr.csv`):** Contains 7 columns (`date,open,high,low,close,volume,Name`) across multiple tickers. Filtering `Name == "NVDA"` yields **1,259 rows** (`2013-02-08` through `2018-02-07`). Ingestion will normalize both 7-column multi-stock CSVs and 6-column NVDA CSVs into canonical `data/nvda.csv`.
2. **Scoring & Abstention Strategy:** Replay predictive skill uses Brier score relative to a causal 60-day historical UP-rate baseline clipped to `[0.05, 0.95]`, and any `ABSTAINED` or missing prediction on a clean event receives **Brier loss = 1.0**. Therefore, models must output well-calibrated probabilities (never extreme uncalibrated confidence) and abstain **only** on genuine `INVALID_DATA`, `INSUFFICIENT_DATA`, `MODEL_UNAVAILABLE`, or `DRIFT_UNSAFE` conditions.
3. **Snapshot Authority & Malformed Data:** Replay `/v1/bars` returns authoritative sliding windows that may repair earlier bars; state management will upsert/replace by date rather than blindly appending, while archiving every raw received snapshot. Validation runs before drift detection so malformed rows trigger validation alerts instead of false statistical drift.
4. **Local Toolchain:** `git 2.47.1`, `Python 3.13.7`, `Docker 29.4.0`, and `Docker Compose v5.1.2` verified available.

---

## 3. Target Architecture

```text
Instructor Central API (Replay only)
  ├── GET /v1/session
  ├── GET /v1/bars?limit=750
  ├── POST /v1/predictions   (idempotent, deadline-critical)
  └── POST /v1/agent-events  (non-blocking evidence queue)
          │
          ▼
[App Container: FastAPI + Operational Agent + MLflow Client]
  ├── REST API (port 8000): /health, /ready, /prediction/latest, /metrics, /agent/status
  ├── Data Validator & Canonical SHA-256 Hasher
  ├── Causal Feature Builder + Calibrated Classifier
  ├── Drift & Bias Monitor (PSI/z-score + matured-label Brier bias)
  ├── Autonomous Retrainer & Promotion/Rejection Gate
  └── Durable Store (/evidence: SQLite state + predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl)
          │
          ▼
[Monitoring Stack in Compose]
  ├── Prometheus (scrapes app:8000/metrics, evaluates alerts.yml)
  ├── Alertmanager (entrypoint templates SLACK_WEBHOOK_URL -> Slack)
  └── Grafana (provisioned datasource + operational dashboard)
```

---

## 4. Module Breakdown & Milestones

### Module 0: Repo, Plan & Hygiene
- Initialize Git (`main` branch), configure `.gitignore` (secrets, transient caches, 29.5 MB multi-stock archive), add `.env.example`, `PLAN.md`, and `prompts.jsonl`.

### Module 1: Data Pipeline & DVC Versioning
- Extract and normalize NVDA rows from `all_stocks_5yr.csv` into `data/nvda.csv`.
- Implement `src/data/validate.py` enforcing OHLCV invariants (`open/high/low/close > 0`, finite, `low <= min(open,close) <= max(open,close) <= high`, `volume >= 0` integer, unique chronological dates) and canonical `data_sha256`.
- Configure local DVC storage (`dvc_store/`) and version initial snapshot (`v1`, e.g., prefix slice) and changed snapshot (`v2`, full 1,259-row NVDA history) for reproducible retrieval.
- Tests: `tests/test_validation.py`.

### Module 2: Causal ML Pipeline & MLflow
- Implement strictly causal features (lagged log returns, rolling volatility, intraday range, open-close return, volume z-score/ratios) and next-session label (`close[t+1] > close[t]`, excluding final bar).
- Compare candidate CPU models (e.g., `LogisticRegression` vs calibrated `HistGradientBoostingClassifier`) via expanding/walk-forward CV optimizing Brier score.
- Log parameters, metrics, `data_sha256`, `trained_through`, and artifacts to MLflow; persist reloadable serving bundle + `evidence/model_manifest.json` + SHA-256.
- Tests: `tests/test_leakage.py`.

### Module 3: Drift Detection, Retraining Gate & Operational Agent
- Implement feature distribution drift (PSI / rolling z-score on clean bars) and matured-label performance/bias check.
- Implement tool-calling agent (`FETCH`, `VALIDATE`, `DRIFT_CHECK`, `RETRAIN_REQUESTED`, `TRAIN`, `QUALITY_CHECK`, `PROMOTE`, `REJECT`, `PREDICT`, `SUBMIT`, `ABSTAIN`, `ERROR`) with frozen policy thresholds (documented in `DECISIONS.md`).
- Support blocked retrain when labeled samples are insufficient and automatic resumption once labels mature.
- Tests: `tests/test_lifecycle_and_promotion.py` (verifying both successful promotion and candidate rejection + fallback).

### Module 4: FastAPI Service, Replay Listener & Contract Tests
- Implement `/health`, `/ready`, `/prediction/latest`, `/metrics`, `/agent/status`.
- Implement authenticated market client (`Retry-After`, `409`/`422`/`401`/`403` handling, pre-send payload persistence, durable receipt recovery, snapshot repair handling, non-blocking `/v1/agent-events` dispatcher).
- Build `tests/mock_server.py` simulating `WAITING -> OPEN -> CLOSED -> FINISHED`, malformed bars, repaired snapshots, and shifted regimes.
- Tests: `tests/test_contract.py`, `tests/test_idempotence_and_repair.py`, `tests/test_replay_e2e.py`.

### Module 5: Docker Compose, Monitoring & Slack Alerting
- Create `Dockerfile`, `compose.yaml`, `Makefile` (`make test`, `make train`, `make up`).
- Configure Prometheus scrape + alert rules, Grafana provisioned dashboard, and Alertmanager Slack webhook templating.
- Verify offline and mock-replay stack boots with persistent named volumes and capture redacted Slack delivery evidence.

### Module 6: CI/CD, Documentation & Final Audit
- Add `.github/workflows/ci.yml` (`pytest` + Docker build + GHCR push on `main`).
- Finalize `DECISIONS.md`, `README.md`, `submission.json`, `evidence/` artifacts, `prompts.jsonl` reflection, and `challenge.md`.

### Module 7: Bonus (Time Permitting)
- Add `k8s/` manifests with `/health` and `/ready` probes and HPA scaling verification.

---

## 5. Risks & Mitigations
| Risk | Mitigation |
|---|---|
| Missing `deadline_utc` (90s) during retraining | Submit on-time forecast with safe incumbent model; run retraining asynchronously without blocking polling/submission. |
| Duplicate or conflicting submission on retry (`409`) | Persist exact JSON envelope keyed by `(session_id, event_id)` before `POST`; retry identical payload only. |
| Malformed bars causing false drift alarms or NaN hash failures | Run strict validation before drift/features; exclude invalid bars; compute canonical SHA-256 safely with `null` fallback only on `INVALID_DATA`. |
| Alertmanager exposing or failing on `SLACK_WEBHOOK_URL` | Render config at container startup in `/tmp` from `.env` template; never commit rendered file or secrets. |

---

## 6. Plan Evolution Log
- **Initial (Module 0):** Established baseline architecture, dataset normalization strategy for `all_stocks_5yr.csv`, and Brier-calibrated ML + non-blocking evidence design.
- **Module 1 Update:** Set `ROLL_NO=22I-1298` (repo `Salmanjaved03/nvda-22I-1298`). Implemented strict OHLCV validation + canonical SHA-256 + authoritative snapshot merging in `src/data/validate.py` and `src/data/ingest.py`. Configured local portable DVC remote (`dvc_store/`) and versioned two snapshots (`data-v1`: 1,107 rows through `2017-06-30`; `data-v2`: 1,259 rows through `2018-02-07`).
- **Module 2 Update:** Implemented 17 strictly causal features (`src/data/features.py`), walk-forward Brier-optimized training + MLflow SQLite logging (`src/ml/train.py`), fixed promotion/rejection gate (`src/ml/evaluate.py`), and SHA-256-verified reloadable model registry (`src/ml/registry.py`). Replaced Platt-calibrated RF (which collapsed `prob_std`) with regularized `logreg_c005` / `logreg_c01` / `rf_regularized` / `hgb_regularized`; promoted `nvda-v1` (`data-v1`) and `nvda-v2` (`data-v2`) with positive Brier skill vs causal baseline.
- **Module 3 Update:** Implemented PSI/volatility/matured-bias drift detector (`src/agent/drift.py`), SQLite + JSONL durable store (`src/agent/store.py`), explicit tool registry (`src/agent/tools.py`), Prometheus metrics (`src/agent/metrics.py`), and non-blocking operational agent (`src/agent/orchestrator.py`). Refined promotion gate for drift adaptation and verified promotion, rejection, malformed-data isolation, and blocked-retrain resumption.
- **Module 4 Update:** Implemented `MarketAPIClient` (`src/client/market_api.py`), `ServiceRuntime` offline/replay listener (`src/agent/listener.py`), FastAPI endpoints (`src/api/app.py`), `tests/mock_server.py`, and contract/idempotence/E2E replay test suites (`22` tests). Fixed MLflow experiment creation race and sync ASGI transport in tests.
- **Module 5 Update:** Added `Dockerfile`, `.dockerignore`, `compose.yaml`, `Makefile`, Prometheus scrape + alert rules (`monitoring/alerts.yml`), Grafana provisioned dashboard (`nvda_dashboard.json`), Alertmanager Slack webhook templating (`entrypoint.sh`), and `tests/test_monitoring_config.py`; switched MLflow client to thread-safe `MlflowClient`. Validated `docker compose config` and `24` pytest tests; live `docker compose up` deferred until Docker Desktop Linux engine is running with `.env`.
- **Module 6 Update:** Added `.github/workflows/ci.yml` (DVC pull + pytest + training smoke + GHCR lowercase image publish), operational `README.md` (archiving assignment spec in `docs/ASSIGNMENT_SPEC.md`), `submission.json`, `challenge.md` template, `tests/test_submission_manifest.py`, and final reflection in `DECISIONS.md` and `prompts.jsonl`.
