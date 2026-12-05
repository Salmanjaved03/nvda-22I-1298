# NVDA Market Intelligence (`22I-1298`)

Autonomous, auditable MLOps service that predicts whether NVIDIA (`NVDA`) will close higher on the next US exchange trading session (`UP` = 1, `DOWN` = 0, ties `DOWN`) and produces calibrated `probability_up` estimates in `[0, 1]`.

> Original assignment specification archived at [docs/ASSIGNMENT_SPEC.md](docs/ASSIGNMENT_SPEC.md).

---

## Architecture Overview

```text
Instructor Central API (replay mode only)
  ├── GET /v1/session
  ├── GET /v1/bars?limit=750
  ├── POST /v1/predictions   (idempotent, deadline-critical)
  └── POST /v1/agent-events  (non-blocking v2 operational evidence)
          │
          ▼
[app:8000] FastAPI + OperationalAgent + MlflowClient + ModelRegistry
  ├── /health, /ready, /prediction/latest, /metrics, /agent/status
  ├── Strict OHLCV Validator + Canonical SHA-256 + Authoritative Snapshot Merge
  ├── 17 Causal Features + Regularized Logistic Regression (Brier-optimized)
  ├── Drift & Bias Monitor (PSI, volatility ratio, matured-outcome Brier/bias)
  └── Durable SQLite + JSONL Store (/evidence: predictions, agent_events, agent_receipts, snapshots)
          │
          ▼
[Monitoring Stack]
  ├── [prometheus:9090] scrapes app:8000/metrics + evaluates monitoring/alerts.yml
  ├── [alertmanager:9093] templates SLACK_WEBHOOK_URL -> Slack notifications
  └── [grafana:3000] auto-provisioned NVDA Operations & Lifecycle dashboard
```

---

## Quick Start

### 1. Configure Environment
Copy `.env.example` to `.env` (never commit `.env`):
```bash
cp .env.example .env
```
- **Offline mode:** `DATA_MODE=offline`, `ROLL_NO=22I-1298`, `DATASET_PATH=/data/nvda.csv` (no central credentials required).
- **Replay mode:** set `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, and `SESSION_ID`.
- **Alerting:** set `SLACK_WEBHOOK_URL` in `.env` for Alertmanager Slack delivery.

### 2. Boot with Docker Compose
```bash
docker compose up --build -d
```
Inspect status, logs, or stop without removing persistent volumes:
```bash
docker compose ps
docker compose logs -f app
docker compose down
```

### 3. Train and Test Commands
- **Run all tests (inside container or locally):**
  ```bash
  make test
  # or: python -m pytest -v
  ```
- **Run training & MLflow logging:**
  ```bash
  make train
  # or: python -m src.ml.train --dataset data/nvda.csv --model-dir evidence/models --mlflow-uri mlruns --manifest evidence/model_manifest.json
  ```
- **Reproduce DVC dataset snapshot:**
  ```bash
  python -m dvc pull
  ```

---

## Student REST API (`localhost:8000`)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe: `{"status":"ok","roll_no":"22I-1298"}` |
| `GET /ready` | Readiness probe (`200` with `model_version` when active SHA-verified model + store ready; `503` otherwise) |
| `GET /prediction/latest` | Last attempted prediction envelope (`404` before first attempt) |
| `GET /metrics` | Prometheus metrics (`nvda_predictions_total`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`) |
| `GET /agent/status` | Operational agent state (`roll_no`, `last_event_id`, `state`, `last_action`, `model_version`, `drift_detected`, `last_receipt_id`, `retrain_pending`) |

---

## Key Artifacts
- **Planning & Decisions:** [PLAN.md](PLAN.md), [DECISIONS.md](DECISIONS.md)
- **DVC Data Lineage:** [data/nvda.csv.dvc](data/nvda.csv.dvc), [evidence/data_versions.json](evidence/data_versions.json) (`data-v1`, `data-v2`)
- **Model & MLflow Provenance:** [evidence/model_manifest.json](evidence/model_manifest.json), [evidence/mlflow_runs.json](evidence/mlflow_runs.json)
- **AI Prompt Audit Log:** [prompts.jsonl](prompts.jsonl)
- **Submission Manifest:** [submission.json](submission.json)
- **CI/CD Workflow:** [.github/workflows/ci.yml](.github/workflows/ci.yml)

---

## Commercial Limitations & Risks
- **Probabilistic Uncertainty:** Daily equity returns carry low signal-to-noise ratios; `probability_up` represents an estimated next-session probability, not certainty or investment advice.
- **Data Availability & Quality:** Forecasts depend on timely, valid exchange-adjusted OHLCV bars; malformed or missing `as_of` bars trigger explicit `INVALID_DATA` / `INSUFFICIENT_DATA` abstentions rather than fabricated values.
- **Regime Drift:** Sharp shifts in volatility, volume, or return distributions can degrade historical models until sufficient post-shift labeled sessions mature for safe retraining and gate approval.
- **No Return Guarantee:** This is a simulated research intelligence API; no live order execution or financial return guarantee is implied.
