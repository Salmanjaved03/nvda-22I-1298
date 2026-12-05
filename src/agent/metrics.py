"""Prometheus metrics for NVDA Market Intelligence."""

from __future__ import annotations

from prometheus_client import REGISTRY, Counter, Gauge, Histogram, generate_latest

PREDICTIONS_TOTAL = Counter(
    "nvda_predictions_total",
    "Total accepted prediction submissions by status",
    ["status"],
)
DATA_VALIDATION_FAILURES_TOTAL = Counter(
    "nvda_data_validation_failures_total",
    "Total OHLCV data validation failures encountered",
)
DRIFT_DETECTED_GAUGE = Gauge(
    "nvda_drift_detected",
    "Whether actionable statistical drift or performance bias is active (0 or 1)",
)
MODEL_RETRAINS_TOTAL = Counter(
    "nvda_model_retrains_total",
    "Total autonomous model retraining attempts by outcome",
    ["outcome"],
)
PREDICTION_LATENCY_SECONDS = Histogram(
    "nvda_prediction_latency_seconds",
    "End-to-end event processing duration excluding polling waits",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
SUBMISSION_FAILURES_TOTAL = Counter(
    "nvda_submission_failures_total",
    "Total failed central prediction submission attempts",
)
DRIFT_STATISTIC_GAUGE = Gauge(
    "nvda_drift_statistic",
    "Latest measured drift statistic (max PSI / volatility ratio)",
)
MATURED_BRIER_GAUGE = Gauge(
    "nvda_matured_brier_score",
    "Rolling Brier score on matured replay/offline prediction outcomes",
)
EVIDENCE_FAILURES_TOTAL = Counter(
    "nvda_evidence_failures_total",
    "Total failed central operational evidence delivery attempts",
)

# Pre-initialize label combinations so /metrics exposes them before the first event.
for _status in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS_TOTAL.labels(status=_status)
for _outcome in ("promoted", "rejected", "failed"):
    MODEL_RETRAINS_TOTAL.labels(outcome=_outcome)
DRIFT_DETECTED_GAUGE.set(0.0)
DRIFT_STATISTIC_GAUGE.set(0.0)


def render_metrics_bytes() -> bytes:
    """Render Prometheus text exposition bytes."""
    return generate_latest(REGISTRY)
