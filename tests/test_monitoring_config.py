"""Tests validating Prometheus, Alertmanager, and Grafana monitoring configurations."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.agent.metrics import render_metrics_bytes


def test_prometheus_and_alert_rules_reference_real_metrics():
    prom_cfg = yaml.safe_load(Path("monitoring/prometheus.yml").read_text(encoding="utf-8"))
    assert prom_cfg["scrape_configs"][0]["metrics_path"] == "/metrics"
    assert prom_cfg["scrape_configs"][0]["static_configs"][0]["targets"] == ["app:8000"]

    alerts_cfg = yaml.safe_load(Path("monitoring/alerts.yml").read_text(encoding="utf-8"))
    rules = alerts_cfg["groups"][0]["rules"]
    alert_names = {r["alert"] for r in rules}
    assert {"NvdaAppDown", "NvdaDriftDetected", "NvdaDataValidationFailure", "NvdaSubmissionFailure"} <= alert_names

    metrics_text = render_metrics_bytes().decode("utf-8")
    for metric in (
        "nvda_drift_detected",
        "nvda_data_validation_failures_total",
        "nvda_submission_failures_total",
    ):
        assert metric in metrics_text


def test_alertmanager_template_and_grafana_dashboard():
    tmpl = Path("monitoring/alertmanager/alertmanager.yml.tmpl").read_text(encoding="utf-8")
    assert "__SLACK_WEBHOOK_URL__" in tmpl
    assert "slack_configs" in tmpl

    dash = json.loads(
        Path("monitoring/grafana/dashboards/nvda_dashboard.json").read_text(encoding="utf-8")
    )
    queries = [
        target["expr"]
        for panel in dash["panels"]
        for target in panel.get("targets", [])
    ]
    joined = "\n".join(queries)
    for required in (
        "nvda_predictions_total",
        "nvda_data_validation_failures_total",
        "nvda_drift_detected",
        "nvda_model_retrains_total",
        "nvda_prediction_latency_seconds_bucket",
        "nvda_submission_failures_total",
    ):
        assert required in joined
