"""Contract tests for student REST API, Prometheus metrics, and config rules."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.config import Settings
from src.data.ingest import load_csv_bars
from src.ml.train import train_and_select


def _make_settings(tmp_path: Path, *, mode: str = "offline") -> Settings:
    return Settings(
        roll_no="22I-1298",
        data_mode=mode,
        dataset_path=tmp_path / "missing.csv",
        market_api_url="",
        market_api_token="",
        session_id="",
        poll_seconds=5.0,
        bars_limit=750,
        evidence_path=tmp_path / "evidence",
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
        model_dir=tmp_path / "evidence" / "models",
        log_level="INFO",
    )


def test_settings_env_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("ROLL_NO", "0022-01")
    monkeypatch.setenv("DATA_MODE", "offline")
    monkeypatch.setenv("MARKET_API_URL", "")
    monkeypatch.setenv("MARKET_API_TOKEN", "")
    monkeypatch.setenv("SESSION_ID", "")
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path / "ev"))
    cfg = Settings.from_env()
    assert cfg.roll_no == "0022-01"
    assert cfg.data_mode == "offline"

    monkeypatch.setenv("DATA_MODE", "replay")
    with pytest.raises(ValueError, match="Missing required replay credentials"):
        Settings.from_env()


def test_ready_503_and_latest_404_before_model_and_event(tmp_path: Path):
    cfg = _make_settings(tmp_path)
    app = create_app(cfg, start_listener=False, bootstrap_if_missing=False)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok", "roll_no": "22I-1298"}

    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json() == {"ready": False, "model_version": None}

    latest = client.get("/prediction/latest")
    assert latest.status_code == 404

    st = client.get("/agent/status")
    assert st.status_code == 200
    body = st.json()
    assert body["roll_no"] == "22I-1298"
    assert body["last_event_id"] is None
    assert body["last_receipt_id"] is None

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    text = metrics.text
    for required_metric in (
        "nvda_predictions_total",
        "nvda_data_validation_failures_total",
        "nvda_drift_detected",
        "nvda_model_retrains_total",
        "nvda_prediction_latency_seconds",
        "nvda_submission_failures_total",
    ):
        assert required_metric in text


def test_offline_service_boots_ready_and_serves_latest_prediction(tmp_path: Path):
    bars = load_csv_bars("data/nvda.csv")[:260]
    ev_dir = tmp_path / "evidence"
    train_and_select(
        bars,
        model_dir=ev_dir / "models",
        mlflow_tracking_uri=tmp_path / "mlruns",
        manifest_path=ev_dir / "model_manifest.json",
        candidate_families=("logreg_c005",),
    )

    cfg = Settings(
        roll_no="22I-1298",
        data_mode="offline",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="",
        market_api_token="",
        session_id="",
        poll_seconds=5.0,
        bars_limit=750,
        evidence_path=ev_dir,
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
        model_dir=ev_dir / "models",
        log_level="INFO",
    )
    app = create_app(cfg, start_listener=False, bootstrap_if_missing=False)
    app.state.runtime.run_offline_once()

    client = TestClient(app)
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"ready": True, "model_version": "nvda-v1"}

    latest = client.get("/prediction/latest")
    assert latest.status_code == 200
    pred = latest.json()
    assert pred["roll_no"] == "22I-1298"
    assert pred["status"] == "PREDICTED"
    assert pred["direction"] in {"UP", "DOWN"}
    assert 0.0 <= pred["probability_up"] <= 1.0
    assert (pred["direction"] == "UP") == (pred["probability_up"] > 0.5)
    assert len(pred["model_sha256"]) == 64
    assert len(pred["data_sha256"]) == 64
