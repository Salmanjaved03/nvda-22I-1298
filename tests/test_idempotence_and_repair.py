"""Tests for idempotent retries, 409 conflicts, 429 Retry-After, and snapshot repair."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from src.agent.listener import ServiceRuntime
from src.client.market_api import MarketAPIClient
from src.config import Settings
from src.data.ingest import load_csv_bars
from src.ml.train import train_and_select
from tests.mock_server import (
    MockMarketState,
    MockStep,
    SyncASGITransport,
    create_mock_market_app,
)


def _make_replay_settings(tmp_path: Path) -> Settings:
    ev_dir = tmp_path / "evidence"
    return Settings(
        roll_no="22I-1298",
        data_mode="replay",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="http://mock-market.local",
        market_api_token="secret-token",
        session_id="demo-01",
        poll_seconds=0.1,
        bars_limit=750,
        evidence_path=ev_dir,
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
        model_dir=ev_dir / "models",
        log_level="INFO",
    )


def test_idempotent_retry_on_429_and_409_conflict_handling(tmp_path: Path):
    bars = load_csv_bars("data/nvda.csv")[:260]
    cfg = _make_replay_settings(tmp_path)
    train_and_select(
        bars,
        model_dir=cfg.model_dir,
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        manifest_path=cfg.evidence_path / "model_manifest.json",
        candidate_families=("logreg_c005",),
    )

    state = MockMarketState(
        session_id="demo-01",
        roll_no="22I-1298",
        token="secret-token",
        steps=[
            MockStep(
                phase="OPEN",
                as_of=bars[250]["date"],
                next_session=bars[251]["date"],
                event_id="evt-0001",
                bars=bars[:251],
                poll_seconds=0.1,
                inject_post_error=(429, 0.05),
            )
        ],
    )
    mock_app = create_mock_market_app(state)
    client = MarketAPIClient(
        "http://mock-market.local",
        "secret-token",
        transport=SyncASGITransport(mock_app),
    )
    runtime = ServiceRuntime(cfg, client=client, async_retrain=False)

    cont, _ = runtime.step_replay()
    assert cont is True
    rec = runtime.store.get_event_record("demo-01", "evt-0001")
    assert rec is not None
    assert int(rec["accepted"]) == 1
    assert int(rec["attempt_no"]) == 2  # First 429, second 201

    # Verify predictions.jsonl logged both attempts without any bearer token
    pred_lines = [
        json.loads(line)
        for line in runtime.store.predictions_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert len(pred_lines) == 2
    assert pred_lines[0]["http_status"] == 429
    assert pred_lines[1]["http_status"] == 201
    assert "secret-token" not in runtime.store.predictions_jsonl.read_text(encoding="utf-8")

    # Identical retry directly against mock server returns 200 with original receipt
    persisted_payload = json.loads(rec["payload_json"])
    code_200, receipt_200, _ = client.post_prediction(persisted_payload)
    assert code_200 == 200
    assert receipt_200 == json.loads(rec["receipt_json"])

    # Conflicting second submission returns 409
    bad_payload = dict(persisted_payload)
    bad_payload["probability_up"] = 0.01
    bad_payload["direction"] = "DOWN"
    code_409, _, _ = client.post_prediction(bad_payload)
    assert code_409 == 409


def test_malformed_snapshot_archived_and_repaired_on_next_event(tmp_path: Path):
    bars = load_csv_bars("data/nvda.csv")[:260]
    cfg = _make_replay_settings(tmp_path)
    train_and_select(
        bars,
        model_dir=cfg.model_dir,
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        manifest_path=cfg.evidence_path / "model_manifest.json",
        candidate_families=("logreg_c005",),
    )

    malformed_window = [dict(b) for b in bars[:251]]
    malformed_window[-1]["close"] = None  # malformed as_of bar on evt-0001
    repaired_window = [dict(b) for b in bars[:252]]  # 250 repaired + 251 added on evt-0002

    state = MockMarketState(
        session_id="demo-01",
        roll_no="22I-1298",
        token="secret-token",
        steps=[
            MockStep(
                phase="OPEN",
                as_of=bars[250]["date"],
                next_session=bars[251]["date"],
                event_id="evt-0001",
                bars=malformed_window,
            ),
            MockStep(
                phase="OPEN",
                as_of=bars[251]["date"],
                next_session=bars[252]["date"],
                event_id="evt-0002",
                bars=repaired_window,
            ),
        ],
    )
    mock_app = create_mock_market_app(state)
    client = MarketAPIClient(
        "http://mock-market.local",
        "secret-token",
        transport=SyncASGITransport(mock_app),
    )
    runtime = ServiceRuntime(cfg, client=client, async_retrain=False)

    # Event 1: abstains with INVALID_DATA and archives raw malformed snapshot
    runtime.step_replay()
    r1 = runtime.store.get_event_record("demo-01", "evt-0001")
    assert r1 is not None and int(r1["accepted"]) == 1
    p1 = json.loads(r1["payload_json"])
    assert p1["status"] == "ABSTAINED"
    assert p1["reason_code"] == "INVALID_DATA"
    archived_files = list(runtime.store.snapshots_dir.glob("evt-0001_*.json"))
    assert len(archived_files) == 1
    assert json.loads(archived_files[0].read_text(encoding="utf-8"))["bars"][-1]["close"] is None

    # Event 2: repaired bar arrives -> valid prediction & bar_history contains repaired close
    state.advance()
    runtime.step_replay()
    r2 = runtime.store.get_event_record("demo-01", "evt-0002")
    assert r2 is not None and int(r2["accepted"]) == 1
    p2 = json.loads(r2["payload_json"])
    assert p2["status"] == "PREDICTED"
    history_by_date = {b["date"]: b for b in runtime.store.get_valid_history()}
    assert history_by_date[bars[250]["date"]]["close"] == float(bars[250]["close"])
