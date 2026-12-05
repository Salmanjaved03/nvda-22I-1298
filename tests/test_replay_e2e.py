"""End-to-end replay lifecycle test against mock server (WAITING->OPEN->CLOSED->FINISHED)."""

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


def test_full_replay_lifecycle_and_central_evidence_delivery(tmp_path: Path):
    bars = load_csv_bars("data/nvda.csv")[:260]
    ev_dir = tmp_path / "evidence"
    cfg = Settings(
        roll_no="22I-1298",
        data_mode="replay",
        dataset_path=Path("data/nvda.csv"),
        market_api_url="http://mock-market.local",
        market_api_token="replay-token",
        session_id="demo-e2e",
        poll_seconds=0.1,
        bars_limit=750,
        evidence_path=ev_dir,
        mlflow_tracking_uri=str(tmp_path / "mlruns"),
        model_dir=ev_dir / "models",
        log_level="INFO",
    )
    train_and_select(
        bars[:240],
        model_dir=cfg.model_dir,
        mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        manifest_path=ev_dir / "model_manifest.json",
        candidate_families=("logreg_c005",),
    )

    state = MockMarketState(
        session_id="demo-e2e",
        roll_no="22I-1298",
        token="replay-token",
        steps=[
            MockStep(phase="WAITING", as_of=None, next_session=None, event_id=None, bars=bars[:240]),
            MockStep(
                phase="OPEN",
                as_of=bars[240]["date"],
                next_session=bars[241]["date"],
                event_id="evt-101",
                bars=bars[:241],
            ),
            MockStep(
                phase="CLOSED",
                as_of=bars[240]["date"],
                next_session=bars[241]["date"],
                event_id="evt-101",
                bars=bars[:241],
            ),
            MockStep(
                phase="OPEN",
                as_of=bars[241]["date"],
                next_session=bars[242]["date"],
                event_id="evt-102",
                bars=bars[:242],
            ),
            MockStep(
                phase="FINISHED",
                as_of=bars[242]["date"],
                next_session=None,
                event_id=None,
                bars=bars[:243],
            ),
        ],
    )
    mock_app = create_mock_market_app(state)
    client = MarketAPIClient(
        "http://mock-market.local",
        "replay-token",
        transport=SyncASGITransport(mock_app),
    )
    runtime = ServiceRuntime(cfg, client=client, async_retrain=False)

    # Step 1: WAITING warm-up
    cont, _ = runtime.step_replay()
    assert cont is True
    assert len(runtime.store.get_valid_history()) == 240

    # Step 2: OPEN evt-101 (also verify repeated poll in OPEN does NOT re-predict)
    state.advance()
    cont, _ = runtime.step_replay()
    assert cont is True
    cont, _ = runtime.step_replay()
    assert cont is True
    assert len(state.predictions) == 1

    # Step 3: CLOSED evt-101
    state.advance()
    cont, _ = runtime.step_replay()
    assert cont is True

    # Step 4: OPEN evt-102
    state.advance()
    cont, _ = runtime.step_replay()
    assert cont is True
    assert len(state.predictions) == 2

    # Step 5: FINISHED -> settles final delayed labels and flushes central v2 evidence
    state.advance()
    cont, _ = runtime.step_replay()
    assert cont is False

    matured = runtime.store.get_matured_outcomes()
    assert len(matured) == 2
    assert len(state.evidence) >= 2
    assert runtime.store.get_pending_evidence("demo-e2e") == []
    assert runtime.store.agent_receipts_jsonl.exists()
    receipt_lines = [
        json.loads(line)
        for line in runtime.store.agent_receipts_jsonl.read_text(encoding="utf-8").splitlines()
    ]
    assert all(r["http_status"] in (200, 201) for r in receipt_lines)
