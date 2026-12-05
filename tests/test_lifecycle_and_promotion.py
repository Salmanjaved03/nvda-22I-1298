"""Tests for drift detection, autonomous retraining, promotion/rejection, and blocked resume."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.agent.drift import evaluate_drift
from src.agent.orchestrator import OperationalAgent
from src.agent.store import EvidenceStore
from src.config import FrozenPolicy
from src.data.features import build_causal_features
from src.data.ingest import load_csv_bars
from src.ml.registry import ModelRegistry
from src.ml.train import train_and_select


def _make_regime_bars(n_ref: int = 130, n_shift: int = 25, shifted: bool = True) -> list[dict]:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-02", periods=n_ref + n_shift).strftime("%Y-%m-%d").tolist()
    price = 100.0
    bars = []
    for i, d in enumerate(dates):
        if shifted and i >= n_ref:
            ret = float(rng.normal(0.015, 0.06))
            vol = int(rng.integers(25_000_000, 45_000_000))
        else:
            ret = float(rng.normal(0.0005, 0.012))
            vol = int(rng.integers(1_000_000, 3_000_000))
        open_p = round(price, 4)
        close_p = round(max(1.0, open_p * np.exp(ret)), 4)
        high_p = round(max(open_p, close_p) * 1.01, 4)
        low_p = round(min(open_p, close_p) * 0.99, 4)
        bars.append(
            {
                "date": d,
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": vol,
            }
        )
        price = close_p
    return bars


def test_drift_detects_volatility_volume_shift_and_matured_bias():
    stationary = _make_regime_bars(130, 25, shifted=False)
    report_clear = evaluate_drift(stationary)
    assert report_clear.drift_detected is False

    shifted = _make_regime_bars(130, 25, shifted=True)
    report_shifted = evaluate_drift(shifted)
    assert report_shifted.drift_detected is True
    assert report_shifted.volatility_ratio >= 2.0 or report_shifted.psi_volume >= 0.25

    # Matured-label bias trigger even on stationary bars
    bad_matured = [{"probability_up": 0.9, "actual_up": 0} for _ in range(12)]
    report_bias = evaluate_drift(stationary, matured_outcomes=bad_matured)
    assert report_bias.drift_detected is True
    assert report_bias.matured_brier is not None and report_bias.matured_brier >= 0.30


def test_agent_malformed_data_abstains_without_triggering_drift(tmp_path: Path):
    evidence = tmp_path / "evidence"
    bars = load_csv_bars("data/nvda.csv")[:200]
    registry = ModelRegistry(evidence / "models")
    train_and_select(
        bars,
        model_dir=registry.model_dir,
        mlflow_tracking_uri=evidence / "mlruns",
        manifest_path=evidence / "model_manifest.json",
        candidate_families=("logreg_c005",),
    )

    store = EvidenceStore(evidence, roll_no="22I-1298")
    agent = OperationalAgent(
        roll_no="22I-1298",
        store=store,
        registry=registry,
        mlflow_tracking_uri=str(evidence / "mlruns"),
        manifest_path=str(evidence / "model_manifest.json"),
        offline_mode=True,
        async_retrain=False,
    )

    bad_snapshot = [dict(b) for b in bars[:60]]
    bad_snapshot[-1]["close"] = None  # malformed as_of close
    as_of = bad_snapshot[-1]["date"]

    res = agent.process_open_event(
        {
            "session_id": "sess-1",
            "event_id": "evt-bad-1",
            "as_of": as_of,
            "next_session": "2013-05-10",
        },
        bars_response={
            "session_id": "sess-1",
            "event_id": "evt-bad-1",
            "as_of": as_of,
            "bars": bad_snapshot,
        },
    )
    assert res["accepted"] is True
    assert res["payload"]["status"] == "ABSTAINED"
    assert res["payload"]["reason_code"] == "INVALID_DATA"
    assert store.get_agent_status()["drift_detected"] is False


def test_agent_drift_triggers_retrain_promotion_and_rejection(tmp_path: Path):
    evidence = tmp_path / "evidence"
    base_bars = load_csv_bars("data/nvda.csv")[:220]
    registry = ModelRegistry(evidence / "models")
    train_and_select(
        base_bars,
        model_dir=registry.model_dir,
        mlflow_tracking_uri=evidence / "mlruns",
        manifest_path=evidence / "model_manifest.json",
        candidate_families=("logreg_c005",),
        data_version_label="init",
    )
    v1 = registry.load_active()
    assert v1 is not None and v1.model_version == "nvda-v1"

    store = EvidenceStore(evidence, roll_no="22I-1298")
    agent = OperationalAgent(
        roll_no="22I-1298",
        store=store,
        registry=registry,
        mlflow_tracking_uri=str(evidence / "mlruns"),
        manifest_path=str(evidence / "model_manifest.json"),
        offline_mode=True,
        async_retrain=False,
    )

    # 1. Inject drifted regime (sufficient rows) -> triggers retrain and promotes nvda-v2
    shifted_bars = _make_regime_bars(180, 30, shifted=True)
    as_of = shifted_bars[-1]["date"]
    res = agent.process_open_event(
        {
            "session_id": "sess-drift",
            "event_id": "evt-drift-1",
            "as_of": as_of,
            "next_session": "2024-11-01",
        },
        bars_response={
            "session_id": "sess-drift",
            "event_id": "evt-drift-1",
            "as_of": as_of,
            "bars": shifted_bars,
        },
    )
    assert res["accepted"] is True
    assert res["drift_detected"] is True
    active_after_promote = registry.load_active()
    assert active_after_promote is not None
    assert active_after_promote.model_version == "nvda-v2"

    # 2. Directly verify candidate rejection keeps nvda-v2 active and logs REJECT
    dummy = DummyClassifier(strategy="most_frequent")
    feat = build_causal_features(shifted_bars)
    dummy.fit(feat.X, feat.y)
    rej_outcome = agent.toolkit.retrain_and_gate(
        clean_history=shifted_bars,
        session_id="sess-drift",
        event_id="evt-drift-1",
        trigger_evidence_id="trig-reject-test",
        incumbent_version=active_after_promote.model_version,
        incumbent_sha256=active_after_promote.model_sha256,
        forced_estimator=dummy,
        forced_family="dummy_constant",
    )
    assert rej_outcome is not None and rej_outcome.promoted is False
    still_active = registry.load_active()
    assert still_active is not None
    assert still_active.model_version == "nvda-v2"
    assert still_active.model_sha256 == active_after_promote.model_sha256

    actions = [
        json.loads(line)["action"]
        for line in (evidence / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "DRIFT_CHECK" in actions
    assert "RETRAIN_REQUESTED" in actions
    assert "PROMOTE" in actions
    assert "REJECT" in actions


def test_blocked_retrain_resumes_when_labeled_data_becomes_sufficient(tmp_path: Path):
    evidence = tmp_path / "evidence"
    # Use smaller policy threshold for fast deterministic simulation
    policy = FrozenPolicy(min_training_rows=140, min_validation_rows=30)
    full_bars = _make_regime_bars(140, 30, shifted=True)  # 170 bars total

    registry = ModelRegistry(evidence / "models")
    # Pre-train an incumbent on separate slice
    init_bars = load_csv_bars("data/nvda.csv")[:200]
    train_and_select(
        init_bars,
        model_dir=registry.model_dir,
        mlflow_tracking_uri=evidence / "mlruns",
        manifest_path=evidence / "model_manifest.json",
        candidate_families=("logreg_c005",),
        policy=policy,
    )

    store = EvidenceStore(evidence, roll_no="22I-1298")
    agent = OperationalAgent(
        roll_no="22I-1298",
        store=store,
        registry=registry,
        mlflow_tracking_uri=str(evidence / "mlruns"),
        manifest_path=str(evidence / "model_manifest.json"),
        policy=policy,
        offline_mode=True,
        async_retrain=False,
    )

    # Event 1: 155 bars -> after 21 warmup + 1 unlabeled = ~133 labeled rows (< 140) -> BLOCKED!
    # Wait: shifted regime starts at idx 140, so slice 15..162 has 147 bars -> ~125 labeled rows
    slice_short = full_bars[15:162]
    res1 = agent.process_open_event(
        {
            "session_id": "sess-blk",
            "event_id": "evt-blk-1",
            "as_of": slice_short[-1]["date"],
            "next_session": full_bars[162]["date"],
        },
        bars_response={
            "session_id": "sess-blk",
            "event_id": "evt-blk-1",
            "as_of": slice_short[-1]["date"],
            "bars": slice_short,
        },
    )
    assert res1["accepted"] is True
    assert store.get_agent_status()["retrain_pending"] is True

    # Event 2: deliver full history (>= 162 bars -> > 140 labeled rows) -> resumes automatically!
    slice_long = full_bars[:168]
    res2 = agent.process_open_event(
        {
            "session_id": "sess-blk",
            "event_id": "evt-blk-2",
            "as_of": slice_long[-1]["date"],
            "next_session": full_bars[168]["date"],
        },
        bars_response={
            "session_id": "sess-blk",
            "event_id": "evt-blk-2",
            "as_of": slice_long[-1]["date"],
            "bars": slice_long,
        },
    )
    assert res2["accepted"] is True
    assert store.get_agent_status()["retrain_pending"] is False
    ev_records = [
        json.loads(line)
        for line in (evidence / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any(
        r["action"] == "TRAIN" and r["outcome"] == "BLOCKED_INSUFFICIENT_DATA"
        for r in ev_records
    )
    assert any(
        r["action"] == "TRAIN" and r["outcome"] == "COMPLETED"
        for r in ev_records
    )
    assert any(r["action"] == "QUALITY_CHECK" for r in ev_records)

    # Restart simulation: reload EvidenceStore and verify duplicate evt-blk-2 is skipped
    reloaded_store = EvidenceStore(evidence, roll_no="22I-1298")
    reloaded_agent = OperationalAgent(
        roll_no="22I-1298",
        store=reloaded_store,
        registry=ModelRegistry(evidence / "models"),
        mlflow_tracking_uri=str(evidence / "mlruns"),
        manifest_path=str(evidence / "model_manifest.json"),
        policy=policy,
        offline_mode=True,
        async_retrain=False,
    )
    dup_res = reloaded_agent.process_open_event(
        {
            "session_id": "sess-blk",
            "event_id": "evt-blk-2",
            "as_of": slice_long[-1]["date"],
            "next_session": full_bars[168]["date"],
        }
    )
    assert dup_res.get("duplicate_skipped") is True
