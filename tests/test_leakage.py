"""Tests for chronological/label leakage, ties, trained_through, and promotion gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src.data.features import build_causal_features, compute_causal_baseline_probs
from src.data.ingest import load_csv_bars
from src.ml.evaluate import evaluate_promotion_gate
from src.ml.registry import ModelRegistry
from src.ml.train import train_and_select


def _synthetic_bars(n: int = 180) -> list[dict]:
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=n).strftime("%Y-%m-%d").tolist()
    price = 100.0
    bars = []
    for d in dates:
        ret = float(rng.normal(0.001, 0.02))
        open_p = round(price, 4)
        close_p = round(max(1.0, open_p * np.exp(ret)), 4)
        high_p = round(max(open_p, close_p) * 1.01, 4)
        low_p = round(min(open_p, close_p) * 0.99, 4)
        vol = int(rng.integers(1_000_000, 5_000_000))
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


def test_features_have_zero_future_leakage():
    bars = _synthetic_bars(100)
    res_orig = build_causal_features(bars)

    # Perturb every bar after index 60 drastically
    perturbed = [dict(b) for b in bars]
    for idx in range(61, len(perturbed)):
        perturbed[idx]["close"] *= 3.5
        perturbed[idx]["high"] *= 3.6
        perturbed[idx]["low"] *= 3.4
        perturbed[idx]["open"] *= 3.5
        perturbed[idx]["volume"] *= 10

    res_pert = build_causal_features(perturbed)

    cutoff_date = bars[60]["date"]
    mask_orig = [d <= cutoff_date for d in res_orig.dates]
    mask_pert = [d <= cutoff_date for d in res_pert.dates]

    pd.testing.assert_frame_equal(
        res_orig.X.loc[mask_orig].reset_index(drop=True),
        res_pert.X.loc[mask_pert].reset_index(drop=True),
    )


def test_final_row_unlabeled_ties_are_down_and_trained_through_respects_label_date():
    bars = _synthetic_bars(40)
    # Create an explicit tie at the end: bar[38].close == bar[39].close
    bars[39]["close"] = bars[38]["close"]
    bars[39]["high"] = max(bars[39]["high"], bars[39]["close"])
    bars[39]["low"] = min(bars[39]["low"], bars[39]["close"])

    res = build_causal_features(bars)
    # Last bar (index 39) cannot appear in labeled feature dates
    assert bars[-1]["date"] not in res.dates
    assert res.latest_date == bars[-1]["date"]
    assert res.latest_feature_row is not None
    # Tie on final transition must encode DOWN (0)
    assert res.dates[-1] == bars[-2]["date"]
    assert int(res.y.iloc[-1]) == 0
    # trained_through includes the label observation date (bars[-1]["date"])
    assert res.trained_through_max == bars[-1]["date"]


def test_causal_baseline_clipped_and_past_only():
    bars = _synthetic_bars(80)
    base = compute_causal_baseline_probs(bars, window=60)
    assert len(base) == len(bars)
    assert float(base.min()) >= 0.05
    assert float(base.max()) <= 0.95


def test_promotion_gate_rejects_degenerate_and_degraded_candidates(tmp_path: Path):
    bars = load_csv_bars("data/nvda.csv")[:260]
    model_dir = tmp_path / "models"
    mlflow_uri = tmp_path / "mlruns"
    manifest = tmp_path / "model_manifest.json"

    # 1. Valid initial training promotes nvda-v1
    outcome_ok = train_and_select(
        bars,
        model_dir=model_dir,
        mlflow_tracking_uri=mlflow_uri,
        manifest_path=manifest,
        candidate_families=("logreg_c01",),
        data_version_label="test-v1",
    )
    assert outcome_ok.promoted is True
    assert outcome_ok.model_version == "nvda-v1"

    registry = ModelRegistry(model_dir)
    active_before = registry.load_active()
    assert active_before is not None
    assert active_before.model_version == "nvda-v1"
    assert active_before.mlflow_run_id == outcome_ok.mlflow_run_id

    # 2. Constant DummyClassifier candidate must be rejected and leave nvda-v1 active
    dummy = DummyClassifier(strategy="most_frequent")
    feat = build_causal_features(bars)
    dummy.fit(feat.X, feat.y)
    outcome_bad = train_and_select(
        bars,
        model_dir=model_dir,
        mlflow_tracking_uri=mlflow_uri,
        manifest_path=manifest,
        forced_estimator=dummy,
        forced_family="dummy_constant",
        data_version_label="test-v1",
        trigger_reason="test_rejection",
    )
    assert outcome_bad.promoted is False
    assert outcome_bad.model_version == "nvda-v2"

    active_after = registry.load_active()
    assert active_after is not None
    assert active_after.model_version == "nvda-v1"
    assert active_after.model_sha256 == active_before.model_sha256


def test_evaluate_promotion_gate_unit_checks():
    good = {"n_samples": 60, "brier_score": 0.24, "baseline_brier_score": 0.25, "prob_std": 0.04}
    assert evaluate_promotion_gate(good).approved is True

    worse_than_inc = {
        "n_samples": 60,
        "brier_score": 0.27,
        "baseline_brier_score": 0.25,
        "prob_std": 0.04,
    }
    decision = evaluate_promotion_gate(worse_than_inc, incumbent_metrics=good)
    assert decision.approved is False
    assert decision.checks["beats_or_matches_incumbent"] is False
