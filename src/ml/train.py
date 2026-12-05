"""Walk-forward model training, MLflow tracking, and candidate promotion."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FROZEN_POLICY, FrozenPolicy
from src.data.features import build_causal_features, compute_causal_baseline_probs
from src.data.ingest import load_csv_bars
from src.data.validate import compute_data_sha256, validate_bars
from src.ml.evaluate import (
    PromotionDecision,
    compute_evaluation_metrics,
    evaluate_promotion_gate,
)
from src.ml.registry import LoadedModel, ModelRegistry


@dataclass(frozen=True)
class TrainingOutcome:
    """Result of a training + evaluation + gate run."""

    promoted: bool
    model_version: str
    model_family: str
    model_sha256: str
    trained_through: str
    data_sha256: str
    candidate_metrics: dict[str, Any]
    incumbent_metrics: dict[str, Any] | None
    decision: PromotionDecision
    mlflow_run_id: str | None
    loaded_model: LoadedModel | None


def normalize_mlflow_uri(uri_or_path: str | Path) -> str:
    """Convert local paths into valid SQLite tracking URIs for cross-platform MLflow."""
    raw = str(uri_or_path).strip()
    if raw.startswith(("http://", "https://", "sqlite://", "postgresql://")):
        return raw
    if raw.startswith("file://"):
        raw = raw.removeprefix("file://")
    path = Path(raw).resolve()
    if path.suffix != ".db":
        path.mkdir(parents=True, exist_ok=True)
        path = path / "mlflow.db"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.as_posix()}"


def build_candidate_estimator(family: str) -> Any:
    """Construct a CPU-friendly regularized classification estimator."""
    if family == "logreg_c005":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.005, max_iter=1000, random_state=42)),
            ]
        )
    if family == "logreg_c01":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.01, max_iter=1000, random_state=42)),
            ]
        )
    if family == "rf_regularized":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=3,
            min_samples_leaf=30,
            random_state=42,
        )
    if family == "hgb_regularized":
        return HistGradientBoostingClassifier(
            max_iter=60,
            max_depth=2,
            min_samples_leaf=35,
            l2_regularization=5.0,
            learning_rate=0.03,
            random_state=42,
        )
    raise ValueError(f"Unknown candidate model family: {family!r}")


def _walk_forward_oof(
    family: str,
    X: pd.DataFrame,
    y: pd.Series,
    baseline_series: np.ndarray,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Compute strictly chronological expanding-window out-of-sample metrics."""
    splitter = TimeSeriesSplit(n_splits=n_splits)
    y_true_parts: list[np.ndarray] = []
    y_prob_parts: list[np.ndarray] = []
    base_parts: list[np.ndarray] = []

    for train_idx, test_idx in splitter.split(X):
        y_train = y.iloc[train_idx]
        if y_train.nunique() < 2:
            continue
        est = build_candidate_estimator(family)
        est.fit(X.iloc[train_idx], y_train)
        probs = np.clip(est.predict_proba(X.iloc[test_idx])[:, 1], 0.0, 1.0)
        y_true_parts.append(y.iloc[test_idx].to_numpy(dtype=int))
        y_prob_parts.append(probs)
        base_parts.append(baseline_series[test_idx])

    if not y_true_parts:
        raise ValueError("Unable to produce valid walk-forward splits with both classes.")

    y_all = np.concatenate(y_true_parts)
    p_all = np.concatenate(y_prob_parts)
    b_all = np.concatenate(base_parts)
    return compute_evaluation_metrics(y_all, p_all, baseline_prob=b_all).to_dict()


def _holdout_evaluation(
    family: str,
    X: pd.DataFrame,
    y: pd.Series,
    baseline_series: np.ndarray,
    val_size: int,
    incumbent: LoadedModel | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Evaluate candidate (and optional incumbent) on the most recent chronological window."""
    split_idx = len(X) - val_size
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    X_val, y_val = X.iloc[split_idx:], y.iloc[split_idx:]
    b_val = baseline_series[split_idx:]

    est = build_candidate_estimator(family)
    est.fit(X_train, y_train)
    cand_probs = np.clip(est.predict_proba(X_val)[:, 1], 0.0, 1.0)
    cand_metrics = compute_evaluation_metrics(
        y_val.to_numpy(dtype=int), cand_probs, baseline_prob=b_val
    ).to_dict()

    inc_metrics: dict[str, Any] | None = None
    if incumbent is not None:
        inc_probs = np.clip(
            incumbent.estimator.predict_proba(X_val[list(incumbent.feature_columns)])[:, 1],
            0.0,
            1.0,
        )
        inc_metrics = compute_evaluation_metrics(
            y_val.to_numpy(dtype=int), inc_probs, baseline_prob=b_val
        ).to_dict()

    return cand_metrics, inc_metrics


def _log_mlflow_run(
    *,
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    tags: Mapping[str, str],
    artifact_paths: Sequence[Path] = (),
) -> str:
    resolved_uri = normalize_mlflow_uri(tracking_uri)
    client = MlflowClient(tracking_uri=resolved_uri)
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        try:
            if resolved_uri.startswith("sqlite:///"):
                db_path = Path(resolved_uri.removeprefix("sqlite:///"))
                artifact_dir = (db_path.parent / "mlartifacts").resolve()
                artifact_dir.mkdir(parents=True, exist_ok=True)
                exp_id = client.create_experiment(
                    experiment_name, artifact_location=artifact_dir.as_uri()
                )
            else:
                exp_id = client.create_experiment(experiment_name)
        except Exception:
            exp = client.get_experiment_by_name(experiment_name)
            assert exp is not None
            exp_id = exp.experiment_id
    else:
        exp_id = exp.experiment_id

    run_tags = {**dict(tags), "mlflow.runName": run_name}
    run = client.create_run(experiment_id=exp_id, tags=run_tags)
    run_id = run.info.run_id
    try:
        param_objs = [Param(str(k), str(v)) for k, v in params.items()]
        metric_objs = [
            Metric(str(k), float(v), timestamp=int(run.info.start_time), step=0)
            for k, v in metrics.items()
            if isinstance(v, (int, float))
        ]
        tag_objs = [RunTag(str(k), str(v)) for k, v in run_tags.items()]
        client.log_batch(run_id, metrics=metric_objs, params=param_objs, tags=tag_objs)
        for path in artifact_paths:
            if path.exists():
                client.log_artifact(run_id, str(path))
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id


def train_and_select(
    bars: Sequence[Mapping[str, Any]],
    *,
    model_dir: str | Path,
    mlflow_tracking_uri: str | Path,
    manifest_path: str | Path | None = None,
    candidate_families: Sequence[str] = (
        "logreg_c005",
        "logreg_c01",
        "rf_regularized",
        "hgb_regularized",
    ),
    data_version_label: str = "data-v2",
    trigger_reason: str = "initial_training",
    policy: FrozenPolicy = FROZEN_POLICY,
    experiment_name: str = "nvda-market-intelligence",
    forced_estimator: Any | None = None,
    forced_family: str | None = None,
) -> TrainingOutcome:
    """Train candidate models chronologically, log to MLflow, gate, and promote/reject."""
    validation = validate_bars(bars, require_chronological=True)
    if not validation.is_valid:
        raise ValueError(f"Cannot train on invalid bars: {validation.error_summary}")

    clean_bars = validation.valid_bars
    data_sha256 = compute_data_sha256(clean_bars)
    assert data_sha256 is not None

    feat = build_causal_features(clean_bars)
    if len(feat.X) < policy.min_training_rows:
        raise ValueError(
            f"Insufficient labeled rows for training: {len(feat.X)} < {policy.min_training_rows}"
        )
    if feat.y.nunique() < 2:
        raise ValueError("Training labels must contain both UP and DOWN classes.")

    assert feat.trained_through_max is not None
    # Align causal baseline series with labeled feature dates
    full_baseline = compute_causal_baseline_probs(clean_bars, window=policy.baseline_window)
    bar_dates = [b["date"] for b in sorted(clean_bars, key=lambda r: r["date"])]
    date_to_base = dict(zip(bar_dates, full_baseline.to_numpy(dtype=float)))
    aligned_baseline = np.asarray([date_to_base[d] for d in feat.dates], dtype=float)

    registry = ModelRegistry(model_dir)
    incumbent = registry.load_active()
    val_size = min(120, max(policy.min_validation_rows, int(0.2 * len(feat.X))))

    if forced_estimator is not None:
        best_family = forced_family or "custom_candidate"
        best_oof = None
        split_idx = len(feat.X) - val_size
        X_val = feat.X.iloc[split_idx:]
        y_val = feat.y.iloc[split_idx:]
        b_val = aligned_baseline[split_idx:]
        cand_probs = np.clip(forced_estimator.predict_proba(X_val)[:, 1], 0.0, 1.0)
        cand_metrics = compute_evaluation_metrics(
            y_val.to_numpy(dtype=int), cand_probs, baseline_prob=b_val
        ).to_dict()
        inc_metrics = None
        if incumbent is not None:
            inc_probs = np.clip(
                incumbent.estimator.predict_proba(X_val[list(incumbent.feature_columns)])[:, 1],
                0.0,
                1.0,
            )
            inc_metrics = compute_evaluation_metrics(
                y_val.to_numpy(dtype=int), inc_probs, baseline_prob=b_val
            ).to_dict()
        final_estimator = forced_estimator
    else:
        leaderboard: list[tuple[str, dict[str, Any]]] = []
        for family in candidate_families:
            oof_metrics = _walk_forward_oof(family, feat.X, feat.y, aligned_baseline, n_splits=5)
            _log_mlflow_run(
                tracking_uri=str(mlflow_tracking_uri),
                experiment_name=experiment_name,
                run_name=f"cv-{family}-{data_version_label}",
                params={
                    "model_family": family,
                    "data_version": data_version_label,
                    "data_sha256": data_sha256,
                    "trained_through": feat.trained_through_max,
                    "n_labeled_rows": len(feat.X),
                    "trigger_reason": trigger_reason,
                },
                metrics={
                    f"oof_{k}": v
                    for k, v in oof_metrics.items()
                    if isinstance(v, (int, float))
                },
                tags={"stage": "candidate_cv", "data_version": data_version_label},
            )
            leaderboard.append((family, oof_metrics))

        # Select model family with lowest walk-forward OOS Brier score
        leaderboard.sort(key=lambda item: float(item[1]["brier_score"]))
        best_family, best_oof = leaderboard[0]
        cand_metrics, inc_metrics = _holdout_evaluation(
            best_family, feat.X, feat.y, aligned_baseline, val_size, incumbent=incumbent
        )
        final_estimator = build_candidate_estimator(best_family)
        final_estimator.fit(feat.X, feat.y)

    decision = evaluate_promotion_gate(
        cand_metrics, incumbent_metrics=inc_metrics, policy=policy
    )
    model_version = registry.next_version_name()
    candidate = registry.save_candidate(
        estimator=final_estimator,
        model_version=model_version,
        model_family=best_family,
        trained_through=feat.trained_through_max,
        data_sha256=data_sha256,
        metrics={
            "holdout": cand_metrics,
            "walk_forward_oof": best_oof,
            "incumbent_holdout": inc_metrics,
        },
    )

    run_metrics: dict[str, float] = {
        f"val_{k}": float(v)
        for k, v in cand_metrics.items()
        if isinstance(v, (int, float))
    }
    if best_oof is not None:
        run_metrics["oof_brier_score"] = float(best_oof["brier_score"])
        run_metrics["oof_accuracy"] = float(best_oof["accuracy"])

    run_id = _log_mlflow_run(
        tracking_uri=str(mlflow_tracking_uri),
        experiment_name=experiment_name,
        run_name=f"candidate-{model_version}-{best_family}",
        params={
            "model_version": model_version,
            "model_family": best_family,
            "data_version": data_version_label,
            "data_sha256": data_sha256,
            "model_sha256": candidate.model_sha256,
            "trained_through": feat.trained_through_max,
            "n_labeled_rows": len(feat.X),
            "val_size": val_size,
            "trigger_reason": trigger_reason,
        },
        metrics=run_metrics,
        tags={
            "stage": "promotion_gate",
            "promoted": str(decision.approved).lower(),
            "deployed": str(decision.approved).lower(),
            "model_version": model_version,
            "data_version": data_version_label,
        },
        artifact_paths=[candidate.artifact_path, candidate.artifact_path.parent / "metadata.json"],
    )

    candidate.mlflow_run_id = run_id
    manifest_target = Path(manifest_path) if manifest_path is not None else None
    if decision.approved:
        registry.promote(
            candidate,
            manifest_path=manifest_target,
            data_version=data_version_label,
        )

    return TrainingOutcome(
        promoted=decision.approved,
        model_version=model_version,
        model_family=best_family,
        model_sha256=candidate.model_sha256,
        trained_through=feat.trained_through_max,
        data_sha256=data_sha256,
        candidate_metrics=cand_metrics,
        incumbent_metrics=inc_metrics,
        decision=decision,
        mlflow_run_id=run_id,
        loaded_model=candidate if decision.approved else None,
    )


def export_mlflow_summary(
    tracking_uri: str | Path,
    output_path: str | Path,
    experiment_name: str = "nvda-market-intelligence",
) -> list[dict[str, Any]]:
    """Export MLflow run records to JSON for git-tracked provenance."""
    client = MlflowClient(tracking_uri=normalize_mlflow_uri(tracking_uri))
    exp = client.get_experiment_by_name(experiment_name)
    if exp is None:
        return []
    runs = client.search_runs(
        experiment_ids=[exp.experiment_id], order_by=["attributes.start_time ASC"]
    )
    records: list[dict[str, Any]] = []
    for run in runs:
        tags = {
            k: v
            for k, v in run.data.tags.items()
            if not k.startswith("mlflow.")
        }
        records.append(
            {
                "run_id": run.info.run_id,
                "status": run.info.status,
                "params": dict(run.data.params),
                "metrics": {k: float(v) for k, v in run.data.metrics.items()},
                "tags": tags,
            }
        )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, indent=2, sort_keys=True), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate NVDA classification models.")
    parser.add_argument("--dataset", default=os.environ.get("DATASET_PATH", "data/nvda.csv"))
    parser.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "evidence/models"))
    parser.add_argument(
        "--mlflow-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "mlruns"),
    )
    parser.add_argument("--manifest", default="evidence/model_manifest.json")
    parser.add_argument("--data-version", default="data-v2")
    parser.add_argument("--trigger", default="manual_train")
    args = parser.parse_args()

    bars = load_csv_bars(args.dataset)
    outcome = train_and_select(
        bars,
        model_dir=args.model_dir,
        mlflow_tracking_uri=args.mlflow_uri,
        manifest_path=args.manifest,
        data_version_label=args.data_version,
        trigger_reason=args.trigger,
    )
    export_mlflow_summary(args.mlflow_uri, Path(args.manifest).parent / "mlflow_runs.json")
    print(
        json.dumps(
            {
                "promoted": outcome.promoted,
                "model_version": outcome.model_version,
                "model_family": outcome.model_family,
                "model_sha256": outcome.model_sha256,
                "trained_through": outcome.trained_through,
                "data_sha256": outcome.data_sha256,
                "mlflow_run_id": outcome.mlflow_run_id,
                "candidate_metrics": outcome.candidate_metrics,
                "decision": outcome.decision.reason,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
