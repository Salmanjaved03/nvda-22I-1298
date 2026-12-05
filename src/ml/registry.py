"""Versioned model artifact persistence, SHA-256 verification, and atomic reload."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.features import FEATURE_COLUMNS


@dataclass
class LoadedModel:
    """Active serving model bundle loaded from disk."""

    model_version: str
    model_sha256: str
    trained_through: str
    data_sha256: str
    model_family: str
    feature_columns: tuple[str, ...]
    estimator: Any
    mlflow_run_id: str | None
    metrics: dict[str, Any]
    artifact_path: Path

    def predict_probability_up(self, feature_row: pd.DataFrame) -> float:
        """Predict calibrated P(next_close > close) in [0, 1] for a single row."""
        ordered = feature_row[list(self.feature_columns)]
        probs = self.estimator.predict_proba(ordered)
        p_up = float(probs[0, 1])
        if not np.isfinite(p_up):
            raise ValueError(f"Non-finite predicted probability: {p_up!r}")
        return float(np.clip(p_up, 0.0, 1.0))


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of an actual serialized model file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    """Manages versioned model artifacts and active serving pointer under model_dir."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.active_pointer = self.model_dir / "active_model.json"

    def save_candidate(
        self,
        *,
        estimator: Any,
        model_version: str,
        model_family: str,
        trained_through: str,
        data_sha256: str,
        metrics: dict[str, Any],
        mlflow_run_id: str | None = None,
        feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
    ) -> LoadedModel:
        """Serialize a candidate model bundle and return its metadata + SHA-256."""
        version_dir = self.model_dir / model_version
        version_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = version_dir / "model.joblib"

        bundle = {
            "model_version": model_version,
            "model_family": model_family,
            "trained_through": trained_through,
            "data_sha256": data_sha256,
            "feature_columns": list(feature_columns),
            "estimator": estimator,
            "mlflow_run_id": mlflow_run_id,
            "metrics": metrics,
        }
        tmp_path = version_dir / "model.joblib.tmp"
        joblib.dump(bundle, tmp_path)
        tmp_path.replace(artifact_path)
        model_sha256 = compute_file_sha256(artifact_path)

        meta = {
            "model_version": model_version,
            "model_sha256": model_sha256,
            "model_family": model_family,
            "trained_through": trained_through,
            "data_sha256": data_sha256,
            "mlflow_run_id": mlflow_run_id,
            "metrics": metrics,
            "artifact_path": artifact_path.as_posix(),
        }
        (version_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
        )

        return LoadedModel(
            model_version=model_version,
            model_sha256=model_sha256,
            trained_through=trained_through,
            data_sha256=data_sha256,
            model_family=model_family,
            feature_columns=feature_columns,
            estimator=estimator,
            mlflow_run_id=mlflow_run_id,
            metrics=metrics,
            artifact_path=artifact_path,
        )

    def promote(
        self,
        model: LoadedModel,
        manifest_path: Path | None = None,
        data_version: str | None = None,
    ) -> dict[str, Any]:
        """Atomically promote a candidate model to be the active serving model."""
        pointer_payload = {
            "model_version": model.model_version,
            "model_sha256": model.model_sha256,
            "model_family": model.model_family,
            "trained_through": model.trained_through,
            "data_sha256": model.data_sha256,
            "data_version": data_version,
            "mlflow_run_id": model.mlflow_run_id,
            "artifact_path": model.artifact_path.as_posix(),
            "metrics": model.metrics,
        }
        tmp_pointer = self.model_dir / "active_model.json.tmp"
        tmp_pointer.write_text(
            json.dumps(pointer_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
        tmp_pointer.replace(self.active_pointer)

        if manifest_path is not None:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(pointer_payload, indent=2, sort_keys=True), encoding="utf-8"
            )
        return pointer_payload

    def next_version_name(self, prefix: str = "nvda-v") -> str:
        """Generate monotonically increasing version identifier (nvda-v1, nvda-v2, ...)."""
        existing = []
        for child in self.model_dir.iterdir():
            if child.is_dir() and child.name.startswith(prefix):
                suffix = child.name[len(prefix) :]
                if suffix.isdigit():
                    existing.append(int(suffix))
        next_num = max(existing, default=0) + 1
        return f"{prefix}{next_num}"

    def load_active(self) -> LoadedModel | None:
        """Load the currently promoted model from disk, or None if unavailable."""
        if not self.active_pointer.exists():
            return None
        try:
            pointer = json.loads(self.active_pointer.read_text(encoding="utf-8"))
            artifact_path = Path(pointer["artifact_path"])
            if not artifact_path.exists():
                # Fallback to relative lookup within model_dir/<version>/model.joblib
                artifact_path = self.model_dir / pointer["model_version"] / "model.joblib"
            if not artifact_path.exists():
                return None

            actual_sha = compute_file_sha256(artifact_path)
            if pointer.get("model_sha256") and actual_sha != pointer["model_sha256"]:
                return None

            bundle = joblib.load(artifact_path)
            return LoadedModel(
                model_version=str(bundle["model_version"]),
                model_sha256=actual_sha,
                trained_through=str(bundle["trained_through"]),
                data_sha256=str(bundle["data_sha256"]),
                model_family=str(bundle["model_family"]),
                feature_columns=tuple(bundle["feature_columns"]),
                estimator=bundle["estimator"],
                mlflow_run_id=pointer.get("mlflow_run_id") or bundle.get("mlflow_run_id"),
                metrics=dict(bundle.get("metrics", {})),
                artifact_path=artifact_path,
            )
        except Exception:
            return None
