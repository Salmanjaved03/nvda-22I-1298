"""Runtime configuration and frozen operational thresholds."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrozenPolicy:
    """Immutable ML, drift, and promotion-gate policy thresholds.

    These thresholds are intentionally frozen in source code so runtime
    environment overrides cannot alter evaluation/retraining rules in replay.
    """

    min_training_rows: int = 120
    min_validation_rows: int = 40
    min_retrain_labeled_rows: int = 60
    baseline_window: int = 60
    drift_reference_window: int = 120
    drift_recent_window: int = 20
    psi_threshold: float = 0.25
    vol_ratio_threshold: float = 2.0
    bias_min_matured: int = 10
    bias_brier_threshold: float = 0.30
    bias_abs_error_threshold: float = 0.20
    max_brier_degradation: float = 0.005
    min_prob_std: float = 0.005


FROZEN_POLICY = FrozenPolicy()


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    roll_no: str
    data_mode: str
    dataset_path: Path
    market_api_url: str
    market_api_token: str
    session_id: str
    poll_seconds: float
    bars_limit: int
    evidence_path: Path
    mlflow_tracking_uri: str
    model_dir: Path
    log_level: str

    @classmethod
    def from_env(cls) -> "Settings":
        roll_no = os.environ.get("ROLL_NO", "").strip()
        if not roll_no:
            raise ValueError("ROLL_NO must be configured and non-empty.")

        data_mode = os.environ.get("DATA_MODE", "offline").strip().lower()
        if data_mode not in {"offline", "replay"}:
            raise ValueError(f"DATA_MODE must be 'offline' or 'replay', got {data_mode!r}")

        market_api_url = os.environ.get("MARKET_API_URL", "").strip().rstrip("/")
        market_api_token = os.environ.get("MARKET_API_TOKEN", "").strip()
        session_id = os.environ.get("SESSION_ID", "").strip()

        if data_mode == "replay":
            missing = [
                name
                for name, val in [
                    ("MARKET_API_URL", market_api_url),
                    ("MARKET_API_TOKEN", market_api_token),
                    ("SESSION_ID", session_id),
                ]
                if not val
            ]
            if missing:
                raise ValueError(
                    f"Missing required replay credentials/config: {', '.join(missing)}"
                )

        poll_seconds = float(os.environ.get("POLL_SECONDS", "5"))
        if poll_seconds <= 0:
            raise ValueError(f"POLL_SECONDS must be positive, got {poll_seconds}")

        bars_limit = int(os.environ.get("BARS_LIMIT", "750"))
        if not (1 <= bars_limit <= 1500):
            raise ValueError(f"BARS_LIMIT must be in [1, 1500], got {bars_limit}")

        evidence_path = Path(os.environ.get("EVIDENCE_PATH", "/evidence"))
        dataset_path = Path(os.environ.get("DATASET_PATH", "/data/nvda.csv"))
        mlflow_tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI", f"sqlite:///{(evidence_path / 'mlflow.db').as_posix()}"
        )
        model_dir = Path(os.environ.get("MODEL_DIR", str(evidence_path / "models")))
        log_level = os.environ.get("LOG_LEVEL", "INFO").strip().upper()

        return cls(
            roll_no=roll_no,
            data_mode=data_mode,
            dataset_path=dataset_path,
            market_api_url=market_api_url,
            market_api_token=market_api_token,
            session_id=session_id,
            poll_seconds=poll_seconds,
            bars_limit=bars_limit,
            evidence_path=evidence_path,
            mlflow_tracking_uri=mlflow_tracking_uri,
            model_dir=model_dir,
            log_level=log_level,
        )
