"""Explicit operational tool registry invoked by the autonomous AI agent."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from src.agent.drift import DriftReport, evaluate_drift
from src.agent.metrics import (
    DATA_VALIDATION_FAILURES_TOTAL,
    DRIFT_DETECTED_GAUGE,
    DRIFT_STATISTIC_GAUGE,
    MATURED_BRIER_GAUGE,
    MODEL_RETRAINS_TOTAL,
    PREDICTIONS_TOTAL,
    SUBMISSION_FAILURES_TOTAL,
)
from src.agent.store import EvidenceStore
from src.config import FROZEN_POLICY, FrozenPolicy
from src.data.features import build_causal_features
from src.data.validate import SnapshotValidationResult, validate_snapshot
from src.ml.registry import LoadedModel, ModelRegistry
from src.ml.train import TrainingOutcome, train_and_select


class MarketTransport(Protocol):
    """Transport protocol for central market data and submission endpoints."""

    def get_session(self) -> dict[str, Any]: ...
    def get_bars(self, limit: int) -> dict[str, Any]: ...
    def post_prediction(self, payload: Mapping[str, Any]) -> tuple[int | None, dict[str, Any] | None, str | None]: ...
    def post_agent_event(self, payload: Mapping[str, Any]) -> tuple[int | None, dict[str, Any] | None, str | None]: ...


@dataclass(frozen=True)
class ToolSpec:
    """Metadata describing an explicit agent tool."""

    name: str
    description: str
    fn: Callable[..., Any]


class AgentToolKit:
    """Explicit tool suite for fetch, validate, drift check, predict, submit, and retrain."""

    def __init__(
        self,
        *,
        store: EvidenceStore,
        registry: ModelRegistry,
        mlflow_tracking_uri: str | Path,
        manifest_path: str | Path,
        policy: FrozenPolicy = FROZEN_POLICY,
        transport: MarketTransport | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.mlflow_tracking_uri = str(mlflow_tracking_uri)
        self.manifest_path = Path(manifest_path)
        self.policy = policy
        self.transport = transport
        self.tools: dict[str, ToolSpec] = {
            "fetch_bars": ToolSpec("fetch_bars", "Fetch authoritative bars window", self.fetch_bars),
            "validate_snapshot": ToolSpec("validate_snapshot", "Validate OHLCV invariants and compute canonical SHA-256", self.validate_snapshot_tool),
            "check_drift": ToolSpec("check_drift", "Compute distribution PSI/volatility and matured bias drift", self.check_drift),
            "predict": ToolSpec("predict", "Generate calibrated probability_up and envelope", self.build_prediction_envelope),
            "submit": ToolSpec("submit", "Submit persisted prediction envelope idempotently", self.submit_prediction),
            "retrain": ToolSpec("retrain", "Retrain candidate model, run quality gate, and promote/reject", self.retrain_and_gate),
        }

    def list_tool_names(self) -> list[str]:
        return list(self.tools.keys())

    def fetch_bars(self, *, limit: int) -> dict[str, Any]:
        if self.transport is None:
            raise RuntimeError("No central transport configured for fetch_bars.")
        return self.transport.get_bars(limit)

    def validate_snapshot_tool(
        self,
        *,
        raw_bars: Sequence[Mapping[str, Any]],
        as_of: str | None,
    ) -> SnapshotValidationResult:
        res = validate_snapshot(raw_bars, as_of=as_of, require_chronological=True)
        if not res.is_valid:
            DATA_VALIDATION_FAILURES_TOTAL.inc()
        return res

    def check_drift(
        self,
        *,
        clean_bars: Sequence[Mapping[str, Any]],
        matured_outcomes: Sequence[Mapping[str, Any]],
    ) -> DriftReport:
        report = evaluate_drift(
            clean_bars,
            matured_outcomes=matured_outcomes,
            policy=self.policy,
        )
        DRIFT_DETECTED_GAUGE.set(1.0 if report.drift_detected else 0.0)
        DRIFT_STATISTIC_GAUGE.set(report.statistic)
        if report.matured_brier is not None:
            MATURED_BRIER_GAUGE.set(report.matured_brier)
        return report

    def build_prediction_envelope(
        self,
        *,
        roll_no: str,
        session_id: str,
        event_id: str,
        as_of: str,
        target_date: str,
        clean_history: Sequence[Mapping[str, Any]],
        data_sha256: str | None,
        drift_detected: bool,
        model: LoadedModel | None,
    ) -> dict[str, Any]:
        if model is None:
            return {
                "schema_version": "1.0",
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "symbol": "NVDA",
                "as_of": as_of,
                "target_date": target_date,
                "status": "ABSTAINED",
                "direction": None,
                "probability_up": None,
                "model_version": None,
                "model_sha256": None,
                "trained_through": None,
                "data_sha256": data_sha256,
                "drift_detected": drift_detected,
                "reason_code": "MODEL_UNAVAILABLE",
            }

        feat = build_causal_features(clean_history)
        if feat.latest_feature_row is None or feat.latest_date != as_of:
            return {
                "schema_version": "1.0",
                "roll_no": roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "symbol": "NVDA",
                "as_of": as_of,
                "target_date": target_date,
                "status": "ABSTAINED",
                "direction": None,
                "probability_up": None,
                "model_version": model.model_version,
                "model_sha256": model.model_sha256,
                "trained_through": model.trained_through,
                "data_sha256": data_sha256,
                "drift_detected": drift_detected,
                "reason_code": "INSUFFICIENT_DATA",
            }

        prob_up = round(model.predict_probability_up(feat.latest_feature_row), 6)
        direction = "UP" if prob_up > 0.5 else "DOWN"
        return {
            "schema_version": "1.0",
            "roll_no": roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "symbol": "NVDA",
            "as_of": as_of,
            "target_date": target_date,
            "status": "PREDICTED",
            "direction": direction,
            "probability_up": prob_up,
            "model_version": model.model_version,
            "model_sha256": model.model_sha256,
            "trained_through": model.trained_through,
            "data_sha256": data_sha256,
            "drift_detected": drift_detected,
            "reason_code": "OK",
        }

    def submit_prediction(
        self,
        payload: Mapping[str, Any],
        *,
        offline_mode: bool = False,
    ) -> tuple[bool, int | None, dict[str, Any] | None, str | None]:
        """Persist envelope before POST and record attempt + Prometheus counters."""
        self.store.persist_pending_prediction(payload)
        status_label = str(payload.get("status", "ABSTAINED"))

        if offline_mode or self.transport is None:
            receipt = {
                "receipt_id": f"offline-{payload['event_id']}",
                "accepted_at": payload["as_of"],
                "status": "ACCEPTED",
            }
            self.store.record_prediction_attempt(
                payload=payload,
                http_status=201,
                receipt=receipt,
                error=None,
                accepted=True,
            )
            PREDICTIONS_TOTAL.labels(status=status_label).inc()
            return True, 201, receipt, None

        http_status, receipt, error = self.transport.post_prediction(payload)
        accepted = http_status in (200, 201) and receipt is not None
        self.store.record_prediction_attempt(
            payload=payload,
            http_status=http_status,
            receipt=receipt,
            error=error,
            accepted=accepted,
        )
        if accepted:
            PREDICTIONS_TOTAL.labels(status=status_label).inc()
        else:
            SUBMISSION_FAILURES_TOTAL.inc()
        return accepted, http_status, receipt, error

    def retrain_and_gate(
        self,
        *,
        clean_history: Sequence[Mapping[str, Any]],
        session_id: str,
        event_id: str | None,
        trigger_evidence_id: str,
        incumbent_version: str | None,
        incumbent_sha256: str | None,
        data_version_label: str = "replay-live",
        forced_estimator: Any | None = None,
        forced_family: str | None = None,
    ) -> TrainingOutcome | None:
        """Execute candidate training, promotion gate, MLflow logging, and trace persistence."""
        try:
            outcome = train_and_select(
                clean_history,
                model_dir=self.registry.model_dir,
                mlflow_tracking_uri=self.mlflow_tracking_uri,
                manifest_path=self.manifest_path,
                data_version_label=data_version_label,
                trigger_reason=f"drift_trigger:{trigger_evidence_id}",
                policy=self.policy,
                forced_estimator=forced_estimator,
                forced_family=forced_family,
            )
        except Exception as exc:
            MODEL_RETRAINS_TOTAL.labels(outcome="failed").inc()
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="TRAIN",
                outcome="FAILED",
                model_version=incumbent_version,
                details={
                    "trigger_evidence_id": trigger_evidence_id,
                    "error": str(exc),
                },
                enqueue_central=True,
            )
            return None

        self.store.record_agent_event(
            session_id=session_id,
            event_id=event_id,
            action="TRAIN",
            outcome="COMPLETED",
            model_version=outcome.model_version,
            details={
                "trigger_evidence_id": trigger_evidence_id,
                "model_family": outcome.model_family,
                "data_version": data_version_label,
                "data_sha256": outcome.data_sha256,
                "trained_through": outcome.trained_through,
                "mlflow_run_id": outcome.mlflow_run_id,
            },
            enqueue_central=True,
        )

        self.store.record_agent_event(
            session_id=session_id,
            event_id=event_id,
            action="QUALITY_CHECK",
            outcome="PASSED" if outcome.promoted else "FAILED",
            model_version=outcome.model_version,
            details={
                "trigger_evidence_id": trigger_evidence_id,
                "candidate_metrics": outcome.candidate_metrics,
                "incumbent_metrics": outcome.incumbent_metrics,
                "gate_checks": outcome.decision.checks,
                "reason": outcome.decision.reason,
            },
            enqueue_central=True,
        )

        if outcome.promoted:
            MODEL_RETRAINS_TOTAL.labels(outcome="promoted").inc()
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="PROMOTE",
                outcome="DEPLOYED",
                model_version=outcome.model_version,
                details={
                    "old_model_version": incumbent_version,
                    "old_model_sha256": incumbent_sha256,
                    "new_model_version": outcome.model_version,
                    "new_model_sha256": outcome.model_sha256,
                    "mlflow_run_id": outcome.mlflow_run_id,
                    "serving_active": True,
                },
                enqueue_central=True,
            )
            self.store.update_agent_status(
                model_version=outcome.model_version, last_action="PROMOTE"
            )
        else:
            MODEL_RETRAINS_TOTAL.labels(outcome="rejected").inc()
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="REJECT",
                outcome="KEPT_INCUMBENT",
                model_version=incumbent_version,
                details={
                    "rejected_candidate_version": outcome.model_version,
                    "rejected_candidate_sha256": outcome.model_sha256,
                    "incumbent_version": incumbent_version,
                    "incumbent_sha256": incumbent_sha256,
                    "reason": outcome.decision.reason,
                },
                enqueue_central=True,
            )
            self.store.update_agent_status(last_action="REJECT")
        return outcome
