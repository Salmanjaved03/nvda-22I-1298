"""Autonomous operational AI agent for event decisions, drift response, and retraining."""

from __future__ import annotations

import threading
import time
from typing import Any, Mapping, Sequence

from src.agent.metrics import EVIDENCE_FAILURES_TOTAL, PREDICTION_LATENCY_SECONDS
from src.agent.store import EvidenceStore
from src.agent.tools import AgentToolKit, MarketTransport
from src.config import FROZEN_POLICY, FrozenPolicy
from src.data.features import build_causal_features
from src.data.validate import compute_data_sha256, validate_snapshot
from src.ml.registry import ModelRegistry


class OperationalAgent:
    """Policy-driven tool-calling agent managing lifecycle events and autonomous adaptation."""

    def __init__(
        self,
        *,
        roll_no: str,
        store: EvidenceStore,
        registry: ModelRegistry,
        mlflow_tracking_uri: str,
        manifest_path: str,
        policy: FrozenPolicy = FROZEN_POLICY,
        transport: MarketTransport | None = None,
        offline_mode: bool = False,
        async_retrain: bool = True,
    ) -> None:
        self.roll_no = roll_no
        self.store = store
        self.registry = registry
        self.policy = policy
        self.transport = transport
        self.offline_mode = offline_mode
        self.async_retrain = async_retrain
        self.toolkit = AgentToolKit(
            store=store,
            registry=registry,
            mlflow_tracking_uri=mlflow_tracking_uri,
            manifest_path=manifest_path,
            policy=policy,
            transport=transport,
        )
        self._retrain_lock = threading.Lock()
        self._retrain_thread: threading.Thread | None = None

        active = self.registry.load_active()
        self.store.update_agent_status(
            state="IDLE",
            model_version=active.model_version if active else None,
        )

    def warm_up_history(self, bars: Sequence[Mapping[str, Any]], session_id: str) -> int:
        """Validate and store warm-up bars (e.g., WAITING phase or offline startup)."""
        res = validate_snapshot(bars, as_of=None, require_chronological=True)
        if res.valid_bars:
            merged = self.store.upsert_valid_history(res.valid_bars)
            self.store.record_agent_event(
                session_id=session_id,
                event_id=None,
                action="FETCH",
                outcome="WARMUP_LOADED" if res.is_valid else "WARMUP_PARTIAL",
                model_version=self._active_version(),
                details={"valid_bars": len(merged), "errors": len(res.errors)},
                enqueue_central=False,
            )
            return len(merged)
        return len(self.store.get_valid_history())

    def _active_version(self) -> str | None:
        active = self.registry.load_active()
        return active.model_version if active else None

    def process_open_event(
        self,
        session_info: Mapping[str, Any],
        bars_response: Mapping[str, Any] | None = None,
        *,
        bars_limit: int = 750,
    ) -> dict[str, Any]:
        """Handle a single OPEN event idempotently without blocking on retraining."""
        start_time = time.perf_counter()
        session_id = str(session_info["session_id"])
        event_id = str(session_info["event_id"])
        as_of = str(session_info["as_of"])
        target_date = str(session_info["next_session"])

        existing = self.store.get_event_record(session_id, event_id)
        if existing is not None:
            if int(existing["accepted"]) == 1:
                self.store.update_agent_status(
                    last_event_id=event_id,
                    state="ACCEPTED",
                    last_action="SUBMIT",
                )
                return {
                    "accepted": True,
                    "duplicate_skipped": True,
                    "payload": existing["payload_json"],
                }

            # Retry exact previously persisted envelope (never recompute!)
            import json

            persisted_payload = json.loads(existing["payload_json"])
            accepted, status_code, receipt, error = self.toolkit.submit_prediction(
                persisted_payload, offline_mode=self.offline_mode
            )
            self.store.update_agent_status(
                last_event_id=event_id,
                state="ACCEPTED" if accepted else "RETRY_PENDING",
                last_action="SUBMIT",
            )
            return {
                "accepted": accepted,
                "retried": True,
                "http_status": status_code,
                "receipt": receipt,
                "error": error,
                "payload": persisted_payload,
            }

        self.store.update_agent_status(last_event_id=event_id, state="PROCESSING", last_action="FETCH")

        if bars_response is None:
            bars_response = self.toolkit.fetch_bars(limit=bars_limit)

        # Verify event identity consistency before processing
        if (
            str(bars_response.get("session_id")) != session_id
            or str(bars_response.get("event_id")) != event_id
            or str(bars_response.get("as_of")) != as_of
        ):
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="ERROR",
                outcome="EVENT_MISMATCH",
                model_version=self._active_version(),
                details={
                    "expected": {"session_id": session_id, "event_id": event_id, "as_of": as_of},
                    "received": {
                        "session_id": bars_response.get("session_id"),
                        "event_id": bars_response.get("event_id"),
                        "as_of": bars_response.get("as_of"),
                    },
                },
                enqueue_central=True,
            )
            self.store.update_agent_status(state="IDLE", last_action="ERROR")
            return {"accepted": False, "mismatch": True}

        self.store.archive_raw_snapshot(event_id, bars_response)
        raw_bars = list(bars_response.get("bars") or [])
        self.store.record_agent_event(
            session_id=session_id,
            event_id=event_id,
            action="FETCH",
            outcome="OK",
            model_version=self._active_version(),
            details={"bar_count": len(raw_bars), "as_of": as_of},
            enqueue_central=False,
        )

        # Validate received snapshot before any drift check or feature build
        val_result = self.toolkit.validate_snapshot_tool(raw_bars=raw_bars, as_of=as_of)
        if not val_result.is_valid:
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="VALIDATE",
                outcome="FAILED",
                model_version=self._active_version(),
                details={
                    "as_of_valid": val_result.as_of_valid,
                    "error_count": len(val_result.errors),
                    "errors": val_result.error_summary,
                },
                enqueue_central=True,
            )

        # Merge any clean valid bars (excluding duplicates/invalid rows) into durable history
        clean_history = (
            self.store.upsert_valid_history(val_result.valid_bars)
            if val_result.valid_bars
            else self.store.get_valid_history()
        )
        if clean_history:
            self.store.settle_matured_outcomes(clean_history)

        active_model = self.registry.load_active()
        active_ver = active_model.model_version if active_model else None

        # Decide whether prediction can safely proceed or must abstain due to invalid data
        if not val_result.as_of_valid:
            payload = {
                "schema_version": "1.0",
                "roll_no": self.roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "symbol": "NVDA",
                "as_of": as_of,
                "target_date": target_date,
                "status": "ABSTAINED",
                "direction": None,
                "probability_up": None,
                "model_version": active_ver,
                "model_sha256": active_model.model_sha256 if active_model else None,
                "trained_through": active_model.trained_through if active_model else None,
                "data_sha256": val_result.data_sha256,
                "drift_detected": bool(self.store.get_agent_status()["drift_detected"]),
                "reason_code": "INVALID_DATA",
            }
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="ABSTAIN",
                outcome="INVALID_DATA",
                model_version=active_ver,
                details={"reason_code": "INVALID_DATA", "errors": val_result.error_summary},
                enqueue_central=True,
            )
            accepted, status_code, receipt, error = self.toolkit.submit_prediction(
                payload, offline_mode=self.offline_mode
            )
            PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)
            self.store.update_agent_status(
                last_event_id=event_id,
                state="ACCEPTED" if accepted else "RETRY_PENDING",
                last_action="ABSTAIN",
                model_version=active_ver,
            )
            return {
                "accepted": accepted,
                "http_status": status_code,
                "receipt": receipt,
                "error": error,
                "payload": payload,
            }

        # Run drift & matured-bias check on clean validated history
        matured = self.store.get_matured_outcomes()
        drift_report = self.toolkit.check_drift(
            clean_bars=clean_history, matured_outcomes=matured
        )
        drift_ev_id = self.store.record_agent_event(
            session_id=session_id,
            event_id=event_id,
            action="DRIFT_CHECK",
            outcome="DETECTED" if drift_report.drift_detected else "CLEAR",
            model_version=active_ver,
            details={
                "statistic": drift_report.statistic,
                "threshold": drift_report.threshold,
                **drift_report.details,
            },
            enqueue_central=True,
        )

        # Generate prediction BEFORE retraining so deadline is never risked
        snapshot_sha = val_result.data_sha256 or compute_data_sha256(raw_bars)
        payload = self.toolkit.build_prediction_envelope(
            roll_no=self.roll_no,
            session_id=session_id,
            event_id=event_id,
            as_of=as_of,
            target_date=target_date,
            clean_history=clean_history,
            data_sha256=snapshot_sha,
            drift_detected=drift_report.drift_detected,
            model=active_model,
        )
        action_name = "PREDICT" if payload["status"] == "PREDICTED" else "ABSTAIN"
        self.store.record_agent_event(
            session_id=session_id,
            event_id=event_id,
            action=action_name,
            outcome=payload["reason_code"],
            model_version=active_ver,
            details={
                "direction": payload["direction"],
                "probability_up": payload["probability_up"],
                "as_of": as_of,
                "target_date": target_date,
            },
            enqueue_central=(payload["status"] == "ABSTAINED"),
        )

        accepted, status_code, receipt, error = self.toolkit.submit_prediction(
            payload, offline_mode=self.offline_mode
        )
        PREDICTION_LATENCY_SECONDS.observe(time.perf_counter() - start_time)

        self.store.record_agent_event(
            session_id=session_id,
            event_id=event_id,
            action="SUBMIT",
            outcome="ACCEPTED" if accepted else "FAILED",
            model_version=active_ver,
            details={
                "http_status": status_code,
                "receipt_id": receipt.get("receipt_id") if receipt else None,
                "error": error,
            },
            enqueue_central=False,
        )
        self.store.update_agent_status(
            last_event_id=event_id,
            state="ACCEPTED" if accepted else "RETRY_PENDING",
            last_action="SUBMIT",
            model_version=active_ver,
            drift_detected=drift_report.drift_detected,
        )

        # Autonomous drift response: trigger retraining (or resume previously blocked attempt)
        self._handle_drift_retrain_trigger(
            clean_history=clean_history,
            session_id=session_id,
            event_id=event_id,
            as_of=as_of,
            drift_report_detected=drift_report.drift_detected,
            drift_ev_id=drift_ev_id,
            active_ver=active_ver,
            active_sha=active_model.model_sha256 if active_model else None,
        )

        return {
            "accepted": accepted,
            "http_status": status_code,
            "receipt": receipt,
            "error": error,
            "payload": payload,
            "drift_detected": drift_report.drift_detected,
        }

    def _handle_drift_retrain_trigger(
        self,
        *,
        clean_history: Sequence[Mapping[str, Any]],
        session_id: str,
        event_id: str | None,
        as_of: str,
        drift_report_detected: bool,
        drift_ev_id: str,
        active_ver: str | None,
        active_sha: str | None,
    ) -> None:
        status = self.store.get_agent_status()
        retrain_pending = bool(status["retrain_pending"])
        last_retrain_as_of = status["last_retrain_as_of"]

        new_actionable_drift = drift_report_detected and (last_retrain_as_of != as_of)
        if not new_actionable_drift and not retrain_pending:
            return

        trig_id = (
            drift_ev_id
            if new_actionable_drift
            else (status.get("pending_trigger_evidence_id") or drift_ev_id)
        )
        feat = build_causal_features(clean_history)
        n_labeled = len(feat.X)

        if not retrain_pending or new_actionable_drift:
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="RETRAIN_REQUESTED",
                outcome="INITIATED" if n_labeled >= self.policy.min_training_rows else "BLOCKED_INSUFFICIENT_DATA",
                model_version=active_ver,
                details={
                    "trigger_evidence_id": trig_id,
                    "available_labeled_rows": n_labeled,
                    "required_labeled_rows": self.policy.min_training_rows,
                },
                enqueue_central=True,
            )

        if n_labeled < self.policy.min_training_rows:
            self.store.record_agent_event(
                session_id=session_id,
                event_id=event_id,
                action="TRAIN",
                outcome="BLOCKED_INSUFFICIENT_DATA",
                model_version=active_ver,
                details={
                    "trigger_evidence_id": trig_id,
                    "available_labeled_rows": n_labeled,
                    "required_labeled_rows": self.policy.min_training_rows,
                },
                enqueue_central=True,
            )
            self.store.update_agent_status(
                retrain_pending=True,
                pending_trigger_evidence_id=trig_id,
            )
            return

        # Sufficient data available: run retrain (sync in tests/offline or async thread in live replay)
        self.store.update_agent_status(
            clear_pending_retrain=True,
            last_retrain_as_of=as_of,
            state="RETRAINING",
            last_action="RETRAIN_REQUESTED",
        )

        def _worker() -> None:
            with self._retrain_lock:
                self.toolkit.retrain_and_gate(
                    clean_history=list(clean_history),
                    session_id=session_id,
                    event_id=event_id,
                    trigger_evidence_id=trig_id,
                    incumbent_version=active_ver,
                    incumbent_sha256=active_sha,
                    data_version_label=f"replay-{as_of}",
                )
                self.store.update_agent_status(
                    state="IDLE",
                    model_version=self._active_version(),
                )

        if self.async_retrain:
            t = threading.Thread(target=_worker, daemon=True, name="nvda-retrain")
            self._retrain_thread = t
            t.start()
        else:
            _worker()

    def wait_for_retrain(self, timeout: float = 30.0) -> None:
        if self._retrain_thread is not None and self._retrain_thread.is_alive():
            self._retrain_thread.join(timeout=timeout)

    def flush_pending_evidence(self, session_id: str | None = None) -> int:
        """Deliver queued central v2 /v1/agent-events records without blocking predictions."""
        if self.offline_mode or self.transport is None:
            return 0
        import json

        delivered_count = 0
        for row in self.store.get_pending_evidence(session_id=session_id):
            payload = json.loads(row["payload_json"])
            http_status, receipt, error = self.transport.post_agent_event(payload)
            delivered = http_status in (200, 201) and receipt is not None
            self.store.record_evidence_attempt(
                payload=payload,
                http_status=http_status,
                receipt=receipt,
                error=error,
                delivered=delivered,
            )
            if delivered:
                delivered_count += 1
            else:
                EVIDENCE_FAILURES_TOTAL.inc()
        return delivered_count

    def settle_finished(self, bars: Sequence[Mapping[str, Any]], session_id: str) -> int:
        """Settle final delayed labels on FINISHED phase."""
        res = validate_snapshot(bars, as_of=None, require_chronological=True)
        if not res.valid_bars:
            return 0
        merged = self.store.upsert_valid_history(res.valid_bars)
        settled = self.store.settle_matured_outcomes(merged)
        matured = self.store.get_matured_outcomes()
        if matured:
            drift_report = self.toolkit.check_drift(clean_bars=merged, matured_outcomes=matured)
            self.store.record_agent_event(
                session_id=session_id,
                event_id=None,
                action="DRIFT_CHECK",
                outcome="FINAL_SETTLEMENT",
                model_version=self._active_version(),
                details={
                    "settled_now": settled,
                    "total_matured": len(matured),
                    "matured_brier": drift_report.matured_brier,
                },
                enqueue_central=True,
            )
        self.store.update_agent_status(state="FINISHED")
        return settled
