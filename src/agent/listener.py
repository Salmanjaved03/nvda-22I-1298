"""Background listener orchestrating offline bootstrap and replay polling loops."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.agent.orchestrator import OperationalAgent
from src.agent.store import EvidenceStore
from src.client.market_api import (
    MarketAPIClient,
    MarketAPIError,
    TransientMarketAPIError,
)
from src.config import FROZEN_POLICY, Settings
from src.data.ingest import load_csv_bars
from src.ml.registry import ModelRegistry
from src.ml.train import train_and_select

logger = logging.getLogger("nvda.listener")

_NON_RETRYABLE_STATUSES = {401, 403, 409, 413, 422}
_RETRY_AFTER_RE = re.compile(r"retry_after=([0-9]+(?:\.[0-9]+)?)")


def _parse_utc(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    try:
        norm = ts_str.replace("Z", "+00:00")
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _extract_retry_after_from_error(err: str | None) -> float | None:
    if not err:
        return None
    match = _RETRY_AFTER_RE.search(err)
    return float(match.group(1)) if match else None


class ServiceRuntime:
    """Owns EvidenceStore, ModelRegistry, OperationalAgent, and offline/replay loop."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: MarketAPIClient | None = None,
        async_retrain: bool = True,
        bootstrap_if_missing: bool = True,
    ) -> None:
        self.settings = settings
        self.store = EvidenceStore(settings.evidence_path, roll_no=settings.roll_no)
        self.registry = ModelRegistry(settings.model_dir)
        if bootstrap_if_missing:
            self._bootstrap_model_if_missing()

        if settings.data_mode == "replay" and client is None:
            client = MarketAPIClient(
                settings.market_api_url, settings.market_api_token
            )
        self.client = client

        self.agent = OperationalAgent(
            roll_no=settings.roll_no,
            store=self.store,
            registry=self.registry,
            mlflow_tracking_uri=settings.mlflow_tracking_uri,
            manifest_path=str(settings.evidence_path / "model_manifest.json"),
            policy=FROZEN_POLICY,
            transport=client,
            offline_mode=(settings.data_mode == "offline"),
            async_retrain=async_retrain,
        )

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._warmed_up = False
        self._finished_settled = False
        self._evidence_deadline: datetime | None = None

    def _bootstrap_model_if_missing(self) -> None:
        """Load bundled fallback model or train offline if MODEL_DIR is unpopulated."""
        if self.registry.load_active() is not None:
            return
        # Check repo-bundled /app/evidence/models if EVIDENCE_PATH is an empty volume
        bundled_dir = Path("evidence/models")
        if bundled_dir.exists() and bundled_dir.resolve() != self.registry.model_dir.resolve():
            bundled_reg = ModelRegistry(bundled_dir)
            bundled_model = bundled_reg.load_active()
            if bundled_model is not None:
                saved = self.registry.save_candidate(
                    estimator=bundled_model.estimator,
                    model_version=bundled_model.model_version,
                    model_family=bundled_model.model_family,
                    trained_through=bundled_model.trained_through,
                    data_sha256=bundled_model.data_sha256,
                    metrics=bundled_model.metrics,
                    mlflow_run_id=bundled_model.mlflow_run_id,
                    feature_columns=bundled_model.feature_columns,
                )
                self.registry.promote(
                    saved,
                    manifest_path=self.settings.evidence_path / "model_manifest.json",
                )
                return

        if self.settings.dataset_path.exists():
            bars = load_csv_bars(self.settings.dataset_path)
            train_and_select(
                bars,
                model_dir=self.registry.model_dir,
                mlflow_tracking_uri=self.settings.mlflow_tracking_uri,
                manifest_path=self.settings.evidence_path / "model_manifest.json",
                data_version_label="offline-bootstrap",
                trigger_reason="startup_bootstrap",
            )

    def run_offline_once(self) -> dict[str, Any] | None:
        """Warm up from DATASET_PATH and record an offline validation/prediction check."""
        if not self.settings.dataset_path.exists():
            return None
        bars = load_csv_bars(self.settings.dataset_path)
        if len(bars) < 25:
            return None
        self.agent.warm_up_history(bars[:-1], session_id="offline")
        latest_bar = bars[-1]
        as_of = str(latest_bar["date"])
        return self.agent.process_open_event(
            {
                "session_id": "offline",
                "event_id": f"offline-{as_of}",
                "as_of": as_of,
                "next_session": "next-trading-session",
            },
            bars_response={
                "session_id": "offline",
                "event_id": f"offline-{as_of}",
                "as_of": as_of,
                "bars": bars[-self.settings.bars_limit :],
            },
        )

    def step_replay(self) -> tuple[bool, float]:
        """Execute one replay polling iteration.

        Returns ``(should_continue, recommended_sleep_seconds)``.
        """
        assert self.client is not None
        default_sleep = self.settings.poll_seconds
        try:
            session = self.client.get_session()
        except TransientMarketAPIError as exc:
            wait_s = exc.retry_after if exc.retry_after is not None else default_sleep
            return True, max(0.2, min(wait_s, 30.0))
        except MarketAPIError as exc:
            logger.error("Non-retryable /v1/session error: %s", exc)
            self.store.record_agent_event(
                session_id=self.settings.session_id,
                event_id=None,
                action="ERROR",
                outcome="SESSION_POLL_ERROR",
                model_version=self.agent._active_version(),
                details={"status_code": exc.status_code, "error": exc.message},
                enqueue_central=False,
            )
            return True, default_sleep

        poll_sleep = float(session.get("poll_seconds") or default_sleep)
        phase = str(session.get("phase", "")).upper()
        sess_id = str(session.get("session_id", ""))
        if sess_id != self.settings.session_id:
            logger.error("Session mismatch: expected %s got %s", self.settings.session_id, sess_id)
            return True, poll_sleep

        ev_deadline = _parse_utc(session.get("evidence_deadline_utc"))
        if ev_deadline is not None:
            self._evidence_deadline = ev_deadline

        if phase == "WAITING":
            self.store.update_agent_status(state="WAITING")
            if not self._warmed_up:
                try:
                    bars_resp = self.client.get_bars(self.settings.bars_limit)
                    self.agent.warm_up_history(bars_resp.get("bars") or [], session_id=sess_id)
                    self._warmed_up = True
                except (TransientMarketAPIError, MarketAPIError) as exc:
                    logger.warning("Warm-up /v1/bars deferred: %s", exc)
            return True, poll_sleep

        if phase == "OPEN":
            event_id = str(session["event_id"])
            existing = self.store.get_event_record(sess_id, event_id)
            if existing is not None and int(existing["accepted"]) == 1:
                self.agent.flush_pending_evidence(session_id=sess_id)
                return True, poll_sleep

            if existing is not None and int(existing.get("last_http_status") or 0) in _NON_RETRYABLE_STATUSES:
                self.agent.flush_pending_evidence(session_id=sess_id)
                return True, poll_sleep

            bars_resp = None
            if existing is None:
                try:
                    bars_resp = self.client.get_bars(self.settings.bars_limit)
                except TransientMarketAPIError as exc:
                    wait_s = exc.retry_after if exc.retry_after is not None else min(1.0, poll_sleep)
                    return True, max(0.1, wait_s)
                except MarketAPIError as exc:
                    logger.error("Non-retryable /v1/bars error: %s", exc)
                    return True, poll_sleep

            result = self.agent.process_open_event(
                session, bars_response=bars_resp, bars_limit=self.settings.bars_limit
            )
            if result.get("mismatch"):
                return True, 0.1

            # Retry transient submission errors immediately within deadline
            deadline = _parse_utc(session.get("deadline_utc"))
            while (
                not result.get("accepted")
                and result.get("http_status") not in _NON_RETRYABLE_STATUSES
            ):
                if deadline is not None and datetime.now(timezone.utc) >= deadline:
                    break
                retry_wait = _extract_retry_after_from_error(result.get("error"))
                time.sleep(min(retry_wait if retry_wait is not None else 0.5, 2.0))
                result = self.agent.process_open_event(
                    session, bars_response=None, bars_limit=self.settings.bars_limit
                )

            self.agent.flush_pending_evidence(session_id=sess_id)
            return True, poll_sleep

        if phase == "CLOSED":
            self.store.update_agent_status(state="CLOSED")
            # Retry identical payload only if transient failure occurred earlier (never 409/422)
            for row in self.store.get_unaccepted_predictions(sess_id):
                last_code = int(row.get("last_http_status") or 0)
                if last_code in _NON_RETRYABLE_STATUSES:
                    continue
                payload = json.loads(row["payload_json"])
                self.agent.toolkit.submit_prediction(payload, offline_mode=False)
            self.agent.flush_pending_evidence(session_id=sess_id)
            return True, poll_sleep

        if phase == "FINISHED":
            if not self._finished_settled:
                try:
                    bars_resp = self.client.get_bars(self.settings.bars_limit)
                    self.agent.settle_finished(bars_resp.get("bars") or [], session_id=sess_id)
                    self._finished_settled = True
                except (TransientMarketAPIError, MarketAPIError) as exc:
                    logger.warning("FINISHED /v1/bars fetch deferred: %s", exc)
                    return True, min(1.0, poll_sleep)

            self.agent.wait_for_retrain(timeout=30.0)
            self.agent.flush_pending_evidence(session_id=sess_id)
            pending = self.store.get_pending_evidence(session_id=sess_id)
            if not pending:
                return False, 0.0
            if (
                self._evidence_deadline is not None
                and datetime.now(timezone.utc) >= self._evidence_deadline
            ):
                return False, 0.0
            return True, min(1.0, poll_sleep)

        return True, poll_sleep

    def _run_loop(self) -> None:
        if self.settings.data_mode == "offline":
            try:
                self.run_offline_once()
            except Exception as exc:
                logger.exception("Offline initialization error: %s", exc)
            return

        while not self._stop_event.is_set():
            should_continue, sleep_s = self.step_replay()
            if not should_continue:
                break
            self._stop_event.wait(timeout=max(0.1, sleep_s))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name="nvda-service-listener"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self.client is not None:
            self.client.close()
