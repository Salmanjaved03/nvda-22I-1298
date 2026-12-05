"""Durable persistence for predictions, receipts, snapshots, history, and evidence."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.data.validate import merge_authoritative_snapshot


def utc_now_rfc3339() -> str:
    """Return current UTC timestamp in RFC 3339 format (trailing Z)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class EvidenceStore:
    """Thread-safe SQLite + JSONL persistence store under EVIDENCE_PATH."""

    def __init__(self, evidence_path: str | Path, roll_no: str) -> None:
        self.root = Path(evidence_path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir = self.root / "snapshots"
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)

        self.predictions_jsonl = self.root / "predictions.jsonl"
        self.agent_events_jsonl = self.root / "agent_events.jsonl"
        self.agent_receipts_jsonl = self.root / "agent_receipts.jsonl"
        self.db_path = self.root / "evidence_state.db"
        self.roll_no = roll_no
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS event_predictions (
                    session_id TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL DEFAULT 0,
                    accepted INTEGER NOT NULL DEFAULT 0,
                    receipt_json TEXT,
                    last_http_status INTEGER,
                    last_error TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, event_id)
                );

                CREATE TABLE IF NOT EXISTS bar_history (
                    date TEXT PRIMARY KEY,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS matured_outcomes (
                    event_id TEXT PRIMARY KEY,
                    as_of TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    probability_up REAL NOT NULL,
                    actual_up INTEGER NOT NULL,
                    brier_loss REAL NOT NULL,
                    settled_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_evidence (
                    evidence_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL DEFAULT 0,
                    delivered INTEGER NOT NULL DEFAULT 0,
                    receipt_json TEXT,
                    last_error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS agent_status (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    roll_no TEXT NOT NULL,
                    last_event_id TEXT,
                    state TEXT NOT NULL,
                    last_action TEXT,
                    model_version TEXT,
                    drift_detected INTEGER NOT NULL DEFAULT 0,
                    last_receipt_id TEXT,
                    retrain_pending INTEGER NOT NULL DEFAULT 0,
                    last_retrain_as_of TEXT,
                    pending_trigger_evidence_id TEXT,
                    updated_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT id FROM agent_status WHERE id = 1").fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO agent_status (
                        id, roll_no, last_event_id, state, last_action,
                        model_version, drift_detected, last_receipt_id,
                        retrain_pending, last_retrain_as_of,
                        pending_trigger_evidence_id, updated_at
                    ) VALUES (1, ?, NULL, 'INITIALIZING', NULL, NULL, 0, NULL, 0, NULL, NULL, ?)
                    """,
                    (self.roll_no, utc_now_rfc3339()),
                )

    def _append_jsonl(self, path: Path, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")

    def archive_raw_snapshot(
        self, event_id: str | None, raw_payload: Mapping[str, Any]
    ) -> Path:
        """Persist raw received /v1/bars response before repair or filtering."""
        tag = event_id or "warmup"
        safe_tag = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tag)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = self.snapshots_dir / f"{safe_tag}_{stamp}.json"
        with self._lock:
            out_path.write_text(
                json.dumps(raw_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return out_path

    def upsert_valid_history(
        self, valid_snapshot_bars: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Merge authoritative valid bars into persistent bar_history."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM bar_history ORDER BY date ASC"
            ).fetchall()
            prior = [dict(r) for r in rows]
            merged = merge_authoritative_snapshot(prior, valid_snapshot_bars)
            if merged:
                min_snap = min(str(b["date"]) for b in valid_snapshot_bars) if valid_snapshot_bars else None
                if min_snap is not None:
                    conn.execute("DELETE FROM bar_history WHERE date >= ?", (min_snap,))
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO bar_history (date, open, high, low, close, volume)
                        VALUES (:date, :open, :high, :low, :close, :volume)
                        """,
                        [b for b in merged if b["date"] >= min_snap],
                    )
            return merged

    def get_valid_history(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT date, open, high, low, close, volume FROM bar_history ORDER BY date ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_event_record(self, session_id: str, event_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM event_predictions WHERE session_id = ? AND event_id = ?",
                (session_id, event_id),
            ).fetchone()
            return dict(row) if row is not None else None

    def persist_pending_prediction(self, payload: Mapping[str, Any]) -> None:
        """Persist exact prediction payload BEFORE sending POST /v1/predictions."""
        session_id = str(payload["session_id"])
        event_id = str(payload["event_id"])
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT session_id FROM event_predictions WHERE session_id = ? AND event_id = ?",
                (session_id, event_id),
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO event_predictions (
                        session_id, event_id, payload_json, attempt_no,
                        accepted, receipt_json, last_http_status, last_error, updated_at
                    ) VALUES (?, ?, ?, 0, 0, NULL, NULL, NULL, ?)
                    """,
                    (session_id, event_id, payload_json, utc_now_rfc3339()),
                )

    def record_prediction_attempt(
        self,
        *,
        payload: Mapping[str, Any],
        http_status: int | None,
        receipt: Mapping[str, Any] | None,
        error: str | None,
        accepted: bool,
    ) -> int:
        """Update durable prediction state and append to predictions.jsonl."""
        session_id = str(payload["session_id"])
        event_id = str(payload["event_id"])
        now = utc_now_rfc3339()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT attempt_no FROM event_predictions WHERE session_id = ? AND event_id = ?",
                (session_id, event_id),
            ).fetchone()
            attempt_no = (int(row["attempt_no"]) if row is not None else 0) + 1
            receipt_json = json.dumps(receipt, ensure_ascii=False) if receipt else None
            conn.execute(
                """
                UPDATE event_predictions
                SET attempt_no = ?, accepted = ?, receipt_json = COALESCE(?, receipt_json),
                    last_http_status = ?, last_error = ?, updated_at = ?
                WHERE session_id = ? AND event_id = ?
                """,
                (
                    attempt_no,
                    1 if accepted else 0,
                    receipt_json,
                    http_status,
                    error,
                    now,
                    session_id,
                    event_id,
                ),
            )
            if accepted and receipt and receipt.get("receipt_id"):
                conn.execute(
                    "UPDATE agent_status SET last_receipt_id = ?, updated_at = ? WHERE id = 1",
                    (str(receipt["receipt_id"]), now),
                )

        self._append_jsonl(
            self.predictions_jsonl,
            {
                "timestamp_utc": now,
                "roll_no": str(payload.get("roll_no", self.roll_no)),
                "session_id": session_id,
                "event_id": event_id,
                "attempt_no": attempt_no,
                "payload": dict(payload),
                "http_status": http_status,
                "receipt": dict(receipt) if receipt is not None else None,
                "error": error,
            },
        )
        return attempt_no

    def get_latest_prediction_payload(self) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT payload_json FROM event_predictions
                ORDER BY updated_at DESC, rowid DESC LIMIT 1
                """
            ).fetchone()
            return json.loads(row["payload_json"]) if row is not None else None

    def get_unaccepted_predictions(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM event_predictions
                WHERE session_id = ? AND accepted = 0
                ORDER BY updated_at ASC
                """,
                (session_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def settle_matured_outcomes(self, valid_bars: Sequence[Mapping[str, Any]]) -> int:
        """Compute actual_up and Brier loss for accepted predictions whose target_date is visible."""
        close_by_date = {str(b["date"]): float(b["close"]) for b in valid_bars}
        settled_now = 0
        now = utc_now_rfc3339()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT event_id, payload_json FROM event_predictions WHERE accepted = 1"
            ).fetchall()
            for row in rows:
                event_id = str(row["event_id"])
                already = conn.execute(
                    "SELECT event_id FROM matured_outcomes WHERE event_id = ?", (event_id,)
                ).fetchone()
                if already is not None:
                    continue
                payload = json.loads(row["payload_json"])
                if payload.get("status") != "PREDICTED":
                    continue
                as_of = str(payload.get("as_of", ""))
                target_date = str(payload.get("target_date", ""))
                p_up = payload.get("probability_up")
                if (
                    p_up is None
                    or as_of not in close_by_date
                    or target_date not in close_by_date
                ):
                    continue
                actual_up = 1 if close_by_date[target_date] > close_by_date[as_of] else 0
                brier_loss = float((float(p_up) - actual_up) ** 2)
                conn.execute(
                    """
                    INSERT INTO matured_outcomes (
                        event_id, as_of, target_date, probability_up,
                        actual_up, brier_loss, settled_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (event_id, as_of, target_date, float(p_up), actual_up, brier_loss, now),
                )
                settled_now += 1
        return settled_now

    def get_matured_outcomes(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM matured_outcomes ORDER BY as_of ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def record_agent_event(
        self,
        *,
        session_id: str,
        event_id: str | None,
        action: str,
        outcome: str,
        model_version: str | None,
        details: Mapping[str, Any],
        enqueue_central: bool = False,
        evidence_id: str | None = None,
    ) -> str:
        """Append local agent_events.jsonl trace and optionally enqueue central v2 evidence."""
        now = utc_now_rfc3339()
        ev_id = evidence_id or f"{(event_id or 'session')[:32]}-{action.lower()}-{uuid.uuid4().hex[:10]}"
        ev_id = ev_id[:128]

        local_record = {
            "timestamp_utc": now,
            "roll_no": self.roll_no,
            "session_id": session_id,
            "event_id": event_id,
            "action": action,
            "outcome": outcome,
            "model_version": model_version,
            "details": dict(details),
        }
        self._append_jsonl(self.agent_events_jsonl, local_record)

        if enqueue_central:
            central_payload = {
                "schema_version": "1.0",
                "roll_no": self.roll_no,
                "session_id": session_id,
                "event_id": event_id,
                "evidence_id": ev_id,
                "timestamp_utc": now,
                "model_version": model_version,
                "action": action,
                "outcome": outcome,
                "details": dict(details),
            }
            payload_json = json.dumps(central_payload, ensure_ascii=False, separators=(",", ":"))
            # Enforce central 64 KiB payload cap safely
            if len(payload_json.encode("utf-8")) > 60000:
                central_payload["details"] = {"truncated": True, "summary": str(details)[:1024]}
                payload_json = json.dumps(central_payload, ensure_ascii=False, separators=(",", ":"))

            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO pending_evidence (
                        evidence_id, session_id, payload_json, attempt_no,
                        delivered, receipt_json, last_error, created_at, updated_at
                    ) VALUES (?, ?, ?, 0, 0, NULL, NULL, ?, ?)
                    """,
                    (ev_id, session_id, payload_json, now, now),
                )
        return ev_id

    def get_pending_evidence(self, session_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if session_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM pending_evidence
                    WHERE delivered = 0 AND session_id = ?
                    ORDER BY created_at ASC
                    """,
                    (session_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM pending_evidence WHERE delivered = 0 ORDER BY created_at ASC"
                ).fetchall()
            return [dict(r) for r in rows]

    def record_evidence_attempt(
        self,
        *,
        payload: Mapping[str, Any],
        http_status: int | None,
        receipt: Mapping[str, Any] | None,
        error: str | None,
        delivered: bool,
    ) -> None:
        evidence_id = str(payload["evidence_id"])
        now = utc_now_rfc3339()
        with self._lock, self._connect() as conn:
            receipt_json = json.dumps(receipt, ensure_ascii=False) if receipt else None
            conn.execute(
                """
                UPDATE pending_evidence
                SET attempt_no = attempt_no + 1,
                    delivered = CASE WHEN ? = 1 THEN 1 ELSE delivered END,
                    receipt_json = COALESCE(?, receipt_json),
                    last_error = ?,
                    updated_at = ?
                WHERE evidence_id = ?
                """,
                (1 if delivered else 0, receipt_json, error, now, evidence_id),
            )

        self._append_jsonl(
            self.agent_receipts_jsonl,
            {
                "payload": dict(payload),
                "http_status": http_status,
                "receipt": dict(receipt) if receipt is not None else None,
                "timestamp_utc": now,
                "error": error,
            },
        )

    def update_agent_status(
        self,
        *,
        last_event_id: str | None = None,
        state: str | None = None,
        last_action: str | None = None,
        model_version: str | None = None,
        drift_detected: bool | None = None,
        retrain_pending: bool | None = None,
        last_retrain_as_of: str | None = None,
        pending_trigger_evidence_id: str | None = None,
        clear_pending_retrain: bool = False,
    ) -> dict[str, Any]:
        now = utc_now_rfc3339()
        with self._lock, self._connect() as conn:
            current = dict(
                conn.execute("SELECT * FROM agent_status WHERE id = 1").fetchone()
            )
            next_event_id = last_event_id if last_event_id is not None else current["last_event_id"]
            next_state = state if state is not None else current["state"]
            next_action = last_action if last_action is not None else current["last_action"]
            next_model = model_version if model_version is not None else current["model_version"]
            next_drift = (
                (1 if drift_detected else 0)
                if drift_detected is not None
                else current["drift_detected"]
            )
            if clear_pending_retrain:
                next_pending = 0
                next_trig = None
            else:
                next_pending = (
                    (1 if retrain_pending else 0)
                    if retrain_pending is not None
                    else current["retrain_pending"]
                )
                next_trig = (
                    pending_trigger_evidence_id
                    if pending_trigger_evidence_id is not None
                    else current["pending_trigger_evidence_id"]
                )
            next_retrain_as_of = (
                last_retrain_as_of
                if last_retrain_as_of is not None
                else current["last_retrain_as_of"]
            )
            conn.execute(
                """
                UPDATE agent_status
                SET last_event_id = ?, state = ?, last_action = ?,
                    model_version = ?, drift_detected = ?,
                    retrain_pending = ?, last_retrain_as_of = ?,
                    pending_trigger_evidence_id = ?, updated_at = ?
                WHERE id = 1
                """,
                (
                    next_event_id,
                    next_state,
                    next_action,
                    next_model,
                    next_drift,
                    next_pending,
                    next_retrain_as_of,
                    next_trig,
                    now,
                ),
            )
        return self.get_agent_status()

    def get_agent_status(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = dict(conn.execute("SELECT * FROM agent_status WHERE id = 1").fetchone())
            return {
                "roll_no": row["roll_no"],
                "last_event_id": row["last_event_id"],
                "state": row["state"],
                "last_action": row["last_action"],
                "model_version": row["model_version"],
                "drift_detected": bool(row["drift_detected"]),
                "last_receipt_id": row["last_receipt_id"],
                "retrain_pending": bool(row["retrain_pending"]),
                "last_retrain_as_of": row["last_retrain_as_of"],
                "pending_trigger_evidence_id": row["pending_trigger_evidence_id"],
            }
