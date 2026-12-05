"""Local mock of the Instructor Market API (v1 predictions + v2 agent-events)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
import httpx


class SyncASGITransport(httpx.BaseTransport):
    """Synchronous httpx transport wrapping FastAPI TestClient for deterministic tests."""

    def __init__(self, app: FastAPI) -> None:
        self._tc = TestClient(app)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        resp = self._tc.request(
            method=request.method,
            url=str(request.url),
            headers=dict(request.headers),
            content=request.read(),
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=resp.headers,
            content=resp.content,
        )


@dataclass
class MockStep:
    """One state in a mock replay timeline."""

    phase: str  # WAITING, OPEN, CLOSED, FINISHED
    as_of: str | None
    next_session: str | None
    event_id: str | None
    bars: list[dict[str, Any]]
    poll_seconds: float = 0.2
    deadline_seconds: int = 90
    inject_post_error: tuple[int, float | None] | None = None  # (status_code, retry_after)


@dataclass
class MockMarketState:
    session_id: str
    roll_no: str
    token: str
    steps: list[MockStep]
    step_idx: int = 0
    predictions: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = field(
        default_factory=dict
    )
    evidence: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = field(
        default_factory=dict
    )
    injected_once: set[int] = field(default_factory=set)

    @property
    def current(self) -> MockStep:
        return self.steps[min(self.step_idx, len(self.steps) - 1)]

    def advance(self) -> MockStep:
        if self.step_idx < len(self.steps) - 1:
            self.step_idx += 1
        return self.current


def create_mock_market_app(state: MockMarketState) -> FastAPI:
    app = FastAPI(title="Mock Instructor Market API")

    def _auth_check(authorization: str | None) -> JSONResponse | None:
        if authorization != f"Bearer {state.token}":
            return JSONResponse(
                status_code=401,
                content={"error_code": "UNAUTHORIZED", "message": "Invalid bearer token"},
            )
        return None

    @app.get("/v1/session")
    def get_session(authorization: str | None = Header(default=None)):
        err = _auth_check(authorization)
        if err:
            return err
        step = state.current
        now = datetime.now(timezone.utc)
        deadline_utc = (
            (now + timedelta(seconds=step.deadline_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if step.phase == "OPEN"
            else None
        )
        ev_deadline = (now + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "session_id": state.session_id,
            "symbol": "NVDA",
            "mode": "REPLAY",
            "phase": step.phase,
            "as_of": step.as_of,
            "next_session": step.next_session,
            "event_id": step.event_id,
            "deadline_utc": deadline_utc,
            "evidence_deadline_utc": ev_deadline,
            "poll_seconds": step.poll_seconds,
            "additive_server_note": "ignore-unknown-keys",
        }

    @app.get("/v1/bars")
    def get_bars(limit: int = 750, authorization: str | None = Header(default=None)):
        err = _auth_check(authorization)
        if err:
            return err
        step = state.current
        sliced = step.bars[-max(1, min(int(limit), 1500)) :]
        return {
            "session_id": state.session_id,
            "event_id": step.event_id,
            "as_of": step.as_of,
            "bars": sliced,
        }

    @app.post("/v1/predictions")
    async def post_predictions(
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        err = _auth_check(authorization)
        if err:
            return err
        payload = await request.json()
        if str(payload.get("roll_no")) != state.roll_no:
            return JSONResponse(
                status_code=403,
                content={"error_code": "FORBIDDEN", "message": "Roll number mismatch"},
            )
        if str(payload.get("session_id")) != state.session_id:
            return JSONResponse(
                status_code=409,
                content={"error_code": "SESSION_CONFLICT", "message": "Session mismatch"},
            )

        required = {
            "schema_version",
            "roll_no",
            "session_id",
            "event_id",
            "symbol",
            "as_of",
            "target_date",
            "status",
            "direction",
            "probability_up",
            "drift_detected",
            "reason_code",
        }
        if not required.issubset(payload.keys()):
            return JSONResponse(
                status_code=422,
                content={"error_code": "INVALID_PAYLOAD", "message": "Missing required keys"},
            )

        step = state.current
        # One-shot transient injection for testing retries
        if step.inject_post_error is not None and state.step_idx not in state.injected_once:
            state.injected_once.add(state.step_idx)
            code, retry_after = step.inject_post_error
            headers = {"Retry-After": str(retry_after)} if retry_after is not None else {}
            return JSONResponse(
                status_code=code,
                content={"error_code": f"INJECTED_{code}", "message": "Transient error"},
                headers=headers,
            )

        key = (str(payload["session_id"]), str(payload["roll_no"]), str(payload["event_id"]))
        if key in state.predictions:
            prev_payload, prev_receipt = state.predictions[key]
            if prev_payload == payload:
                return JSONResponse(status_code=200, content=prev_receipt)
            return JSONResponse(
                status_code=409,
                content={
                    "error_code": "CONFLICTING_DUPLICATE",
                    "message": "Different payload already accepted for event",
                },
            )

        if step.phase != "OPEN" or str(payload["event_id"]) != str(step.event_id):
            return JSONResponse(
                status_code=409,
                content={"error_code": "EVENT_CLOSED", "message": "Event not open"},
            )

        receipt = {
            "receipt_id": hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode("utf-8")
            ).hexdigest()[:32],
            "accepted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "ACCEPTED",
        }
        state.predictions[key] = (payload, receipt)
        return JSONResponse(status_code=201, content=receipt)

    @app.post("/v1/agent-events")
    async def post_agent_events(
        request: Request,
        authorization: str | None = Header(default=None),
    ):
        err = _auth_check(authorization)
        if err:
            return err
        raw = await request.body()
        if len(raw) > 65536:
            return JSONResponse(
                status_code=413,
                content={"error_code": "PAYLOAD_TOO_LARGE", "message": "Exceeds 64 KiB"},
            )
        payload = json.loads(raw.decode("utf-8"))
        if str(payload.get("roll_no")) != state.roll_no:
            return JSONResponse(
                status_code=403,
                content={"error_code": "FORBIDDEN", "message": "Roll number mismatch"},
            )
        ev_id = str(payload.get("evidence_id", ""))
        if not ev_id or len(ev_id) > 128:
            return JSONResponse(
                status_code=422,
                content={"error_code": "INVALID_EVIDENCE_ID", "message": "Invalid evidence_id"},
            )
        key = (str(payload["session_id"]), str(payload["roll_no"]), ev_id)
        if key in state.evidence:
            prev_payload, prev_receipt = state.evidence[key]
            if prev_payload == payload:
                return JSONResponse(status_code=200, content=prev_receipt)
            return JSONResponse(
                status_code=409,
                content={"error_code": "CONFLICTING_EVIDENCE", "message": "Evidence conflict"},
            )
        receipt = {
            "receipt_id": hashlib.sha256(raw).hexdigest()[:32],
            "accepted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "status": "ACCEPTED",
        }
        state.evidence[key] = (payload, receipt)
        return JSONResponse(status_code=201, content=receipt)

    @app.post("/mock/advance")
    def advance_phase() -> dict[str, Any]:
        step = state.advance()
        return {"step_idx": state.step_idx, "phase": step.phase, "event_id": step.event_id}

    return app
