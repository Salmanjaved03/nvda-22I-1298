"""Student-hosted REST API (port 8000): health, readiness, latest prediction, metrics, agent status."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from src.agent.listener import ServiceRuntime
from src.agent.metrics import render_metrics_bytes
from src.client.market_api import MarketAPIClient
from src.config import Settings


def create_app(
    settings: Settings | None = None,
    *,
    client: MarketAPIClient | None = None,
    start_listener: bool = True,
    bootstrap_if_missing: bool = True,
) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg = settings or Settings.from_env()
    runtime = ServiceRuntime(
        cfg, client=client, bootstrap_if_missing=bootstrap_if_missing
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = runtime
        if start_listener:
            runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(
        title="NVDA Market Intelligence API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "roll_no": cfg.roll_no}

    @app.get("/ready")
    def ready() -> JSONResponse:
        active = runtime.registry.load_active()
        is_ready = active is not None and runtime.store.db_path.exists()
        body = {
            "ready": is_ready,
            "model_version": active.model_version if active is not None else None,
        }
        return JSONResponse(status_code=200 if is_ready else 503, content=body)

    @app.get("/prediction/latest")
    def prediction_latest() -> dict[str, Any]:
        latest = runtime.store.get_latest_prediction_payload()
        if latest is None:
            raise HTTPException(status_code=404, detail="No prediction attempted yet.")
        return latest

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(content=render_metrics_bytes(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/agent/status")
    def agent_status() -> dict[str, Any]:
        status = runtime.store.get_agent_status()
        active = runtime.registry.load_active()
        if active is not None and status.get("model_version") is None:
            status["model_version"] = active.model_version
        return status

    return app


def get_app() -> FastAPI:
    return create_app()
