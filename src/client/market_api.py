"""Authenticated HTTP client for Instructor Market API (v1 + v2 evidence)."""

from __future__ import annotations

from typing import Any, Mapping

import httpx


class MarketAPIError(RuntimeError):
    """Non-retryable central API configuration or contract error."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        super().__init__(f"HTTP {status_code} ({error_code}): {message}")
        self.status_code = status_code
        self.error_code = error_code
        self.message = message


class TransientMarketAPIError(RuntimeError):
    """Retryable central API error (network, 503, or 429 rate-limit)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        val = float(header_value.strip())
        return val if val >= 0 else None
    except ValueError:
        return None


def _extract_error(response: httpx.Response) -> tuple[str, str]:
    try:
        body = response.json()
        if isinstance(body, dict):
            return (
                str(body.get("error_code", f"HTTP_{response.status_code}")),
                str(body.get("message", response.text[:200])),
            )
    except Exception:
        pass
    return f"HTTP_{response.status_code}", response.text[:200]


class MarketAPIClient:
    """HTTP client enforcing bearer auth, Retry-After, and secret-free error reporting."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Accept": "application/json",
            },
        )

    def close(self) -> None:
        self._client.close()

    def _get(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        try:
            resp = self._client.get(path, params=params)
        except httpx.HTTPError as exc:
            raise TransientMarketAPIError(f"GET {path} transport error: {exc}") from exc

        if resp.status_code == 200:
            return dict(resp.json())

        err_code, msg = _extract_error(resp)
        if resp.status_code in (429, 503):
            raise TransientMarketAPIError(
                f"GET {path} transient {resp.status_code}: {msg}",
                status_code=resp.status_code,
                retry_after=_parse_retry_after(resp.headers.get("Retry-After")),
            )
        raise MarketAPIError(resp.status_code, err_code, msg)

    def get_session(self) -> dict[str, Any]:
        return self._get("/v1/session")

    def get_bars(self, limit: int = 750) -> dict[str, Any]:
        return self._get("/v1/bars", params={"limit": int(limit)})

    def _post(
        self, path: str, payload: Mapping[str, Any]
    ) -> tuple[int | None, dict[str, Any] | None, str | None]:
        try:
            resp = self._client.post(
                path,
                json=dict(payload),
                headers={"Content-Type": "application/json"},
            )
        except httpx.HTTPError as exc:
            return None, None, f"transport_error: {exc}"

        if resp.status_code in (200, 201):
            return resp.status_code, dict(resp.json()), None

        err_code, msg = _extract_error(resp)
        retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
        suffix = f" retry_after={retry_after}" if retry_after is not None else ""
        return resp.status_code, None, f"{err_code}: {msg}{suffix}"

    def post_prediction(
        self, payload: Mapping[str, Any]
    ) -> tuple[int | None, dict[str, Any] | None, str | None]:
        return self._post("/v1/predictions", payload)

    def post_agent_event(
        self, payload: Mapping[str, Any]
    ) -> tuple[int | None, dict[str, Any] | None, str | None]:
        return self._post("/v1/agent-events", payload)
