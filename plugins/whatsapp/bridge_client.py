"""Thin HTTP client for the Node WhatsApp bridge (wa-bridge/).

The bridge is a separate always-local Node process guarding the actual
WhatsApp connection; this client only talks to its HTTP API on
127.0.0.1. All endpoints except /health require an `X-Bridge-Token`
header whose value lives in a token file written by the bridge on first
run (`wa-bridge/bridge-token.txt` by default). The token is re-read from
disk on every call (not cached) so a bridge started after `companion` is
already running still works without a restart.
"""

from __future__ import annotations

import os

from pathlib import Path
from typing import Any

import httpx

from agent import brand

_HELP = f"is the bridge running? run: {brand.CMD} wa bridge"


class BridgeError(Exception):
    """Raised for any bridge-reachability or auth problem, with a friendly hint."""


class BridgeClient:
    """Talks to the local WhatsApp bridge over HTTP."""

    def __init__(
        self,
        base_url: str,
        token_file: Path,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._token_file = Path(token_file)
        self._client = httpx.Client(base_url=base_url, transport=transport, timeout=timeout)

    def _read_token(self) -> str:
        try:
            token = self._token_file.read_text().strip()
        except OSError as exc:
            raise BridgeError(
                f"Can't read the bridge token file ({self._token_file}) — {_HELP}"
            ) from exc
        if not token:
            raise BridgeError(f"Bridge token file ({self._token_file}) is empty — {_HELP}")
        return token

    def _request(
        self,
        method: str,
        path: str,
        *,
        auth: bool = True,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        headers = {}
        if auth:
            headers["X-Bridge-Token"] = self._read_token()
        try:
            response = self._client.request(
                method, path, params=params, json=json_body, headers=headers
            )
        except httpx.HTTPError as exc:
            raise BridgeError(f"Can't reach the WhatsApp bridge — {_HELP}") from exc
        if response.status_code == 401:
            raise BridgeError(f"Bridge rejected our token (401) — {_HELP}")
        response.raise_for_status()
        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", auth=False)

    def status(self) -> dict[str, Any]:
        return self._request("GET", "/status")

    def messages(self, since: int = 0, limit: int = 500) -> dict[str, Any]:
        return self._request("GET", "/messages", params={"since": since, "limit": limit})

    def contacts(self) -> dict[str, Any]:
        return self._request("GET", "/contacts")

    def chats(self) -> dict[str, Any]:
        return self._request("GET", "/chats")

    def media(self, since: int = 0) -> dict[str, Any]:
        """Images the bridge saved (metadata only), paged by rowid like /messages."""
        return self._request("GET", "/media", params={"since": since})

    def media_file(self, msg_id: str, kind: str = "full") -> bytes:
        """One saved image ("full" as sent, or "thumb") as bytes."""
        try:
            response = self._client.get("/media/file", params={"id": msg_id, "kind": kind},
                                        headers={"X-Bridge-Token": self._read_token()})
        except httpx.HTTPError as exc:
            raise BridgeError(f"Can't reach the WhatsApp bridge — {_HELP}") from exc
        response.raise_for_status()
        return response.content

    def lid_map(self) -> dict[str, Any]:
        """@lid -> phone-JID pairs the bridge observed on live message keys."""
        return self._request("GET", "/lid-map")

    def send(self, jid: str, text: str) -> dict[str, Any]:
        """Send a text (bridge enforces its own recipient allowlist). Returns the
        bridge's {ok, error?} body — a blocked/failed send is {ok: False}, not a
        raised error, so callers can handle it without treating it as sent.

        This installation NEVER sends: unless AGENT_WA_ALLOW_SEND=1 is set in the environment the call
        is refused here, before anything reaches the bridge (the bridge refuses too)."""
        if os.environ.get("AGENT_WA_ALLOW_SEND") != "1":
            return {"ok": False, "error": "sending is disabled"}
        try:
            return self._request("POST", "/send", json_body={"jid": jid, "text": text})
        except httpx.HTTPStatusError as exc:
            try:
                return exc.response.json()
            except ValueError:
                return {"ok": False, "error": f"http {exc.response.status_code}"}

    def backfill(self, days: int) -> dict[str, Any]:
        return self._request("POST", "/backfill", json_body={"days": days})
