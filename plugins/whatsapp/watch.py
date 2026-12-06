"""Auto-watcher: keep summaries fresh from new WhatsApp messages, in the
background, without getting in the way.

Each pass: wait until the machine is clear (governor — paused while gaming or
GPU-busy), pull new messages from the bridge, then incrementally re-summarize
the chats that changed. Runs on the PC. It ONLY produces the safe reframed
outputs (summaries) — never the unrestricted deep profiles, which stay manual
and explicit.

`refresh_once` is schedulable (cron / systemd timer); `watch` loops.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from agent.config import PROJECT_ROOT
from agent.governor import wait_until_clear
from agent.llm import OllamaClient
from agent.memory.store import Store
from agent.memory.vectors import VectorIndex
from whatsapp.bridge_client import BridgeClient, BridgeError
from whatsapp.ingest import sync as wa_sync
from whatsapp.summarize import summarize_all


def _store(config: dict) -> Store:
    db = Path(config["data"]["db_path"])
    if not db.is_absolute():
        db = PROJECT_ROOT / db
    return Store(db)


def _bridge(config: dict) -> BridgeClient:
    tf = Path(config["whatsapp"]["token_file"])
    if not tf.is_absolute():
        tf = PROJECT_ROOT / tf
    return BridgeClient(base_url=config["whatsapp"]["bridge_url"], token_file=tf)


def _pick_ollama_host() -> str:
    """Choose the Ollama backend fresh each pass: the PC's GPU via the reverse
    tunnel (:11500) if reachable, else this machine's local Ollama (:11434).

    Constructing the client per pass (not once at startup) is what lets a
    long-running watcher follow the PC coming on/going off without a restart."""
    import httpx

    for url in ("http://localhost:11500", "http://localhost:11434"):
        try:
            httpx.get(f"{url}/api/version", timeout=2)
            return url
        except httpx.HTTPError:
            continue
    return "http://localhost:11434"


def refresh_once(config: dict[str, Any], log=lambda m: None) -> dict[str, int]:
    """One pass: governor-gated sync + incremental summaries. Never raises for a
    down bridge — it just summarizes whatever is already stored."""
    from agent.worker_status import set_activity

    wait_until_clear(config, on_wait=lambda r: (log(f"paused: {r}"), set_activity(config, f"paused: {r}")))
    new_messages = 0
    with _store(config) as store:
        vectors = VectorIndex(store)
        host = _pick_ollama_host()
        llm = OllamaClient(base_url=host)
        log(f"using Ollama at {host}")
        try:
            set_activity(config, "syncing new WhatsApp messages")
            result = wa_sync(store, vectors, llm, config, _bridge(config))
            new_messages = result["new_messages"]
            log(f"synced {new_messages} new message(s)")
        except BridgeError as exc:
            log(f"bridge unavailable ({exc}); summarizing what's stored")
        # Pick up today's self-chat brief (if you've texted yourself one), before
        # auto-reply drafts anything that should respect it. No model call; cheap.
        try:
            from whatsapp.daily_note import ingest_from_self_chat

            note = ingest_from_self_chat(store, _bridge(config))
            if note:
                log("daily note updated from self-chat")
        except Exception:  # noqa: BLE001 - the self-chat note is a nice-to-have, never a pass-breaker
            pass
        # Append new incoming messages to the running day-log (cheap, no model).
        try:
            from whatsapp.day_log import append_new_events

            append_new_events(store, config, log=log)
        except Exception:  # noqa: BLE001 - day-log must never break a pass
            pass
        counts = summarize_all(
            store, llm, config,
            on_item=lambda name: set_activity(config, f"summarizing chat: {name}"),
        )
        log(f"summaries: {counts['summarized']} updated, {counts['skipped']} skipped")
        set_activity(config, "checking daily digest")
        _maybe_write_digest(store, llm, config, log)
        _refresh_speech_profiles(store, llm, config, log)
        # Autonomous auto-reply (allowlisted contacts only; draft/auto per config).
        try:
            from whatsapp import autoreply

            if autoreply._mode(config) != "off":
                set_activity(config, "auto-reply: drafting")
                autoreply.handle_inbound(store, llm, config, log=log)
                # Real sends need the switch in THIS process; without it every due row
                # would burn its retries on the client's refusal and end up 'failed'.
                if autoreply._mode(config) == "shadow" or os.environ.get("AGENT_WA_ALLOW_SEND") == "1":
                    autoreply.flush_due(store, config, _bridge(config), log=log)
        except Exception:  # noqa: BLE001 - auto-reply must never break a pass
            log("auto-reply step skipped")
        set_activity(config, "idle")
    result = {"new_messages": new_messages, **counts}
    _write_heartbeat(config, result)
    return result


def _refresh_speech_profiles(store, llm, config: dict, log) -> None:
    """Keep a speech profile fresh for each auto-reply allowlist contact (rebuild
    if older than a day). Best-effort — never breaks a pass."""
    contacts = config["whatsapp"].get("auto_reply_contacts") or []
    if not contacts:
        return
    from datetime import UTC, datetime, timedelta

    from agent.worker_status import set_activity
    from whatsapp.speech import build_speech_profile
    from whatsapp.tools import resolve_contact

    for name in contacts:
        try:
            res = resolve_contact(store, name)
            if not res.jid:
                continue
            row = store.conn.execute(
                "SELECT updated_at FROM wa_speech_profiles WHERE contact_jid = ?", (res.jid,)
            ).fetchone()
            fresh = False
            if row and row["updated_at"]:
                try:
                    fresh = datetime.fromisoformat(row["updated_at"]) > datetime.now(UTC) - timedelta(days=1)
                except ValueError:
                    fresh = False
            if not fresh:
                set_activity(config, f"speech profile: {name}")
                build_speech_profile(store, llm, config, res.jid)
                log(f"speech profile refreshed: {name}")
        except Exception:  # noqa: BLE001 - one contact must not break the pass
            log(f"speech profile for {name} failed")


def _maybe_write_digest(store, llm, config: dict, log) -> None:
    """Once a day, drop a dated digest file so a morning digest is already
    waiting. Only when the machine is clear (governor) and the last digest is
    over a day old. Best-effort — never breaks a pass."""
    from agent.governor import pause_reason
    from whatsapp.digest import _get_cursor, daily_digest
    from agent.worker_status import set_activity

    try:
        if pause_reason(config) is not None:
            return
        last = _get_cursor(store)
        if time.time() - last < 24 * 3600:
            return
        text = daily_digest(  # advances the cursor
            store, llm, config,
            on_item=lambda name: set_activity(config, f"digesting chat: {name}"),
        )
        if not text:
            return
        db = Path(config["data"]["db_path"])
        if not db.is_absolute():
            db = PROJECT_ROOT / db
        out = db.parent / "digests"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{time.strftime('%Y-%m-%d')}.md"
        path.write_text(text)
        log(f"digest written → {path}")
    except Exception as exc:  # noqa: BLE001 - a digest failure must not break the pass
        log(f"digest skipped: {exc}")


def _write_heartbeat(config: dict, result: dict) -> None:
    """Drop a one-line JSON of the last pass so `companion panel` can show what
    the watcher last did. Best-effort — a failed write never breaks a pass."""
    db = Path(config["data"]["db_path"])
    if not db.is_absolute():
        db = PROJECT_ROOT / db
    try:
        (db.parent / "last_refresh.json").write_text(
            json.dumps({"at": int(time.time()), **result})
        )
    except OSError:
        pass


def watch(config: dict[str, Any], interval_s: int, log=lambda m: None) -> None:
    """Loop refresh_once every interval_s until interrupted."""
    log(f"watcher started (every {interval_s // 60} min; Ctrl-C to stop)")
    while True:
        try:
            refresh_once(config, log=log)
        except KeyboardInterrupt:
            log("watcher stopped")
            return
        except Exception as exc:  # noqa: BLE001 - a bad pass must not kill the loop
            log(f"pass failed: {exc}")
        try:
            time.sleep(interval_s)
        except KeyboardInterrupt:
            log("watcher stopped")
            return
