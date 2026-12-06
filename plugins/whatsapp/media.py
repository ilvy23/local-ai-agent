"""Images of 1:1 chats: copy them from the bridge, then let a vision model look at them.

Opt-in (`whatsapp.download_images: true`): the bridge saves photos of 1:1 chats (never view-once images, stickers or
groups), `pull()` copies them into a private folder, `describe()` sends each one to a model that can see images and
stores what it saw. Only images with a vision row count as looked at; the analysis and the explorer use nothing else.
"""

from __future__ import annotations

import base64
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

VISION_PROMPT = (
    "Describe this image from a private chat for an analysis of the conversation, in the language of this "
    "instruction's last line. Plain facts only: what is shown, the setting, any readable text. People: how many and "
    "what they do, never who they are, never guesses about looks, health, religion or similar. Answer as JSON: "
    '{"description": "1-3 sentences", "kind": "photo|screenshot|meme|document|drawing|other", '
    '"text_in_image": "readable text or empty"}'
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def media_dir() -> Path:
    from agent.config import PROJECT_ROOT

    d = Path(PROJECT_ROOT) / "wa-media"
    d.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        d.chmod(0o700)
    return d


def enabled(config: dict) -> bool:
    return (config.get("whatsapp") or {}).get("download_images") is True


def pull(store, bridge, config: dict) -> int:
    """Copy new images from the bridge (paged by its rowid cursor). Returns how many were added."""
    if not enabled(config):
        return 0
    row = store.conn.execute("SELECT v FROM wa_sync_state WHERE k = 'media_cursor'").fetchone()
    cursor, added, d = int(row[0]) if row else 0, 0, None
    while True:
        page = bridge.media(since=cursor)
        items = page.get("media") or []
        for m in items:
            if store.conn.execute("SELECT 1 FROM wa_media WHERE msg_id = ?", (m["msg_id"],)).fetchone():
                continue
            d = d or media_dir()
            stem = m["msg_id"].encode().hex()[:40]
            paths = {}
            for kind in ("full", "thumb"):
                p = d / f"{stem}{'.thumb' if kind == 'thumb' else ''}.jpg"
                p.write_bytes(bridge.media_file(m["msg_id"], kind))
                if os.name != "nt":
                    p.chmod(0o600)
                paths[kind] = str(p)
            store.conn.execute(
                "INSERT OR IGNORE INTO wa_media (msg_id, chat_jid, path, thumb_path, mime, bytes, saved_at) VALUES (?,?,?,?,?,?,?)",
                (m["msg_id"], m["chat_jid"], paths["full"], paths["thumb"], m.get("mime"), m.get("bytes"), _now()))
            added += 1
        nxt = page.get("next_cursor", cursor)
        store.conn.execute("INSERT INTO wa_sync_state (k, v) VALUES ('media_cursor', ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                           (str(nxt),))
        store.conn.commit()
        if not items or nxt == cursor:
            return added
        cursor = nxt


def can_see(model: str) -> bool:
    """Does Ollama report the `vision` capability for this model? False when unsure."""
    import httpx
    from agent.llm import current_base_url, vulkan_base_url, wants_vulkan

    base = vulkan_base_url() if wants_vulkan(model) else current_base_url()
    try:
        caps = httpx.post(base + "/api/show", json={"model": model}, timeout=10).json().get("capabilities") or []
    except (httpx.HTTPError, ValueError):
        return False
    return "vision" in caps


def vision_model(config: dict) -> str:
    wa, models = config.get("whatsapp") or {}, config.get("models") or {}
    return wa.get("vision_model") or models.get("vision") or models.get("chat") or ""


def _parse(text: str) -> dict[str, str]:
    from agent.jsonx import extract_json_value

    v = extract_json_value(text, "{", "}")   # None when the model ignored the format: its plain text is still a description
    if not isinstance(v, dict):
        return {"description": text.strip()[:600], "kind": "other", "text_in_image": ""}
    return {"description": str(v.get("description") or "").strip()[:600], "kind": str(v.get("kind") or "other")[:20],
            "text_in_image": str(v.get("text_in_image") or "").strip()[:400]}


def describe(store, llm, config: dict, *, chat_jid: str | None = None, limit: int = 50, model: str | None = None,
             language: str = "German", log=lambda _m: None) -> dict[str, Any]:
    """Let the vision model look at images it has not seen yet. Refuses a model that cannot see images."""
    model = model or vision_model(config)
    if not model or not can_see(model):
        return {"error": f"{model or 'no model'} cannot look at images (Ollama does not report 'vision'); "
                         "set whatsapp.vision_model to one that can, e.g. qwen3.5:9b", "described": 0}
    q = ("SELECT m.msg_id, m.path FROM wa_media m LEFT JOIN wa_media_vision v ON v.msg_id = m.msg_id "
         "WHERE v.msg_id IS NULL" + (" AND m.chat_jid = ?" if chat_jid else "") + " ORDER BY m.saved_at LIMIT ?")
    rows = store.conn.execute(q, ((chat_jid, limit) if chat_jid else (limit,))).fetchall()
    done = failed = 0
    for msg_id, path in rows:
        try:
            image = base64.b64encode(Path(path).read_bytes()).decode()
            out = "".join(llm.chat(
                messages=[{"role": "user", "content": f"{VISION_PROMPT}\nLanguage: {language}", "images": [image]}],
                model=model, stream=False, json_mode=True, background=True, extra_options={"num_predict": 400, "temperature": 0.1}))
            from agent.llm import strip_thinking

            seen = _parse(strip_thinking(out))
            if not seen["description"]:
                raise ValueError("empty description")
        except Exception as exc:  # noqa: BLE001 - one unreadable image must not stop the rest
            failed += 1
            log(f"image {msg_id[:8]}: not described ({type(exc).__name__}: {exc})")
            continue
        store.conn.execute(
            "INSERT OR REPLACE INTO wa_media_vision (msg_id, model, description, kind, text_in_image, viewed_at) VALUES (?,?,?,?,?,?)",
            (msg_id, model, seen["description"], seen["kind"], seen["text_in_image"], _now()))
        store.conn.commit()
        done += 1
        log(f"image {msg_id[:8]}: {seen['description'][:70]}")
    return {"described": done, "failed": failed, "model": model, "remaining": max(0, len(rows) - done - failed)}


def seen_images(conn, chat_jid: str) -> dict[str, dict[str, Any]]:
    """msg_id -> {description, kind, text, model, viewed_at, thumb_path} for the images of a chat a model has looked at."""
    rows = conn.execute(
        "SELECT v.msg_id, v.description, v.kind, v.text_in_image, v.model, v.viewed_at, m.thumb_path FROM wa_media_vision v "
        "JOIN wa_media m ON m.msg_id = v.msg_id WHERE m.chat_jid = ?", (chat_jid,)).fetchall()
    return {r[0]: {"description": r[1], "kind": r[2], "text": r[3] or "", "model": r[4], "viewed_at": r[5], "thumb_path": r[6]}
            for r in rows}


def thumb_data_url(path: str) -> str | None:
    try:
        return "data:image/jpeg;base64," + base64.b64encode(Path(path).read_bytes()).decode()
    except OSError:
        return None

