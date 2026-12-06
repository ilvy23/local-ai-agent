"""wa_deep_cache access. Freshness: fresh | stale (only newer messages) | invalid (prompt/model/content changed)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime

from agent.wa_deep import PROMPT_VERSION
from agent.wa_deep.context import fp_hash


def params_hash(params: dict | None) -> str:
    return hashlib.sha256(json.dumps(params or {}, sort_keys=True, default=str).encode()).hexdigest()[:12]


def put(conn, ctx, kind: str, payload, *, params: dict | None = None, model: str = "", think: str = "",
        took_s: float = 0.0, tokens_in: int = 0, tokens_out: int = 0, prompt_version: int = PROMPT_VERSION) -> None:
    fp = ctx.fingerprint()
    conn.execute(
        "INSERT OR REPLACE INTO wa_deep_cache VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (ctx.chat_jid, kind, params_hash(params), fp[2], fp[1], fp[4], model, prompt_version, think,
         json.dumps(payload, ensure_ascii=False, default=str), datetime.now().isoformat(timespec="seconds"),
         took_s, tokens_in, tokens_out))
    conn.commit()


def get(conn, ctx, kind: str, *, params: dict | None = None, model: str = "",
        prompt_version: int = PROMPT_VERSION) -> tuple[str, object | None]:
    """-> (state, payload). state in fresh|stale|invalid|missing."""
    r = conn.execute("SELECT * FROM wa_deep_cache WHERE chat_jid=? AND kind=? AND params_hash=?",
                     (ctx.chat_jid, kind, params_hash(params))).fetchone()
    if r is None:
        return "missing", None
    payload = json.loads(r["payload"])
    if r["prompt_version"] != prompt_version or (model and r["model"] != model):
        return "invalid", payload
    fp = ctx.fingerprint()
    if r["content_hash"] == fp[4] and r["n_msgs"] == fp[1]:
        return "fresh", payload
    if r["n_msgs"] < fp[1] and fp_hash(ctx.msgs[:r["n_msgs"]]) == r["content_hash"]:
        return "stale", payload                 # the cached past is an unchanged prefix: only newer messages exist
    return "invalid", payload


def forget(conn, chat_jid: str, kinds: list[str] | None = None) -> int:
    if kinds:
        q = ",".join("?" * len(kinds))
        cur = conn.execute(f"DELETE FROM wa_deep_cache WHERE chat_jid=? AND kind IN ({q})", (chat_jid, *kinds))
    else:
        cur = conn.execute("DELETE FROM wa_deep_cache WHERE chat_jid=?", (chat_jid,))
    conn.commit()
    return cur.rowcount


def token_ratio(conn, model: str) -> float | None:
    r = conn.execute("SELECT v FROM wa_deep_meta WHERE k=?", (f"tok_ratio:{model}",)).fetchone()
    return float(r["v"]) if r else None


def save_token_ratio(conn, model: str, est_tokens: int, real_tokens: int) -> None:
    if est_tokens > 0 and real_tokens > 0:
        conn.execute("INSERT OR REPLACE INTO wa_deep_meta(k, v) VALUES(?,?)", (f"tok_ratio:{model}", str(real_tokens / est_tokens)))
        conn.commit()


# ---- per-slice entries (map stage): keyed by the slice content so an unchanged past slice is never recomputed
def slice_get(conn, chat_jid: str, kind: str, content_hash: str, model: str = "", prompt_version: int = PROMPT_VERSION):
    r = conn.execute("SELECT payload, content_hash, model, prompt_version FROM wa_deep_cache WHERE chat_jid=? AND kind=? AND params_hash=?",
                     (chat_jid, kind, "slice")).fetchone()
    if r and r["content_hash"] == content_hash and r["prompt_version"] == prompt_version and (not model or r["model"] == model):
        return json.loads(r["payload"])
    return None


def slice_put(conn, chat_jid: str, kind: str, content_hash: str, payload, model: str = "", n_msgs: int = 0) -> None:
    conn.execute("INSERT OR REPLACE INTO wa_deep_cache(chat_jid, kind, params_hash, last_msg_id, n_msgs, content_hash, model, prompt_version, payload, created_at)"
                 " VALUES(?,?,?,?,?,?,?,?,?,?)", (chat_jid, kind, "slice", "", n_msgs, content_hash, model, PROMPT_VERSION,
                                                  json.dumps(payload, ensure_ascii=False, default=str), datetime.now().isoformat(timespec="seconds")))
    conn.commit()
