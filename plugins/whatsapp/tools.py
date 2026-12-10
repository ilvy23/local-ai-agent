"""Agent tools over WhatsApp intelligence.

The agent can ask to summarize a chat, describe a contact's personality,
semantically search messages, pull recent raw messages, or (the one
side-effecting tool here) send a real message. The read-only tools are all
risk="safe" and never raise — they return friendly strings on any error so
the agent loop stays alive. Sending is risk="dangerous": the core chat loop
(agent/tui.py's _execute_tool/_approve) always shows the exact drafted
message and requires the user to type "yes" before anything actually goes
out - the model can draft freely, but never sends unattended. A shared fuzzy
name resolver maps a user-given name to a chat/contact jid, disambiguating
when several match.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent import brand
from agent.config import PROJECT_ROOT
from agent.tools.registry import Tool, ToolRegistry
from whatsapp.bridge_client import BridgeClient
from whatsapp.profile import build_profile
from whatsapp.summarize import summarize_chat

logger = logging.getLogger(__name__)

# Exact error string the bridge returns when a jid isn't on its own hard
# send allowlist (~/.config/agent/plugins/whatsapp/bridge/index.js's
# sendText - a defense-in-depth gate separate from the chat approval prompt).
_ALLOWLIST_ERROR = "recipient not allowed"


def _bridge_client(config: dict[str, Any]) -> BridgeClient:
    """Build a BridgeClient from `config["whatsapp"]`, which may not exist at
    all here: the interactive chat loop (agent/tui.py) loads config via the
    core agent.config.load_config(), not agent.wa.load_config()'s _ensure_wa()
    wrapper that normally injects these defaults for `agent wa ...` CLI
    commands - so a plugin tool running inside a chat session can't assume
    they're present. Falls back to the same defaults _ensure_wa() would set.
    """
    wa_config = config.get("whatsapp", {})
    plugin_dir = Path(__file__).resolve().parent
    default_token = plugin_dir / "bridge" / "bridge-token.txt"
    tf = Path(wa_config.get("token_file", default_token))
    if not tf.is_absolute():
        tf = PROJECT_ROOT / tf
    bridge_url = wa_config.get("bridge_url", "http://127.0.0.1:8765")
    return BridgeClient(base_url=bridge_url, token_file=tf)


@dataclass
class Resolution:
    """Outcome of resolving a user-given name to a chat/contact jid."""

    jid: str | None = None
    name: str | None = None
    ambiguous: bool = False
    matches: list[tuple[str, str]] = field(default_factory=list)  # (jid, name)


def resolve_contact(store, query: str) -> Resolution:
    """Map a name or jid to a chat/contact via case-insensitive substring match.

    A user-defined alias (see set_alias/wa_aliases) is checked FIRST and
    always wins outright if present - it exists specifically to cover
    contacts that never got a real name synced (most of them: naming only
    happens once the other person sends a message with a push-name
    attached), which no amount of fuzzy matching against wa_chats/
    wa_contacts could ever find. Otherwise: an exact jid or exact
    (case-insensitive) name wins outright; a single substring match
    resolves; several matches return ambiguous with the candidates; no
    match returns an empty resolution.
    """
    q = (query or "").strip()
    if not q:
        return Resolution()

    alias_row = store.conn.execute(
        "SELECT jid FROM wa_aliases WHERE alias = ?", (q.lower(),)
    ).fetchone()
    if alias_row:
        jid = alias_row["jid"]
        name_row = store.conn.execute(
            "SELECT name FROM wa_chats WHERE jid = ? AND name IS NOT NULL "
            "UNION SELECT name FROM wa_contacts WHERE jid = ? AND name IS NOT NULL",
            (jid, jid),
        ).fetchone()
        return Resolution(jid=jid, name=(name_row["name"] if name_row else q))

    rows = store.conn.execute(
        """
        SELECT jid, name FROM (
            SELECT jid, name FROM wa_chats
            UNION
            SELECT jid, name FROM wa_contacts
        )
        """
    ).fetchall()

    # Exact jid match.
    for r in rows:
        if r["jid"] == q:
            return Resolution(jid=r["jid"], name=r["name"])

    ql = q.lower()
    # All name matches (substring covers exact), deduped by jid.
    cand: dict[str, str] = {}
    for r in rows:
        name = r["name"] or ""
        if ql in name.lower():
            cand.setdefault(r["jid"], name)
    candidates = list(cand.items())
    if not candidates:
        return Resolution()

    # Drop thin @lid duplicates when a real chat with history matches too — this
    # collapses the "@lid vs phone" split onto the chat you actually talk in
    # (the @lid copy often carries the exact name but almost no messages).
    counts = {jid: _msg_count(store, jid) for jid, _ in candidates}
    if max(counts.values()) >= 5:
        kept = [(j, n) for j, n in candidates if not (j.endswith("@lid") and counts[j] < 5)]
        if kept:
            candidates = kept

    # Among survivors, an exact (case-insensitive) name match wins outright.
    exact = [(j, n) for j, n in candidates if n.lower() == ql]
    if exact:
        candidates = exact

    if len(candidates) == 1:
        return Resolution(jid=candidates[0][0], name=candidates[0][1])
    return Resolution(ambiguous=True, matches=candidates)


def _msg_count(store, jid: str) -> int:
    return store.conn.execute(
        "SELECT COUNT(*) FROM wa_messages WHERE chat_jid = ?", (jid,)
    ).fetchone()[0]


def _ambiguous_msg(query: str, matches: list[tuple[str, str]]) -> str:
    names = ", ".join(name or jid for jid, name in matches)
    return f"Several contacts or chats match '{query}': {names}. Which one did you mean?"


def _no_match_msg(query: str) -> str:
    return f"No chat or contact matching '{query}'."


def set_alias(store, alias: str, contact_or_jid: str) -> Resolution:
    """Resolve `contact_or_jid` via the normal resolve_contact() path (so the
    user can alias by phone number, jid, or an existing partial name), then
    remember `alias` for it going forward. Overwrites any existing mapping
    for that alias. Returns the Resolution so callers can report ambiguity
    or a no-match the same way every other tool here does.
    """
    res = resolve_contact(store, contact_or_jid)
    if res.jid is None or res.ambiguous:
        return res
    store.conn.execute(
        "INSERT INTO wa_aliases (alias, jid, created_at) VALUES (?, ?, ?) "
        "ON CONFLICT(alias) DO UPDATE SET jid = excluded.jid, created_at = excluded.created_at",
        (alias.strip().lower(), res.jid, datetime.now(UTC).isoformat()),
    )
    store.conn.commit()
    return res


def _fmt_ts(ts: int | None) -> str:
    if not ts:
        return "?"
    try:
        return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d %H:%M")
    except (OSError, ValueError, OverflowError):
        return str(ts)


def _make_summarize_tool(store, vectors, llm, config) -> Tool:
    def handler(contact_or_chat: str = "", **_kw: Any) -> str:
        try:
            res = resolve_contact(store, contact_or_chat)
            if res.ambiguous:
                return _ambiguous_msg(contact_or_chat, res.matches)
            if res.jid is None:
                return _no_match_msg(contact_or_chat)
            summary = summarize_chat(store, llm, config, res.jid)
            if not summary:
                return f"Not enough messages with {res.name or res.jid} to summarize yet."
            return f"Summary of your chat with {res.name or res.jid}:\n{summary}"
        except Exception as exc:  # noqa: BLE001 - tools never raise into the agent
            logger.warning("wa_summarize_chat failed: %s", exc)
            return "Sorry, I couldn't summarize that chat right now."

    return Tool(
        name="wa_summarize_chat",
        description=(
            "Summarize your WhatsApp conversation with a person or chat. Pass "
            "the contact's name (or chat name)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "contact_or_chat": {
                    "type": "string",
                    "description": "Name of the contact or chat to summarize.",
                }
            },
            "required": ["contact_or_chat"],
        },
        handler=handler,
        risk="safe",
    )


def _make_personality_tool(store, vectors, llm, config) -> Tool:
    def handler(contact: str = "", **_kw: Any) -> str:
        try:
            res = resolve_contact(store, contact)
            if res.ambiguous:
                return _ambiguous_msg(contact, res.matches)
            if res.jid is None:
                return _no_match_msg(contact)
            row = store.conn.execute(
                "SELECT profile FROM wa_profiles WHERE contact_jid = ?", (res.jid,)
            ).fetchone()
            profile = row["profile"] if row else None
            if not profile:
                profile = build_profile(store, llm, config, res.jid)
            if not profile:
                return f"Not enough messages with {res.name or res.jid} to build a profile yet."
            return f"About {res.name or res.jid}:\n{profile}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("wa_personality failed: %s", exc)
            return "Sorry, I couldn't build that profile right now."

    return Tool(
        name="wa_personality",
        description=(
            "Describe what a WhatsApp contact is like to talk to — their "
            "communication style, interests, humour, and how to connect with "
            "them. Pass the contact's name."
        ),
        parameters={
            "type": "object",
            "properties": {
                "contact": {"type": "string", "description": "Name of the contact."}
            },
            "required": ["contact"],
        },
        handler=handler,
        risk="safe",
    )


def _ref_in_chat(store, ref_id: int | None, chat_jid: str) -> bool:
    """True if the wa_message vector hit at `ref_id` (its wa_messages rowid)
    belongs to `chat_jid`. Used to scope semantic search results to one
    contact, since the vector index itself can't filter by chat_jid."""
    if ref_id is None:
        return False
    row = store.conn.execute(
        "SELECT 1 FROM wa_messages WHERE rowid = ? AND chat_jid = ?",
        (ref_id, chat_jid),
    ).fetchone()
    return row is not None


def _search_like(store, query: str, chat_jid: str | None, limit: int) -> list[tuple]:
    if chat_jid:
        rows = store.conn.execute(
            "SELECT chat_jid, sender_jid, from_me, timestamp, text FROM wa_messages "
            "WHERE chat_jid = ? AND text LIKE ? ORDER BY timestamp DESC LIMIT ?",
            (chat_jid, f"%{query}%", limit),
        ).fetchall()
    else:
        rows = store.conn.execute(
            "SELECT chat_jid, sender_jid, from_me, timestamp, text FROM wa_messages "
            "WHERE text LIKE ? ORDER BY timestamp DESC LIMIT ?",
            (f"%{query}%", limit),
        ).fetchall()
    return [(r["chat_jid"], "me" if r["from_me"] else "them", r["timestamp"], r["text"]) for r in rows]


def _make_search_tool(store, vectors, llm, config) -> Tool:
    k = config.get("memory", {}).get("recall_k", 6)

    def handler(query: str = "", contact: str | None = None, **_kw: Any) -> str:
        try:
            chat_jid = None
            if contact:
                res = resolve_contact(store, contact)
                if res.ambiguous:
                    return _ambiguous_msg(contact, res.matches)
                if res.jid is None:
                    return _no_match_msg(contact)
                chat_jid = res.jid

            hits: list[str] = []
            if getattr(vectors, "available", False):
                try:
                    embedding = llm.embed([query], model=config["models"]["embed"])[0]
                    # Over-fetch when scoping to a contact so the chat_jid
                    # post-filter can still return k results (the vector KNN
                    # search has no way to filter by chat_jid itself).
                    fetch_k = k * 4 if chat_jid else k
                    results = vectors.search(embedding, k=fetch_k, kinds=["wa_message"])
                    if chat_jid:
                        results = [r for r in results if _ref_in_chat(store, r[2], chat_jid)]
                    hits = [text for text, _kind, _ref, _dist in results[:k]]
                except Exception as exc:  # noqa: BLE001 - fall through to LIKE
                    logger.warning("Vector search failed, falling back to LIKE: %s", exc)
                    hits = []

            if hits:
                shown = [f"- {h}" for h in hits]
                return "Found:\n" + "\n".join(shown)

            like = _search_like(store, query, chat_jid, k)
            if not like:
                return f"No messages found matching '{query}'."
            shown = [
                f"- {sender} @ {_fmt_ts(ts)}: {text}" for _cj, sender, ts, text in like
            ]
            return "Found:\n" + "\n".join(shown)
        except Exception as exc:  # noqa: BLE001
            logger.warning("wa_search_messages failed: %s", exc)
            return "Sorry, I couldn't search your messages right now."

    return Tool(
        name="wa_search_messages",
        description=(
            "Search your WhatsApp messages for something (e.g. 'when did Sam "
            "mention the concert?'). Optionally limit to one contact."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to search for."},
                "contact": {
                    "type": "string",
                    "description": "Optional contact/chat name to limit the search.",
                },
            },
            "required": ["query"],
        },
        handler=handler,
        risk="safe",
    )


def _make_recent_tool(store, vectors, llm, config) -> Tool:
    def handler(contact: str = "", limit: int = 20, **_kw: Any) -> str:
        try:
            res = resolve_contact(store, contact)
            if res.ambiguous:
                return _ambiguous_msg(contact, res.matches)
            if res.jid is None:
                return _no_match_msg(contact)
            try:
                limit = max(1, min(int(limit), 100))
            except (TypeError, ValueError):
                limit = 20
            rows = store.conn.execute(
                "SELECT from_me, timestamp, text, type FROM wa_messages "
                "WHERE chat_jid = ? ORDER BY timestamp DESC LIMIT ?",
                (res.jid, limit),
            ).fetchall()
            if not rows:
                return f"No messages with {res.name or res.jid} yet."
            rows = list(reversed(rows))
            lines = []
            for r in rows:
                who = "me" if r["from_me"] else "them"
                text = r["text"] or f"[{r['type']}]"
                lines.append(f"{who} @ {_fmt_ts(r['timestamp'])}: {text}")
            return f"Recent messages with {res.name or res.jid}:\n" + "\n".join(lines)
        except Exception as exc:  # noqa: BLE001
            logger.warning("wa_recent failed: %s", exc)
            return "Sorry, I couldn't fetch those messages right now."

    return Tool(
        name="wa_recent",
        description="Show recent raw WhatsApp messages with a contact. Pass the contact's name.",
        parameters={
            "type": "object",
            "properties": {
                "contact": {"type": "string", "description": "Name of the contact."},
                "limit": {"type": "integer", "description": "How many recent messages (default 20)."},
            },
            "required": ["contact"],
        },
        handler=handler,
        risk="safe",
    )


def _make_send_tool(store, config: dict[str, Any]) -> Tool:
    def handler(contact: str, text: str, **_kw: Any) -> str:
        text = (text or "").strip()
        if not text:
            return "Nothing to send - text was empty."
        res = resolve_contact(store, contact)
        if res.ambiguous:
            return _ambiguous_msg(contact, res.matches)
        if res.jid is None:
            return _no_match_msg(contact)
        if res.jid.endswith(("@g.us", "@broadcast", "@newsletter")):
            return f"Not sent: {res.name or res.jid} is a group or broadcast, and this tool only sends to one person."
        try:
            bridge = _bridge_client(config)
            result = bridge.send(res.jid, text)
        except Exception as exc:  # noqa: BLE001 - report, don't crash the turn
            logger.warning("wa_send_message failed: %s", exc)
            return f"Failed to send: {exc}"
        if not result.get("ok"):
            err = result.get("error", "unknown error")
            if err == _ALLOWLIST_ERROR:
                # The chat approval prompt is a separate, additional gate on
                # top of this - the bridge's own hard allowlist still blocks
                # every send until the contact is explicitly added. Without
                # this, a "yes"-approved send just silently fails with an
                # unexplained "recipient not allowed", leaving no clue what
                # to actually do about it.
                return (
                    f"Send blocked: {res.name or res.jid} is not on the "
                    "WhatsApp bridge's own send allowlist yet - a separate, "
                    "stricter safety gate than the approval prompt you just "
                    f"answered. To allow it, run: {brand.CMD} wa auto allow add {contact!r}"
                )
            return f"Send failed: {err}"
        return f"Sent to {res.name or res.jid}: {text!r}"

    return Tool(
        name="wa_send_message",
        description=(
            "Send a real WhatsApp text message to a contact. This actually "
            "goes out to a real person - the user is always shown the exact "
            "text and contact and must explicitly approve before anything "
            "sends (handled automatically by the system, not by you). "
            "Draft the message yourself based on what the user asked for; "
            "never claim it was sent until this tool's result confirms it."
        ),
        parameters={
            "type": "object",
            "properties": {
                "contact": {
                    "type": "string",
                    "description": "Who to send it to (a contact or chat name).",
                },
                "text": {
                    "type": "string",
                    "description": "The exact message text to send.",
                },
            },
            "required": ["contact", "text"],
        },
        handler=handler,
        risk="dangerous",
    )


def _make_remember_contact_tool(store) -> Tool:
    def handler(alias: str = "", contact: str = "", **_kw: Any) -> str:
        alias = (alias or "").strip()
        contact = (contact or "").strip()
        if not alias or not contact:
            return "Need both a nickname and the phone number or existing contact to map it to."
        res = set_alias(store, alias, contact)
        if res.ambiguous:
            return _ambiguous_msg(contact, res.matches)
        if res.jid is None:
            return _no_match_msg(contact)
        return f"Got it - I'll remember '{alias}' means {res.name or res.jid} from now on."

    return Tool(
        name="wa_remember_contact",
        description=(
            "Remember a nickname for a WhatsApp contact that doesn't have a "
            "name synced yet (most contacts never do, unless they've "
            "messaged first - e.g. the user says 'this number is Alex' or "
            "'+491234... is my landlord'). Pass the nickname and the phone "
            "number or an existing partial name/contact to map it to."
        ),
        parameters={
            "type": "object",
            "properties": {
                "alias": {"type": "string", "description": "The nickname to remember, e.g. 'Alex'."},
                "contact": {
                    "type": "string",
                    "description": "Phone number, jid, or existing name to map it to.",
                },
            },
            "required": ["alias", "contact"],
        },
        handler=handler,
        risk="safe",
    )


def _make_vibe_tool(store, llm, config) -> Tool:
    def handler(contact: str = "", message: str = "", **_kw: Any) -> str:
        try:
            res = resolve_contact(store, contact)
            if res.ambiguous:
                return _ambiguous_msg(contact, res.matches)
            if res.jid is None:
                return _no_match_msg(contact)
            from whatsapp import vibe as V

            v = V.read_vibe(store, llm, config, res.jid, message or None)
            if not v:
                return f"Not enough history with {res.name or res.jid} to read the vibe."
            return f"Vibe check of the chat with {res.name or res.jid}:\n{V.format_vibe(v)}"
        except Exception as exc:  # noqa: BLE001
            logger.warning("wa_vibe failed: %s", exc)
            return "Sorry, I couldn't read the vibe right now."

    return Tool(
        name="wa_vibe",
        description=(
            "Read the vibe of a WhatsApp chat: what the other person's LAST message really means (irony and sarcasm "
            "included), the tone, and how the user usually answers. Use before drafting a reply. Takes up to a minute. "
            "Optionally pass `message` to read the vibe as if they had just sent exactly that."
        ),
        parameters={"type": "object", "properties": {
            "contact": {"type": "string", "description": "Name of the contact or chat."},
            "message": {"type": "string", "description": "Optional: a message to read as if it just arrived."}},
            "required": ["contact"]},
        handler=handler,
        risk="safe",
    )


def _make_persona_tool(store, llm, config) -> Tool:
    def handler(contact: str = "", message: str = "", **_kw: Any) -> str:
        try:
            res = resolve_contact(store, contact)
            if res.ambiguous:
                return _ambiguous_msg(contact, res.matches)
            if res.jid is None:
                return _no_match_msg(contact)
            from whatsapp import persona as PE

            card = PE.load_card(store, res.jid)
            if not card:
                return (f"There is no clone of {res.name or res.jid} yet. The user can build one with "
                        f"`nightage wa persona build {res.name or contact}`.")
            r = PE.reply_as(store, llm, config, res.jid, message, n=4)
            if not r["messages"]:
                return "The clone produced no usable reply; try again."
            return (f"SIMULATION - this is how {card['name']} would probably answer, written by a model. It is NOT "
                    f"their real message and nothing was sent:\n" + "\n".join(r["messages"]))
        except Exception as exc:  # noqa: BLE001
            logger.warning("wa_persona_reply failed: %s", exc)
            return "Sorry, the clone could not answer right now."

    return Tool(
        name="wa_persona_reply",
        description=(
            "Simulate how a contact would reply to a message, using their locally built persona clone (style fingerprint, "
            "verified persona card, real examples). For rehearsing a conversation or hearing their voice. It is a "
            "simulation: never present the result as their real words, and nothing is sent. Takes up to a minute."
        ),
        parameters={"type": "object", "properties": {
            "contact": {"type": "string", "description": "Name of the contact whose clone should answer."},
            "message": {"type": "string", "description": "What the user writes to them."}},
            "required": ["contact", "message"]},
        handler=handler,
        risk="safe",
    )


def register_wa_tools(
    registry: ToolRegistry, store, vectors, llm, config: dict[str, Any]
) -> None:
    """Register the WhatsApp query tools, plus the one side-effecting tool
    (wa_send_message - see its own docstring for the approval gate it relies
    on), onto `registry`."""
    registry.register(_make_summarize_tool(store, vectors, llm, config))
    registry.register(_make_personality_tool(store, vectors, llm, config))
    registry.register(_make_search_tool(store, vectors, llm, config))
    registry.register(_make_recent_tool(store, vectors, llm, config))
    registry.register(_make_vibe_tool(store, llm, config))
    registry.register(_make_persona_tool(store, llm, config))
    if os.environ.get("AGENT_WA_ALLOW_SEND") == "1":      # this installation never sends: the tool is not offered
        registry.register(_make_send_tool(store, config))
    registry.register(_make_remember_contact_tool(store))
