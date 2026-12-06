"""Respectful per-contact personality profiles from WhatsApp history.

This is a supportive "get to know your friends" feature: the profile
describes a contact's communication style, recurring topics, humour, and how
to connect with them well — it is deliberately kind and constructive, never
clinical or manipulative. Profiles run on the background model over the most
recent messages (capped) so the work stays bounded.
"""

from __future__ import annotations

from whatsapp import llm_util as _U

import logging
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You help someone understand and stay close to a friend by describing that "
    "friend from their WhatsApp conversation. Write a warm, respectful, "
    "constructive profile of the FRIEND (not the user). Cover: their "
    "communication style, recurring topics and interests, sense of humour and "
    "tone, how they seem to feel about the user, and any notable relationship "
    "facts. The goal is genuine understanding and good, caring communication — "
    "so include a short note on how to talk with them warmly. Be kind and fair, "
    "never judgemental or clinical, and never use this to take advantage of them. "
    "If the messages are thin, say "
    "so rather than inventing details. "
    "Output ONLY the profile and its sections. Do NOT add closing remarks, "
    "questions, apologies, uncertainty hedges, or offers to translate or help."
)

# Appended when a deep profile is requested (depth at/above the structured
# threshold): ask for a richer, example-backed profile rather than a broad one.
_DETAIL_SUFFIX = (
    " Be thorough and specific: organise the profile under clear headings and "
    "cite concrete examples or short quotes from their messages."
)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _contact_message_count(store, contact_jid: str) -> int:
    """Count the CONTACT's own messages (from_me = 0), which is what the
    profile is actually built from."""
    row = store.conn.execute(
        "SELECT COUNT(*) AS n FROM wa_messages WHERE chat_jid = ? AND from_me = 0",
        (contact_jid,),
    ).fetchone()
    return row["n"]


def _format(row) -> str:
    # from_me is authoritative: 1 = the user, 0 = the contact.
    who = "me" if row["from_me"] else "them"
    text = row["text"] or f"[{row['type']}]"
    return f"{who}: {text}"


# The user's own messages are included only for context, never as more than
# this fraction of the profile's message budget, so the contact's own words
# clearly dominate the transcript.
_USER_CONTEXT_FRACTION = 0.25


def build_profile(
    store, llm: Any, config: dict[str, Any], contact_jid: str, depth: int | None = None
) -> str | None:
    """Build and store a personality profile for one contact.

    Returns the profile text, or None when the contact has fewer than
    `whatsapp.min_messages` messages of their own. The profile is built
    PRIMARILY from the contact's own messages (up to `depth` — or
    `whatsapp.profile_max_messages` — of the most recent ones, capped at
    MAX_DEPTH), plus a smaller, bounded slice of the user's messages
    interleaved chronologically for context. At or above STRUCTURED_THRESHOLD
    messages the profile is asked to be more detailed and example-backed.
    """
    from whatsapp.summarize import MAX_DEPTH, STRUCTURED_THRESHOLD, SUMMARIZE_NUM_CTX

    # Groups are a collective, not a person — no personality profile. (Callers
    # should catch this earlier for a nicer message; this is the safety net.)
    if contact_jid.endswith("@g.us"):
        return None

    wa = config["whatsapp"]
    min_messages = wa.get("min_messages", 5)
    cap = min(depth or wa.get("profile_max_messages", 1500), MAX_DEPTH, 2500)
    model = config["models"]["background"]
    system_prompt = _SYSTEM_PROMPT + (_DETAIL_SUFFIX if cap >= STRUCTURED_THRESHOLD else "")

    total = _contact_message_count(store, contact_jid)
    if total < min_messages:
        return None

    their_rows = store.conn.execute(
        "SELECT from_me, text, type, timestamp FROM wa_messages "
        "WHERE chat_jid = ? AND from_me = 0 ORDER BY timestamp DESC LIMIT ?",
        (contact_jid, cap),
    ).fetchall()

    user_cap = max(0, int(len(their_rows) * _USER_CONTEXT_FRACTION))
    my_rows = (
        store.conn.execute(
            "SELECT from_me, text, type, timestamp FROM wa_messages "
            "WHERE chat_jid = ? AND from_me = 1 ORDER BY timestamp DESC LIMIT ?",
            (contact_jid, user_cap),
        ).fetchall()
        if user_cap
        else []
    )

    rows = sorted(list(their_rows) + list(my_rows), key=lambda r: r["timestamp"])

    transcript = "\n".join(_format(r) for r in rows)
    profile = "".join(
        llm.chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation:\n{transcript}"},
            ],
            model=model,
            stream=False,
            num_ctx=_U.num_ctx(config, model), background=True,
        )
    ).strip()

    store.conn.execute(
        "INSERT INTO wa_profiles (contact_jid, profile, based_on_count, updated_at) "
        "VALUES (?, ?, ?, ?) "
        "ON CONFLICT(contact_jid) DO UPDATE SET "
        "profile = excluded.profile, based_on_count = excluded.based_on_count, "
        "updated_at = excluded.updated_at",
        (contact_jid, profile, total, _utcnow()),
    )
    store.conn.commit()
    return profile


def build_all_profiles(
    store, llm: Any, config: dict[str, Any], limit: int | None = None
) -> dict[str, int]:
    """Build profiles for every non-group contact with enough messages.

    Incremental: a contact whose stored profile was built from the current
    message count is skipped. Returns {"profiled": n, "skipped": m}.
    """
    min_messages = config["whatsapp"].get("min_messages", 5)
    # n counts only the contact's own messages (from_me = 0), consistent with
    # _contact_message_count and what the profile is actually based on.
    rows = store.conn.execute(
        """
        SELECT c.jid AS jid, COUNT(m.id) AS n
        FROM wa_chats c
        JOIN wa_messages m ON m.chat_jid = c.jid AND m.from_me = 0
        WHERE COALESCE(c.is_group, 0) = 0
        GROUP BY c.jid
        HAVING n >= ?
        ORDER BY n DESC
        """,
        (min_messages,),
    ).fetchall()

    from agent.governor import wait_until_clear

    profiled = 0
    skipped = 0
    for row in rows:
        wait_until_clear(config, on_wait=lambda r: logger.info("Background paused: %s", r))
        contact_jid = row["jid"]
        existing = store.conn.execute(
            "SELECT based_on_count FROM wa_profiles WHERE contact_jid = ?",
            (contact_jid,),
        ).fetchone()
        if existing is not None and existing["based_on_count"] == row["n"]:
            skipped += 1
            continue
        try:
            build_profile(store, llm, config, contact_jid)
            profiled += 1
        except Exception:  # noqa: BLE001 - one bad contact must not abort the batch
            logger.warning("Building profile for %s failed; continuing.", contact_jid)
            skipped += 1
        if limit is not None and profiled >= limit:
            break

    return {"profiled": profiled, "skipped": skipped}
