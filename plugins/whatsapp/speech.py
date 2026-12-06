"""Speech profile — how a contact talks and how the user replies to them.

Distinct from the personality profile (who they are): this captures the *voice*
and the *dynamic* — the contact's tone, slang, when they exaggerate vs are
serious, message length/rhythm, and crucially how the USER typically responds
(so the auto-responder can imitate the user precisely for this one person). Both
sides of the chat feed it. Stored in wa_speech_profiles.
"""

from __future__ import annotations

from whatsapp import llm_util as _U

from datetime import UTC, datetime
from typing import Any

_SYSTEM = (
    "You analyse a WhatsApp chat to build a SPEECH PROFILE that will let an AI "
    "reply AS THE USER to this one contact, sounding human and natural. Focus on "
    "voice and dynamics, not personality. Ground every point in the messages. "
    "Markdown sections:\n"
    "## The contact's voice\nTone, typical message length, slang/abbreviations "
    "they use, emoji habits, spelling quirks, language.\n"
    "## When they exaggerate vs are serious\nHow to tell the difference — what "
    "hype/overstatement looks like (e.g. words they stretch), and what a genuine "
    "or serious message looks like. Be concrete.\n"
    "## How the USER replies\nThe user's own style to THIS person: length, slang "
    "they use back (quote real examples), how they agree, joke, or decline plans "
    "(quote real decline phrasings verbatim), how warm/dry they are.\n"
    "## Do & don't\n2-3 rules for replying as the user here (e.g. 'lowercase, "
    "short', 'only hype when they're hyping', 'if it's serious, drop the slang').\n"
    "Output ONLY the profile."
)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _transcript(store, contact_jid: str, cap: int) -> tuple[str, int]:
    rows = store.conn.execute(
        "SELECT from_me, text, type, timestamp FROM wa_messages WHERE chat_jid = ? "
        "ORDER BY timestamp DESC, rowid DESC LIMIT ?",
        (contact_jid, cap),
    ).fetchall()
    lines = []
    for r in reversed(rows):
        who = "me" if r["from_me"] else "them"
        lines.append(f"{who}: {r['text'] or '[' + str(r['type']) + ']'}")
    return "\n".join(lines), len(rows)


def get_speech_profile(store, contact_jid: str) -> str | None:
    row = store.conn.execute(
        "SELECT profile FROM wa_speech_profiles WHERE contact_jid = ?", (contact_jid,)
    ).fetchone()
    return row["profile"] if row else None


def build_speech_profile(
    store, llm: Any, config: dict[str, Any], contact_jid: str, depth: int | None = None
) -> str | None:
    """Build and store a speech profile for one contact. None for a group or too
    few messages."""
    if contact_jid.endswith("@g.us"):
        return None
    min_messages = config["whatsapp"].get("min_messages", 5)
    cap = min(depth or 1500, 2500)
    transcript, count = _transcript(store, contact_jid, cap)
    if count < min_messages:
        return None

    profile = "".join(
        llm.chat(
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"Chat (both sides):\n{transcript}"},
            ],
            model=config["models"]["background"],
            stream=False,
            num_ctx=_U.num_ctx(config, config["models"]["background"]), background=True,
        )
    ).strip()

    store.conn.execute(
        "INSERT INTO wa_speech_profiles (contact_jid, profile, based_on_count, updated_at) "
        "VALUES (?, ?, ?, ?) ON CONFLICT(contact_jid) DO UPDATE SET "
        "profile = excluded.profile, based_on_count = excluded.based_on_count, "
        "updated_at = excluded.updated_at",
        (contact_jid, profile, count, _utcnow()),
    )
    store.conn.commit()
    return profile
