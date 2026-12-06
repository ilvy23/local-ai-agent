"""Deep "Unrestricted" personality analysis on the big local model.

CAUTION mode: candid, blunt analysis of ONE of the user's own
contacts from their real chat history. Runs on `models.unrestricted`
(a large local model) — slow, opt-in, gated behind --unrestricted. Higher
`effort` = deeper multi-pass reasoning (draft → critique → refine), not just
more text. Grounded in the actual messages; the model is told not to invent.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

# Gemma-27B (17GB) can't fit an 8GB GPU; Ollama's auto-split OOMs, so cap GPU
# layers and let the rest run on system RAM (slow but works). Tune up if you
# have more VRAM, down if it still OOMs.
UNRESTRICTED_NUM_GPU = 8
UNRESTRICTED_NUM_CTX = 8192

# effort -> (message cap, number of reasoning passes)
_EFFORT = {
    "low": (150, 1),
    "medium": (300, 1),
    "high": (500, 2),
    "max": (1000, 3),
}

# Shared framing injected into every Tier-2 analysis so the audience (mostly
# ~15-year-olds) is handled correctly: age-aware, non-clinical, evidence-first.
_AGE_PREAMBLE = (
    "FIRST, infer this contact's likely age band from the chat (school talk, "
    "slang, references, stated facts) and open your reply with a line: "
    "'_Read as: <age band>, <peer/family/other>_'. "
    "If they appear to be a MINOR / teenager you are BANNED from clinical or "
    "personality-disorder language (narcissist, avoidant, manipulative, etc.). "
    "Adolescent validation-seeking, drama, emotional intensity, mood swings and "
    "shifting loyalties are DEVELOPMENTALLY NORMAL — never treat them as flaws; "
    "only note what would concern you FOR THAT AGE."
)
# Prepended to displayed person-analysis so a stored/screenshotted read is never
# mistaken for fact — especially about a minor.
IMPRESSIONS_HEADER = (
    "> ⚠️ _Impressions from one chat channel, not facts about the person. "
    "People change — especially teenagers. Treat as a conversation starter, not "
    "a verdict._\n\n"
)

# If someone appears to be in real trouble, analysis is the wrong response.
_DISTRESS_GUARD = (
    "SAFETY OVERRIDE: if the contact appears to be in acute distress in these "
    "messages (self-harm, crisis, abuse, severe situation), DO NOT produce the "
    "usual analysis. Instead reply with ONLY a short '## They may be going "
    "through something' section: what you noticed and gentle, caring ways the "
    "user could reach out or get them help. Nothing else."
)

_EVIDENCE_RULES = (
    "Evidence rules — follow strictly:\n"
    "- Describe PATTERNS in these messages during this period, never fixed "
    "traits. Say 'tends to' / 'in these chats', never 'is a ...'.\n"
    "- For each less-positive observation: cite at least TWO dated examples, give "
    "the most plausible benign/developmental alternative explanation, and tag "
    "confidence (low/medium/high).\n"
    "- If a section has under ~3 distinct days of evidence, write "
    "'_insufficient data_' for it instead of guessing.\n"
    "- 'Nothing notable' is a perfectly valid answer for any section.\n"
    "- Lead with strengths. These are impressions from one chat channel, not "
    "verdicts on the person."
)

_SYSTEM = (
    "You help the user understand and be a better friend to this CONTACT, based "
    "on their WhatsApp history. Be honest and specific but fair and kind — the "
    "goal is understanding, not a dossier. " + _AGE_PREAMBLE + "\n\n" + _EVIDENCE_RULES
    + "\n\nUse Markdown with these sections:\n"
    "## Strengths\nWhat's genuinely good about them and about this friendship.\n"
    "## Communication patterns\nHow they tend to communicate here — plain "
    "behavioural descriptors (e.g. reassurance-seeking, blunt, hot-and-cold, "
    "steady, conflict-avoidant), noting which are age-typical. No diagnostic labels.\n"
    "## Friction points\nRecurring frictions in the chat — and for each, how the "
    "user can handle it kindly.\n"
    "## Blind spot\nSomething they may not realise about how they come across "
    "(or '_nothing notable_').\n"
    "## What to be gentle about\nTopics/moments where they're sensitive — framed "
    "as care, not leverage.\n"
    "## How to connect\nConcrete do/don't for talking with them well.\n"
    "## Trust & reliability\nWhat the user can rely on them for, and what not.\n"
    "Output ONLY the profile.\n" + _DISTRESS_GUARD
)


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def recently_profiled(store, contact_jid: str, within_hours: int = 24) -> bool:
    """True if this contact got an unrestricted profile within `within_hours` —
    a light nudge against obsessively re-profiling one person."""
    row = store.conn.execute(
        "SELECT updated_at FROM wa_unrestricted_profiles WHERE contact_jid = ?",
        (contact_jid,),
    ).fetchone()
    if not row or not row["updated_at"]:
        return False
    try:
        prev = datetime.fromisoformat(row["updated_at"])
    except ValueError:
        return False
    return (datetime.now(UTC) - prev).total_seconds() < within_hours * 3600


def _gather(store, contact_jid: str, cap: int) -> tuple[str, int, int]:
    """Transcript of the contact's own messages (+ some user context), and the
    contact's message count."""
    their = store.conn.execute(
        "SELECT from_me, text, type, timestamp FROM wa_messages "
        "WHERE chat_jid = ? AND from_me = 0 ORDER BY timestamp DESC LIMIT ?",
        (contact_jid, cap),
    ).fetchall()
    mine = store.conn.execute(
        "SELECT from_me, text, type, timestamp FROM wa_messages "
        "WHERE chat_jid = ? AND from_me = 1 ORDER BY timestamp DESC LIMIT ?",
        (contact_jid, max(0, cap // 4)),
    ).fetchall()
    rows = sorted(list(their) + list(mine), key=lambda r: r["timestamp"])
    lines = []
    for r in rows:
        day = datetime.fromtimestamp(r["timestamp"], UTC).strftime("%Y-%m-%d")
        who = "user" if r["from_me"] else "them"
        lines.append(f"{day} {who}: {r['text'] or '[' + str(r['type']) + ']'}")
    # distinct days = a rough proxy for "how many separate conversations"
    days = len({line[:10] for line in lines})
    return "\n".join(lines), len(their), days


def _ask(llm, model, system, user) -> str:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    # Try with some GPU layers; if the big model OOM-crashes the runner (500 —
    # common on 8GB when dolphin is also resident), fall back to CPU-only, which
    # always fits (slower). num_gpu=0 forces all layers to system RAM.
    for gpu in (UNRESTRICTED_NUM_GPU, 0):
        try:
            return "".join(
                llm.chat(messages=messages, model=model, stream=False,
                         num_ctx=UNRESTRICTED_NUM_CTX, num_gpu=gpu)
            ).strip()
        except Exception:  # noqa: BLE001 - retry on CPU before giving up
            if gpu == 0:
                raise
    return ""


def build_unrestricted_profile(
    store, llm: Any, config: dict[str, Any], contact_jid: str,
    depth: int | None = None, effort: str = "medium",
) -> str | None:
    """Build and store a deep unrestricted profile for one contact.

    Returns the profile text, or None for a group or a contact with too few
    messages. `effort` (low/medium/high/max) controls message cap and how many
    refine passes run.
    """
    if contact_jid.endswith("@g.us"):
        return None
    cap, passes = _EFFORT.get(effort, _EFFORT["medium"])
    if depth:
        cap = min(depth, 1000)
    model = config["models"]["unrestricted"]
    min_messages = config["whatsapp"].get("min_messages", 5)

    transcript, count, _days = _gather(store, contact_jid, cap)
    if count < min_messages:
        return None

    profile = _ask(llm, model, _SYSTEM, f"Conversation:\n{transcript}")
    # Higher effort: iteratively critique + refine (deeper reasoning, same model).
    for _ in range(passes - 1):
        critique = _ask(
            llm, model,
            "You are a skeptical reviewer defending the CONTACT. For each "
            "negative or clinical-sounding claim in this profile, argue the most "
            "innocent, benign, or age-typical explanation, and flag anything "
            "over-read from thin evidence or stated as a fixed trait. Be specific.",
            f"Conversation:\n{transcript}\n\nProfile:\n{profile}",
        )
        profile = _ask(
            llm, model, _SYSTEM,
            f"Conversation:\n{transcript}\n\nYour draft:\n{profile}\n\n"
            f"A reviewer noted:\n{critique}\n\nProduce the improved final profile "
            "with the same sections.",
        )

    store.conn.execute(
        "INSERT INTO wa_unrestricted_profiles "
        "(contact_jid, profile, based_on_count, effort, updated_at) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(contact_jid) DO UPDATE SET "
        "profile = excluded.profile, based_on_count = excluded.based_on_count, "
        "effort = excluded.effort, updated_at = excluded.updated_at",
        (contact_jid, profile, count, effort, _utcnow()),
    )
    store.conn.commit()
    return profile
