""""Caliber" chats: a cheap, deterministic (no model call) read of how differently YOU write
to different people, so a chat with too little history of its own can still borrow real
examples from other chats where you write in roughly the same register - rather than falling
back to nothing, or to a generic voice that fits no one.

Four tiers, loosest to most careful:
    tight      - very short, heavy slang/abbreviations, few full sentences (closest friends)
    casual     - short-ish, some slang, mostly lowercase, occasional emoji
    measured   - fuller sentences, more correct capitalisation/punctuation (family, acquaintances)
    formal     - long, grammatically complete, little/no slang (work, officials, strangers)

Computed live from `wa_messages` every time - no new table, no migration, same style as
persona.py's `build_fingerprint` (also computed on demand). Cheap: a handful of SQL
aggregates over text you already sent, no LLM call, so it costs nothing to call per draft.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]"
)
# Casual markers across German/English texting - abbreviations, filler, slang. Deliberately a
# flat list, not a model call: the same reasoning as autoreply.py's keyword sensitive-content
# gate - cheap, deterministic, testable, good enough for a tier, not a precise score.
_CASUAL_WORDS = {
    "ne", "nee", "nö", "jo", "joa", "digga", "lol", "lmao", "bro", "alles gut", "k", "ok",
    "bock", "ka", "kk", "omg", "wtf", "brudi", "mega", "geil", "haha", "hehe", "vllt", "ne?",
    "u", "ur", "wanna", "gonna", "lmaoo", "fr", "ngl", "idk", "yo",
}
MIN_MESSAGES_FOR_OWN_VOICE = 15  # below this, a chat is "sparse": blend in same-caliber examples
_SAMPLE_CAP = 300  # messages read per chat to build a profile - plenty, keeps the query cheap


@dataclass
class Profile:
    jid: str
    n_messages: int
    avg_words: float
    emoji_rate: float       # emoji-bearing messages / total
    casual_rate: float      # messages containing a casual marker / total
    full_stop_rate: float   # messages ending in . ! ? / total (a formality signal)
    caliber: str


def _own_texts(store, jid: str, cap: int = _SAMPLE_CAP) -> list[str]:
    rows = store.conn.execute(
        "SELECT text FROM wa_messages WHERE chat_jid = ? AND from_me = 1 AND type = 'text' "
        "AND text IS NOT NULL AND length(text) > 0 ORDER BY timestamp DESC LIMIT ?",
        (jid, cap),
    ).fetchall()
    return [r["text"] for r in rows]


def _classify(avg_words: float, emoji_rate: float, casual_rate: float, full_stop_rate: float) -> str:
    """Thresholds picked to separate "texting a close friend" from "writing a formal message",
    not to be precise science - a borrowed example from the wrong neighbouring tier is a much
    smaller problem than borrowing from the opposite end of the scale."""
    formality = full_stop_rate - casual_rate - 0.3 * emoji_rate
    if avg_words <= 3 and formality < 0.1:
        return "tight"
    if formality < 0.35:
        return "casual"
    if avg_words <= 12 and formality < 0.75:
        return "measured"
    return "formal"


def compute_profile(store, jid: str) -> Profile:
    texts = _own_texts(store, jid)
    n = len(texts)
    if n == 0:
        return Profile(jid, 0, 0.0, 0.0, 0.0, 0.0, "unknown")
    words = [len(t.split()) for t in texts]
    avg_words = sum(words) / n
    emoji_rate = sum(1 for t in texts if _EMOJI.search(t)) / n
    casual_rate = sum(1 for t in texts if any(w in _CASUAL_WORDS for w in re.findall(r"[a-zäöüß?]+", t.lower()))) / n
    full_stop_rate = sum(1 for t in texts if t.rstrip().endswith((".", "!", "?"))) / n
    caliber = _classify(avg_words, emoji_rate, casual_rate, full_stop_rate)
    return Profile(jid, n, avg_words, emoji_rate, casual_rate, full_stop_rate, caliber)


def caliber_for_chat(store, jid: str) -> str:
    return compute_profile(store, jid).caliber


def is_sparse(store, jid: str, min_messages: int = MIN_MESSAGES_FOR_OWN_VOICE) -> bool:
    row = store.conn.execute(
        "SELECT COUNT(*) AS n FROM wa_messages WHERE chat_jid = ? AND from_me = 1 AND type = 'text'", (jid,)
    ).fetchone()
    return (row["n"] if row else 0) < min_messages


def borrowed_examples(store, jid: str, caliber: str, limit: int = 20) -> list[str]:
    """Real examples of your own texting from OTHER chats at the same caliber - newest
    first across all of them, capped. Only ever your own words; nothing is invented."""
    others = store.conn.execute(
        "SELECT DISTINCT chat_jid FROM wa_messages WHERE from_me = 1 AND type = 'text' AND chat_jid != ?", (jid,)
    ).fetchall()
    out: list[str] = []
    for row in others:
        other_jid = row["chat_jid"]
        if len(out) >= limit:
            break
        if caliber_for_chat(store, other_jid) != caliber:
            continue
        out.extend(_own_texts(store, other_jid, cap=limit))
    return out[:limit]


__all__ = ["Profile", "compute_profile", "caliber_for_chat", "is_sparse", "borrowed_examples", "MIN_MESSAGES_FOR_OWN_VOICE"]
