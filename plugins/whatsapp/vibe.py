"""Vibe read: what a message REALLY means - tone, register, and above all irony and sarcasm.

A literal reading is the classic failure for German chats ("Na toll." / "Wow, pünktlich, ich bin beeindruckt 🙄"
answered as if it were praise). Before a reply is drafted this module builds an honest read of the conversation:

  * the last ~60 messages in full (local time, real names),
  * hard facts the model cannot feel: this person's BASELINE (how often they joke, laugh, use irony cues and
    emojis) and weak irony CUES in the latest messages,
  * the most similar earlier messages from THIS person and how the user actually answered them (found with
    the multilingual embedding model, which runs on the CPU/RAM only),
  * the user's speech profile,

and asks the model - with its reasoning switched on, this is the one place where thinking pays off - for a
structured verdict: what the last message literally says, what it means, how sure that is, the cue, and the
stance a reply should take. Nothing here sends anything.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from whatsapp import llm_util as U

logger = logging.getLogger(__name__)

CONTEXT_MESSAGES = 60
BASELINE_MESSAGES = 600
SIMILAR_K = 6
SIMILAR_MAX_DIST = 0.80          # bge-m3 vectors are unit length: cosine >= ~0.68
REPLY_WINDOW_S = 20 * 60

# Weak cues only. They are handed to the model as hints, never used as a verdict: the same words are sincere
# from a person who never jokes and sarcastic from one who teases all day.
_CUES: list[tuple[re.Pattern, str]] = [(re.compile(p, re.IGNORECASE), label) for p, label in [
    (r"\bna (klar|toll|super|prima|bravo|dann|sowas)\b", "'na klar/toll/super' (typisch sarkastisch)"),
    (r"\bja,? ?(nee|ne|klar|sicher|genau)\b", "'ja klar/nee/sicher' (oft abwertend)"),
    (r"\b(wow|super|toll|prima|großartig|wunderbar|fantastisch|geil|bravo)\b.{0,40}[🙄🙃😒😏😑]", "praise + eye-roll emoji"),
    (r"\bwie (immer|schön|toll|originell|überraschend|unerwartet)\b", "'wie immer / wie schön' (as always / how nice)"),
    (r"\bsehr (witzig|lustig|nett|originell|gut)\b", "'sehr witzig/nett'"),
    (r"\b(danke für nichts|was für eine überraschung|wer hätte das gedacht|das hätte ich nie gedacht)\b", "stock ironic phrase"),
    (r"\b(echt jetzt|ach wirklich|ach nee|achso|aha)\b[?!.]*", "mocking question or exclamation"),
    (r"\bich bin (beeindruckt|begeistert|überwältigt|gerührt)\b", "exaggerated feeling"),
    (r"\b(natürlich|selbstverständlich|sicherlich|logisch)\b[ ,.!]*$", "'natürlich.' (of course.) as the ending"),
    (r"[🙄🙃😒😏🤡😑]", "Ironie-Emoji"),
    (r"(/s\b|\bironie\b|\bsarkasmus\b|\bxd+\b)", "marked explicitly"),
    (r"([a-zäöü])\1{2,}\b", "stretched letters (sooo, yeees)"),
    (r"(?-i:\b[A-ZÄÖÜ]{4,}\b)", "CAPITALS"),
    (r"\.\.\.|…", "Auslassungspunkte"),
]]
_LAUGH = re.compile(r"(haha|hihi|lol|lmao|xd+|😂|🤣|💀|😆)", re.IGNORECASE)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")

_SYSTEM = (
    "You read the vibe of a WhatsApp conversation like a close friend who knows both people's humour. The chat is "
    "mostly GERMAN. 'Ich' is the user; the other person is {name}. Your job: decide what {name}'s LAST message "
    "really means - not only the words - and what tone a reply must hit.\n\n"
    "German irony and sarcasm - how it works:\n"
    "- Literal praise in a bad or silly situation is usually sarcasm: 'Na toll.', 'Super, genau das hat noch "
    "gefehlt', 'Wie schön 🙄', 'Wow, pünktlich, ich bin beeindruckt'.\n"
    "- Agreement phrases can be dismissive or mocking: 'ja klar', 'sicher', 'na dann', especially with trailing "
    "dots, 🙄/🙃/😒, or when the claim is unlikely.\n"
    "- Exaggeration ('bin gestorben', 'das beste Ding der Welt') and understatement ('nicht ganz optimal' for a "
    "disaster) both signal humour. Mock politeness between friends ('sehr gern, eure Hoheit'), rhetorical "
    "questions ('Echt jetzt?', 'Wer hätte das gedacht?'), quoting the other person's words back, and laughing "
    "emojis after an insult between friends are banter, not hostility. 💀 means 'I'm dying (laughing)'.\n"
    "- Context decides. The same words are sincere from someone who never jokes and sarcastic from someone who "
    "teases all day. Use the BASELINE and the earlier messages. Compare the sentiment of the words with the "
    "situation: a cheerful sentence about something bad is the classic tell.\n"
    "- If you truly cannot tell, say irony = \"unsure\" and give BOTH readings. Do not default to the sincere "
    "reading because it feels safer, and do not see sarcasm everywhere either.\n\n"
    "Return ONLY one JSON object (no markdown, no commentary) with these keys, values written in German:\n"
    "{{\"tone\": \"2-5 words, e.g. 'neckend, locker, leicht genervt'\", "
    "\"energy\": \"niedrig|mittel|hoch\", "
    "\"register\": \"how they write: du/Sie, slang, emojis, length\", "
    "\"last_message\": {{\"literal\": \"what the words say\", \"intended\": \"what is most likely meant\", "
    "\"irony\": \"keine|leicht|deutlich|unsicher\", \"confidence\": 0.0-1.0, \"cue\": \"the concrete signal\"}}, "
    "\"irony_earlier\": [{{\"when\": \"YYYY-MM-DD HH:MM\", \"text\": \"...\", \"meant\": \"...\"}}] (max 3, only "
    "clear cases), "
    "\"relationship\": \"how they treat each other, e.g. 'gegenseitiges Sticheln, eng'\", "
    "\"how_ich_answers\": \"how the user usually answers this kind of message\", "
    "\"reply_stance\": \"what the reply should DO (play along / dry comeback / sincere / short ...)\", "
    "\"avoid\": [\"misreadings or tones to avoid\"]}}"
)


# ----------------------------------------------------------------------------- hard facts

def cue_hits(text: str) -> list[str]:
    return [label for pattern, label in _CUES if pattern.search(text or "")]


def baseline(store, chat_jid: str) -> dict[str, Any]:
    """How this person writes, from their last messages: counts the model cannot feel from a few lines."""
    rows = store.conn.execute(
        "SELECT text FROM wa_messages WHERE chat_jid = ? AND from_me = 0 AND text IS NOT NULL AND text != '' "
        "ORDER BY timestamp DESC, rowid DESC LIMIT ?", (chat_jid, BASELINE_MESSAGES)).fetchall()
    texts = [r["text"] for r in rows]
    n = len(texts)
    if not n:
        return {"n": 0}
    cues = sum(1 for t in texts if cue_hits(t))
    return {
        "n": n,
        "irony_cue_share": round(cues / n, 2),
        "laugh_share": round(sum(1 for t in texts if _LAUGH.search(t)) / n, 2),
        "emoji_share": round(sum(1 for t in texts if _EMOJI.search(t)) / n, 2),
        "avg_chars": round(sum(len(t) for t in texts) / n),
        "question_share": round(sum(1 for t in texts if "?" in t) / n, 2),
    }


def _baseline_text(b: dict[str, Any]) -> str:
    if not b.get("n"):
        return "no history from this person yet"
    return (f"from their last {b['n']} messages: {int(b['irony_cue_share'] * 100)}% contain a weak irony cue, "
            f"{int(b['laugh_share'] * 100)}% laughter, {int(b['emoji_share'] * 100)}% emojis, "
            f"{int(b['question_share'] * 100)}% questions, average length {b['avg_chars']} characters")


def similar_exchanges(store, llm: Any, config: dict[str, Any], chat_jid: str, incoming: str) -> list[tuple[str, str]]:
    """(their earlier message, what the user answered) for the messages most similar to `incoming`.

    Found with the multilingual embedding model (bge-m3 via Ollama, num_gpu 0 = CPU/RAM only - the GPUs stay
    free for the big model). Silent on any failure: this is a bonus."""
    if not incoming or len(incoming.strip()) < 3:
        return []
    try:
        from agent.memory.vectors import VectorIndex

        vectors = VectorIndex(store)
        if not vectors.available:
            return []
        emb = llm.embed([incoming], model=config["models"]["embed"])[0]
        hits = vectors.search(emb, k=300, kinds=["wa_message"])
    except Exception:  # noqa: BLE001
        logger.debug("similar_exchanges: embedding search unavailable", exc_info=True)
        return []
    out: list[tuple[str, str]] = []
    seen: set[int] = set()
    for _text, _kind, ref, dist in hits:
        if dist is not None and dist > SIMILAR_MAX_DIST:
            break
        if ref in seen:
            continue
        seen.add(ref)
        row = store.conn.execute(
            "SELECT chat_jid, from_me, text, timestamp FROM wa_messages WHERE rowid = ?", (ref,)).fetchone()
        if not row or row["chat_jid"] != chat_jid or row["from_me"] or not row["text"]:
            continue
        reply = store.conn.execute(
            "SELECT text FROM wa_messages WHERE chat_jid = ? AND from_me = 1 AND text IS NOT NULL AND text != '' "
            "AND timestamp > ? AND timestamp <= ? ORDER BY timestamp, rowid LIMIT 1",
            (chat_jid, row["timestamp"], row["timestamp"] + REPLY_WINDOW_S)).fetchone()
        if reply:
            out.append((row["text"][:300], reply["text"][:300]))
        if len(out) >= SIMILAR_K:
            break
    return out


# ------------------------------------------------------------------------------- the read

def _extract_json(text: str) -> dict[str, Any] | None:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def read_vibe(store, llm: Any, config: dict[str, Any], chat_jid: str, incoming: str | None = None) -> dict[str, Any] | None:
    """The structured vibe read for this conversation, or None if there is too little to read."""
    rows = list(reversed(store.conn.execute(
        "SELECT rowid AS rowid_, sender_jid, from_me, text, type, timestamp FROM wa_messages WHERE chat_jid = ? "
        "ORDER BY timestamp DESC, rowid DESC LIMIT ?", (chat_jid, CONTEXT_MESSAGES)).fetchall()))
    if not rows and not incoming:
        return None
    name = U.chat_label(store, chat_jid)
    names = U.name_map(store, rows)
    lang_probe = [r["text"] for r in rows if r["text"]] + ([incoming] if incoming else [])
    me = U.user_label(U.language_hint(lang_probe))
    chat = U.transcript(rows, names, other=name, me=me)
    last_inbound = incoming or next((r["text"] for r in reversed(rows) if not r["from_me"] and r["text"]), "")
    if incoming:
        chat += f"\n(now) {name}: {incoming}"

    hints = [f"BASELINE of {name}: {_baseline_text(baseline(store, chat_jid))}."]
    cues = cue_hits(last_inbound)
    hints.append(f"Weak irony cues in {name}'s last message: {', '.join(cues) if cues else 'none found'} "
                 "(hints only - they decide nothing).")
    pairs = similar_exchanges(store, llm, config, chat_jid, last_inbound)
    if pairs:
        hints.append("Earlier messages from this person that resemble the last one, and how the user really "
                     "answered them (their message → the user's reply):\n" + "\n".join(f"- “{a}” → “{b}”" for a, b in pairs))
    try:
        from whatsapp.speech import get_speech_profile

        style = get_speech_profile(store, chat_jid)
        if style:
            hints.append(f"Speech profile of the two:\n{style[:1500]}")
    except Exception:  # noqa: BLE001
        pass

    user = f"Conversation (oldest first):\n{chat}\n\n" + "\n\n".join(hints) + \
           f"\n\nNow read the vibe. Focus on {name}'s LAST message."
    try:
        raw = U.ask(llm, config, _SYSTEM.format(name=name), user, max_tokens=6000, temperature=0.3, think=True,
                    model=config["models"].get("responder"))  # same model as the reply: no second model, no reload
    except Exception:  # noqa: BLE001
        logger.warning("vibe read failed", exc_info=True)
        return None
    data = _extract_json(raw)
    if data is None:
        try:
            retry = U.ask(llm, config, _SYSTEM.format(name=name),
                          user + "\n\nYour last answer was not valid JSON. Answer with ONLY the JSON object.",
                          max_tokens=4000, temperature=0.1, think=False, model=config["models"].get("responder"))
        except Exception:  # noqa: BLE001 - same contract as the first call: no vibe, never a crash
            logger.warning("vibe read retry failed", exc_info=True)
            return None
        data = _extract_json(retry)
    if data is not None:
        data["_similar"] = len(pairs)
        data["_baseline"] = baseline(store, chat_jid)
    return data


def format_vibe(v: dict[str, Any] | None, *, for_prompt: bool = False) -> str:
    """Readable text. `for_prompt` is the compact block handed to the reply-writing model."""
    if not v:
        return ""
    last = v.get("last_message") or {}
    lines = [
        f"Mood: {v.get('tone', '?')} · energy {v.get('energy', '?')} · {v.get('register', '')}".rstrip(" ·"),
        f"Last message - literally: {last.get('literal', '?')}",
        f"Last message - meant: {last.get('intended', '?')} "
        f"(irony: {last.get('irony', '?')}, confidence {last.get('confidence', '?')}; cue: {last.get('cue', '-')})",
        f"Relationship: {v.get('relationship', '?')}",
        f"How you usually answer: {v.get('how_ich_answers', '?')}",
        f"Reply stance: {v.get('reply_stance', '?')}",
    ]
    avoid = v.get("avoid") or []
    if avoid:
        lines.append("Avoid: " + "; ".join(str(a) for a in avoid))
    earlier = v.get("irony_earlier") or []
    if earlier and not for_prompt:
        lines.append("Earlier irony in this chat:")
        lines += [f"  - {e.get('when', '?')}: “{e.get('text', '')}” → {e.get('meant', '')}" for e in earlier[:3] if isinstance(e, dict)]
    return "\n".join(lines)
