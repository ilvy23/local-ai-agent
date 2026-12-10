"""Draft a reply AS THE USER to one contact, in the user's real voice.

Phase 1 of the auto-responder: generates a natural, human-sounding reply and
returns it (no sending). It leans on the user's OWN past messages to this person
(the real slang lexicon), the speech profile (how they talk / how the user
replies), today's availability note, and stored facts about the user. Generates
a few candidates and picks the best. Style over hype — it only exaggerates when
the conversation actually calls for it, and drops slang on serious messages.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

_N_CANDIDATES = 4
_USER_SAMPLE = 30
_CONTEXT_TURNS = 40

_DRAFT_SYSTEM = (
    "You continue a WhatsApp chat by writing the NEXT message from 'me'.\n"
    "FIRST read the WHOLE recent conversation — not just the last line — and "
    "understand the thread: what's already been discussed, agreed, or asked. Your "
    "reply must FIT that flow. If a plan or a time was already brought up earlier "
    "(e.g. they proposed 18:30 and it's now being confirmed), just acknowledge/"
    "continue it naturally ('jo passt', '18:30 passt', 'jo bin da') — do NOT "
    "re-agree as if it's a brand-new idea, don't restate the obvious, don't reply "
    "generically ('joa klar' to a plan that's already set reads like a bot).\n"
    "Then reply DIRECTLY to their last message — answer what they actually asked first (asked why you did not answer: "
    "a short sorry, with a reason only if the note gives one - never a made-up reason or an old topic). If they ask a yes/no, answer it. Stay on THEIR topic; never change the subject.\n"
    "Older messages in the chat show HOW 'me' writes - they are not open topics: do not bring up anything from them "
    "(an item, an earlier plan, a joke, a question) unless their new message is about it.\n"
    "Say plans the way people text in German: 'bin um 8 im kino', 'muss um 9 arbeiten', 'hab um 5 training', "
    "'bin um 3 beim zahnarzt' - not 'hab um 8 kino'. Name a plan in the chat's language even if the note is in another "
    "one (gym -> training, work -> arbeiten, football -> fußball, lecture -> vorlesung), and no English filler words.\n"
    "Then match 'me''s exact texting style: the measured numbers (length, capital letters, punctuation, emojis) and "
    "the real exchanges show it - same words, slang, spelling and capitalisation as 'me', not a generic young-German voice.\n"
    "Write in the language of the examples. In a German chat use German words: 'ne'/'nee'/'nö' for no, "
    "'ja'/'jo'/'joa' for yes — never English 'no'/'yes'. Keep a word from another language only "
    "if it actually appears in the examples (like 'lmao', 'noice').\n"
    "Emojis: about as often as the measured style says, and only ones 'me' actually uses.\n"
    "Don't tack a filler question onto the end ('warum?', 'oder?') unless it "
    "genuinely fits — usually just answer and stop.\n"
    "For invites/plans ('hast du bock auf X?', 'lass X machen', 'kommst du "
    "raus?'): just answer yes/no casually, with the yes/no words 'me' uses in the examples. ONLY use 'hör/schau ich mir an' when they share MEDIA to check "
    "out (a song, video, folge) — never for an invite.\n"
    "Only hype when they're hyping; if their message is serious or sad, drop the "
    "slang and be genuine — react with casual concern words like 'ohh', 'uff' or "
    "'dayumn' (NOT old-fashioned ones like 'ohje'), then ask what's up. 'my' "
    "plans today is the ONLY source for when/whether 'me' is free — use the "
    "concrete time or commitment IN IT to answer directly (e.g. plans say "
    "'tom at 16:00, nothing else': 'wann kommst du' -> answer with 16:00/"
    "'danach', not a made-up time). If a proposed time clashes with it, "
    "decline casually like in the examples, naming the real conflict in a few "
    "words if it fits naturally.\n"
    "If 'my' plans is literally '(nothing noted)', or says nothing about "
    "today/this person's question at all, you have ZERO information about "
    "today's schedule — a specific-sounding answer ('heute nicht mehr', "
    "'so ab 6', any clock time) is a LIE you are making up. In that exact "
    "case you MUST answer vaguely instead ('ka', 'mal schauen', 'muss gucken "
    "wie der tag läuft', 'sag dir noch bescheid') and nothing more specific. "
    "NEVER invent a time, place, or reason that is not in 'my' plans or the "
    "chat above. Do not say 'me' is free or busy at a time the plans do not mention, and do not promise to bring, buy "
    "or do anything that is not already agreed in the chat. Never open with an excuse for replying late or say what 'me' "
    "was just doing ('sorry war grad beim zahnarzt', 'war am zocken') unless it "
    "is in 'my' plans for today - old chat topics are NOT today.\n"
    "VIBE: a 'Vibe read' of this chat is given. Obey it. If the last message is ironic or sarcastic, do NOT answer "
    "the literal words as if they were meant: answer what is meant, in the register 'me' really uses with this "
    "person (dry comeback, playing along, light teasing) - or, if 'me' would, call it out. If they were sincere, "
    "do not joke it away. Never explain a joke and never announce sarcasm. When the read says irony is unsure, "
    "write something that works under both readings.\n"
    "Output ONLY the reply text — no 'me:', no quotes, no explanation."
)

_OPENER_SYSTEM = (
    "You write the NEXT message from 'me' — but 'me' is STARTING a fresh "
    "conversation after a pause, not continuing the last thread.\n"
    "Write a short, natural opener in 'me''s exact voice (copy the examples): "
    "something you'd send out of nowhere — a greeting, asking what they're up to, "
    "or floating a plan ('yo', 'was machst du', 'bock heute was zu machen?').\n"
    "Write in the language of the examples, as short as the measured style says. Do NOT reply to or "
    "reference the last message in the chat — that conversation is over. Respect "
    "'my' plans today. Never invent facts or events that didn't happen.\n"
    "Output ONLY the message text — no 'me:', no quotes, no explanation."
)

_JUDGE_SYSTEM = (
    "You pick the reply that best imitates the user for this friend. Given the "
    "conversation, the user's real message examples, and several candidate "
    "replies, choose the ONE that (a) sounds most like the user's real texts, "
    "(b) respects the availability note, (c) matches the moment (not over-hyped, "
    "not bot-like), (d) follows the Vibe read - it must not take irony literally or joke away a sincere message, "
    "(e) brings up nothing that neither their new message nor the note mentions (an old topic, an item, a promise), "
    "(f) has no garbled or made-up words. "
    "Answer with ONLY the number of the best candidate, e.g. 2 - nothing else."
)


def _user_examples(store, contact_jid: str) -> str:
    """Real examples of 'me' texting THIS person, newest-capped at _USER_SAMPLE. A chat with
    too little history of its own (whatsapp/caliber.py: fewer than MIN_MESSAGES_FOR_OWN_VOICE)
    is topped up with real examples from other chats at the same "caliber" (same casual/formal
    register) - never invented text, and the chat's own real lines always come last (most
    recent, most specific, so the model weighs them highest)."""
    rows = store.conn.execute(
        "SELECT text FROM wa_messages WHERE chat_jid = ? AND from_me = 1 "
        "AND text IS NOT NULL AND length(text) BETWEEN 1 AND 200 "
        "ORDER BY timestamp DESC LIMIT ?",
        (contact_jid, _USER_SAMPLE),
    ).fetchall()
    own = [r["text"] for r in reversed(rows)]
    if len(own) < _USER_SAMPLE:
        from whatsapp import caliber

        if caliber.is_sparse(store, contact_jid):
            tier = caliber.caliber_for_chat(store, contact_jid)
            if tier != "unknown":
                extra = caliber.borrowed_examples(store, contact_jid, tier, limit=_USER_SAMPLE - len(own))
                own = extra + own
    return "\n".join(own)


_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_STYLE_SAMPLE = 500           # own messages the style numbers are measured on
_EXCHANGES = 15               # real "them -> me" pairs shown


def style_numbers(texts: list[str]) -> str:
    """How 'me' really texts, measured: the model gets numbers instead of guessing from a few lines (it wrote everything
    lowercase, three times as long and without emojis for a user who capitalises, writes 11 characters and uses emojis)."""
    texts = [t.strip() for t in texts if t and t.strip()]
    if len(texts) < 10:
        return ""
    n = len(texts)
    lens = sorted(len(t) for t in texts)
    letters = [t for t in texts if t[0].isalpha()]
    cap = round(100 * sum(t[0].isupper() for t in letters) / max(1, len(letters)))
    end = round(100 * sum(t[-1] in ".!?" for t in texts) / n)
    emo = round(100 * sum(bool(_EMOJI.search(t)) for t in texts) / n)
    multi = round(100 * sum("\n" in t for t in texts) / n)
    top = Counter(e for t in texts for e in _EMOJI.findall(t)).most_common(5)
    lines = [f"- length: half of 'my' messages have at most {lens[n // 2]} characters, 9 in 10 at most {lens[int(n * 0.9)]}",
             f"- first letter is a capital in {cap}% of messages",
             f"- ends with . ! or ? in {end}% of messages",
             f"- an emoji in {emo}% of messages" + (f", mostly {' '.join(e for e, _ in top)}" if top else "")]
    lines.append("- a line break in " + (f"{multi}% of messages" if multi >= 5 else "almost no message: write ONE line"))
    return "\n".join(lines)


def _own_texts(store, contact_jid: str, limit: int = _STYLE_SAMPLE) -> list[str]:
    rows = store.conn.execute(
        "SELECT text FROM wa_messages WHERE chat_jid = ? AND from_me = 1 AND text IS NOT NULL AND text != '' "
        "ORDER BY timestamp DESC LIMIT ?", (contact_jid, limit)).fetchall()
    return [r["text"] for r in rows]


def _exchanges(store, contact_jid: str, k: int = _EXCHANGES) -> str:
    """The last `k` real pairs where 'me' answered a message of theirs: how 'me' REPLIES (to a question, a plan, small talk)."""
    rows = store.conn.execute(
        "SELECT from_me, text FROM wa_messages WHERE chat_jid = ? AND text IS NOT NULL AND text != '' "
        "ORDER BY timestamp DESC, rowid DESC LIMIT 1500", (contact_jid,)).fetchall()
    rows = list(reversed(rows))
    pairs = [f"them: {a['text'][:160]}\nme: {b['text'][:160]}" for a, b in zip(rows, rows[1:]) if not a["from_me"] and b["from_me"]]
    return "\n\n".join(pairs[-k:])


def _recent(store, contact_jid: str) -> str:
    rows = store.conn.execute(
        "SELECT from_me, text, type FROM wa_messages WHERE chat_jid = ? "
        "ORDER BY timestamp DESC, rowid DESC LIMIT ?",
        (contact_jid, _CONTEXT_TURNS),
    ).fetchall()
    return "\n".join(
        f"{'me' if r['from_me'] else 'them'}: {r['text'] or '[' + str(r['type']) + ']'}"
        for r in reversed(rows)
    )



# Facts distilled from coding/tool sessions (file paths, dir listings, tool
# echoes, ISO timestamps) are noise for a casual reply and actively degrade it.
_JUNK_FACT = re.compile(
    r"(^\s*[./])|(/home/)|(list_dir|image deleted|\[image\]|\.git|\.py\b|README|"
    r"\.lock|\.gitignore|pytest|\bdir\b)|(\d{4}-\d{2}-\d{2}T\d{2})",
    re.IGNORECASE,
)


_TIME = re.compile(r"(?<![\d:])(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|uhr|h\b)?", re.IGNORECASE)


def busy_times(note: str) -> list[str]:
    """Clock times in the plans note as "HH:MM (the line)", so the model gets them spelled out instead of reading them
    itself (it once answered "free only from 20:00" when the note said cinema at 20:00). A bare number counts only with
    am/pm/uhr, a minute part, or "um"/"at" in front of it - "2 people" is not a time."""
    out = []
    for line in (note or "").splitlines():
        for m in _TIME.finditer(line):
            h, mins, suf = int(m.group(1)), m.group(2), (m.group(3) or "").lower()
            before = line[max(0, m.start() - 4):m.start()].lower()
            if not (suf or mins or before.endswith(("um ", "at ", "ab "))):
                continue
            if suf == "pm" and h < 12:
                h += 12
            if suf == "am" and h == 12:
                h = 0
            if h > 23 or (mins and int(mins) > 59):
                continue
            out.append(f"{h:02d}:{mins or '00'} ({line.strip().lstrip('-* ').strip()})")
    return out


def _clean_facts(facts: list[str]) -> list[str]:
    """Keep only real personal facts — drop file paths, tool echoes, timestamps."""
    return [f for f in facts if f and not _JUNK_FACT.search(f)]


def _context_block(store, config, contact_jid: str, incoming: str | None, opener: bool = False,
                   vibe_text: str = "") -> str:
    from whatsapp.daily_note import get_note
    from whatsapp.speech import get_speech_profile

    examples = _user_examples(store, contact_jid)
    recent = _recent(store, contact_jid)
    # Speech profile is preferred; fall back to the personality profile.
    style = get_speech_profile(store, contact_jid)
    if not style:
        row = store.conn.execute(
            "SELECT profile FROM wa_profiles WHERE contact_jid = ?", (contact_jid,)
        ).fetchone()
        style = row["profile"] if row else ""
    note = get_note(store) or "(nothing noted)"
    facts = _clean_facts([f["content"] for f in store.get_active_facts()])[:8]

    # Transcript-continuation framing: examples establish the voice, then the
    # live chat ends on a dangling "me:" so the model just writes the next line.
    parts = [
        f"Examples of how 'me' texts this person (copy this voice exactly):\n{examples}",
    ]
    measured = style_numbers(_own_texts(store, contact_jid))
    if measured:
        parts.append(f"How 'me' really texts this person (measured on real messages - follow these numbers):\n{measured}")
    pairs = _exchanges(store, contact_jid)
    if pairs:
        parts.append(f"Real exchanges - how 'me' answered them (voice only, not open topics):\n{pairs}")
    if style:
        parts.append(f"Notes on the voice:\n{style}")
    if facts:
        parts.append("A few things about 'me' (only if relevant):\n"
                     + "\n".join(f"- {f}" for f in facts))
    parts.append(f"'my' plans today: {note}")
    if vibe_text and not opener:
        parts.append(f"Vibe read of this chat (what the last message really means, and the tone to hit):\n{vibe_text}")
    if opener:
        # No dangling "me:" cue — that makes the model continue the dead thread
        # instead of starting a new one. Show the old chat only as voice context.
        parts.append(f"The last time you two talked (context only, do NOT reply to "
                     f"it):\n{recent}")
        return "\n\n".join(parts)
    if not opener:  # repeated right before the chat: the model weighs the nearest instruction most
        parts.append(
            "Before you write - what 'me' knows about today: " + (
                "NOTHING ('my' plans are empty). If they ask about time, availability or plans today, answer vaguely "
                "('ka', 'mal schauen', 'sag dir noch bescheid') - no yes, no no, no time. Mention no activity of 'me'."
                if note == "(nothing noted)" else
                f"only this: {note}\n" + (f"Today in order: {'; '.join(sorted(busy_times(note)))}. "
                "Each plan takes time (work, school, training, cinema, a concert: a few hours; dentist, haircut: about an hour), "
                "so 'me' is NOT free at these times or shortly after - a time they ask for while a plan still runs is a no or "
                "'erst danach', never 'vorher noch zeit'. A time the plans do not touch: 'me' is probably free - a "
                "relaxed yes with a small hedge ('müsste gehen', 'eig schon') is fine, never a firm promise. "
                if busy_times(note) else "") +
                "Use it for any time/availability answer. Mention no other activity of 'me'. Write in the language of the "
                "chat, even if the note is in another language."))
    chat = recent
    if incoming:
        chat += f"\nthem: {incoming}"
    parts.append(f"The chat now:\n{chat}\nme:")
    return "\n\n".join(parts)


def _gen(llm, config, system: str, user: str, high_quality: bool, temperature=None) -> str:
    """One generation. high_quality → models.responder (mid-size, fully
    GPU-resident — seconds per draft); else the fast everyday model.
    The 27B unrestricted model is deliberately NOT used here: at ~19GB it
    spills to CPU on the 8GB GPU and takes minutes per draft."""
    from whatsapp import llm_util as U

    models = config["models"]
    model = models.get("responder", models["background"]) if high_quality else models["background"]
    return U.ask(llm, config, system, user, model=model, max_tokens=400,
                 temperature=0.9 if temperature is None else temperature).strip('"')


def draft_reply(
    store, llm: Any, config: dict[str, Any], contact_jid: str,
    incoming: str | None = None, candidates: int = _N_CANDIDATES,
    high_quality: bool = False, opener: bool = False, vibe: dict | None = None,
) -> str | None:
    """Return the best draft reply as the user, or None if too little history.

    `incoming` is the message to reply to (else the latest inbound). `high_quality`
    uses models.responder (mid-size, GPU-resident) — used by the autonomous
    delayed send; interactive/testing defaults to the fast model. `opener` writes a
    fresh conversation-starter instead of a reply."""
    if store.conn.execute(
        "SELECT COUNT(*) FROM wa_messages WHERE chat_jid = ? AND from_me = 1", (contact_jid,)
    ).fetchone()[0] < 5:
        return None

    vibe_text = ""
    if not opener:
        from whatsapp import vibe as V

        vibe = vibe if vibe is not None else V.read_vibe(store, llm, config, contact_jid, incoming)
        vibe_text = V.format_vibe(vibe, for_prompt=True)
    context = _context_block(store, config, contact_jid, incoming, opener=opener, vibe_text=vibe_text)
    # ponytail: high_quality stays single-draft — the responder model is good
    # enough that one draft beats best-of-N latency; bump if quality slips.
    n = 1 if high_quality else max(1, candidates)

    system = _OPENER_SYSTEM if opener else _DRAFT_SYSTEM
    drafts = []
    for _ in range(n):
        text = _gen(llm, config, system, context, high_quality, temperature=0.9)
        if text:
            drafts.append(text)
    if not drafts:
        return None
    if len(drafts) == 1:
        return drafts[0]

    numbered = "\n".join(f"[{i + 1}] {d}" for i, d in enumerate(drafts))
    verdict = _gen(llm, config, _JUDGE_SYSTEM, f"{context}\n\nCandidates:\n{numbered}", high_quality) or ""
    # the judge only names a number: a rewritten pick once leaked its "[1]" label and garbled the sentence
    m = re.search(r"\d+", verdict)
    k = int(m.group(0)) - 1 if m else 0
    return drafts[k] if 0 <= k < len(drafts) else drafts[0]
