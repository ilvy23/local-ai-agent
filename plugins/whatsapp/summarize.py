"""Chat summaries by map-reduce over stored notes - no drift, nothing silently forgotten.

The old version rolled one short summary forward batch after batch (80 messages, 8k context), so every pass
re-summarised a summary and details melted away. Now:

  MAP     the chat is cut into slices of ~10k tokens (cut at silences, in local time). Each slice is read in
          full and condensed to notes - events, facts about people, decisions/promises, open questions -
          straight from the raw messages. Notes are stored (`wa_chat_notes`) and only recomputed when their
          slice changed, so new messages cost one slice, not a whole chat.
  REDUCE  the stored summary (`wa_chat_summaries.summary`, compact, used by the digest, replies, tools) is
          written from the notes of all slices, newest information winning. Many slices reduce in stages.

The period and message count in the header are computed here, not by the model, and ISO dates in the output
are checked against the period (one retry if the model invented one). `depth=N` writes a longer, detailed
summary of the last N messages and does NOT replace the stored compact one.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

from whatsapp import llm_util as U

logger = logging.getLogger(__name__)

NOTES_VERSION = 2
MAX_DEPTH = 3000                 # deep dive: last N messages (was 1000)
STRUCTURED_THRESHOLD = 300       # kept for profile.py
SUMMARIZE_NUM_CTX = 32768        # kept for profile.py imports; calls use llm_util.num_ctx
MAP_TOKENS = 10_000              # transcript tokens per slice (capped to a fifth of the context)
MAP_OUT = 1800
COMPACT_WORDS = 350
DETAILED_WORDS = 900

_HEADINGS = {
    "German": ("Worum es geht", "Wichtige Fakten", "Verlauf", "Offen / Zuletzt", "Ton"),
    "English": ("Overview", "Key facts", "Timeline", "Open / Latest", "Tone"),
}
_PERIOD = {"German": "Zeitraum", "English": "Period"}
_MSGS = {"German": "Nachrichten", "English": "messages"}

_MAP_SYSTEM = (
    "You are a careful note-taker for the user's own WhatsApp archive. You get one slice of a {kind}, messages "
    "in chronological order under day headers (## YYYY-MM-DD). '{me}' is the user you take notes for - in your notes "
    "call them '{you}'{group_note}.\n"
    "Write dense, factual notes in {lang}. Rules:\n"
    "- Use ONLY what the messages say. Never guess feelings or motives; if something is unclear write 'unclear'.\n"
    "- Be exact about who did or said what. A question or request is NOT a promise, agreement or decision until the "
    "other side clearly agrees. A question nobody answered goes under 'Open questions' with who asked whom.\n"
    "- Start every item with its date as YYYY-MM-DD (copy it from the day header). Write every date ONLY in that "
    "ISO form - never '21.03.', '21 March' or 'yesterday'; if a message names a day, convert it to the ISO date.\n"
    "- Keep concrete details: names, places, numbers, prices, times, what a shared link/photo was about, plans, "
    "promises, decisions, deadlines, work/health/family facts, birthdays, preferences and opinions that were "
    "clearly stated. In groups say who said or did what.\n"
    "- Skip greetings, filler, stickers and small talk. Mention media only when it carries meaning.\n"
    "- If a later message changes or cancels an earlier plan, say so with both dates.\n"
    "Example of the exactness required (shortened German chat; 'Ich' is the user):\n"
    "  ## 2026-01-05\n  09:10 Anna: Kannst du morgen die Getränke mitbringen?\n  09:12 Ich: Mach ich.\n"
    "  09:15 Anna: Und kannst du auch das Zelt checken?\n  09:40 Anna: Hallo?\n"
    "Correct notes: under 'Decisions & promises': '- 2026-01-05: du sagst zu, morgen die Getränke mitzubringen.' "
    "Under 'Open questions': '- 2026-01-05: Anna bat dich, das Zelt zu prüfen und hakte nach - keine Antwort von "
    "dir.' WRONG would be to write that du agreed to check the tent.\n"
    "Output Markdown with exactly these sections, omitting empty ones:\n"
    "### Events & plans\n### Facts about people\n### Decisions & promises\n### Open questions\n### Tone & dynamics "
    "(one or two lines)\n"
    "No preamble, no closing remarks."
)

_VERIFY_SYSTEM = (
    "You fact-check notes about a WhatsApp {kind} against the real transcript. You get the TRANSCRIPT and two "
    "sections of the notes. For EVERY item under 'Decisions & promises' find the message where that person "
    "actually agrees, promises or decides. A question or request ('Kannst du ...?', 'Machst du ...?') is NOT "
    "agreement; an agreement is a later message from the OTHER side that clearly says yes ('mach ich', 'ok', "
    "'passt', 'klar'). Check also WHO said it: do not attribute one person's words to the other.\n"
    "Keep items that are proven. Move every unproven item to 'Open questions' and say who asked whom and that "
    "there was no answer. Also add any question in the transcript that nobody answered. Do not invent anything and "
    "keep the ISO dates. Answer in {lang} with ONLY these two sections, exactly with these headings:\n"
    "### Decisions & promises\n### Open questions"
)

_MERGE_SYSTEM = (
    "You merge notes about consecutive parts of one WhatsApp {kind} into ONE set of notes, oldest part first. "
    "Keep every concrete fact, date (YYYY-MM-DD), name, number, plan, promise and decision. Later notes override "
    "earlier ones (say what changed and when). Remove duplicates only. Same sections as the input, in {lang}. "
    "Use only what the notes say. No preamble."
)

_REDUCE_SYSTEM = (
    "You write the final summary of a WhatsApp {kind} for its owner, from notes about consecutive parts of the "
    "chat (oldest first; the owner is '{me}' in the transcripts - address them as '{you}', never as 'me'). Write in "
    "{lang}, Markdown, at most about {words} words, with exactly "
    "these section headings (as **bold** lines):\n{headings}\n"
    "Rules: use ONLY the notes - no guessing, no flattery, no advice. Dates always as YYYY-MM-DD (never 21.03. or "
    "'March 21') and only dates that appear in the notes. Keep who-did-what exact; a question or request that was "
    "never answered or agreed is OPEN, not a promise. Later information overrides earlier information. 'Key facts' = durable facts about "
    "the people and the relationship (jobs, places, family, preferences, important dates), each with its date when "
    "known. 'Timeline' = the turning points in order, one line each. '{open_h}' = what is still open or planned as "
    "of the latest notes: promises, unanswered questions, upcoming plans, with who and when. Be specific and "
    "compact; skip a section only if there is truly nothing. Reply with ONLY the summary."
)


# ----------------------------------------------------------------------------------- storage

def ensure_tables(store) -> None:
    store.conn.execute(
        "CREATE TABLE IF NOT EXISTS wa_chat_notes ("
        "chat_jid TEXT NOT NULL, first_rowid INTEGER NOT NULL, last_rowid INTEGER NOT NULL, "
        "n_msgs INTEGER NOT NULL, start_ts INTEGER, end_ts INTEGER, notes TEXT, version INTEGER, "
        "updated_at TEXT, PRIMARY KEY (chat_jid, first_rowid))"
    )
    store.conn.commit()


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _is_group_chat(store, chat_jid: str) -> bool:
    row = store.conn.execute("SELECT is_group FROM wa_chats WHERE jid = ?", (chat_jid,)).fetchone()
    if row is not None and row["is_group"] is not None:
        return bool(row["is_group"])
    return chat_jid.endswith("@g.us")


def _message_count(store, chat_jid: str) -> int:
    return store.conn.execute("SELECT COUNT(*) AS n FROM wa_messages WHERE chat_jid = ?", (chat_jid,)).fetchone()["n"]


def _get_summary_row(store, chat_jid: str):
    return store.conn.execute(
        "SELECT summary, covered_through FROM wa_chat_summaries WHERE chat_jid = ?", (chat_jid,)).fetchone()


def _save_summary(store, chat_jid: str, summary: str, covered_through: int, last_rowid: int) -> None:
    store.conn.execute(
        "INSERT INTO wa_chat_summaries (chat_jid, summary, covered_through, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(chat_jid) DO UPDATE SET summary = excluded.summary, "
        "covered_through = excluded.covered_through, updated_at = excluded.updated_at",
        (chat_jid, summary, covered_through, _utcnow()),
    )
    store.conn.execute(
        "INSERT INTO wa_sync_state (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        (f"summ_cursor:{chat_jid}", f"{covered_through}:{last_rowid}"),
    )
    store.conn.commit()


def _rows(store, chat_jid: str, limit: int | None = None) -> list:
    sql = ("SELECT rowid AS rowid_, sender_jid, from_me, text, type, timestamp FROM wa_messages "
           "WHERE chat_jid = ? ORDER BY timestamp, rowid")
    if limit:
        sql = ("SELECT * FROM (SELECT rowid AS rowid_, sender_jid, from_me, text, type, timestamp FROM wa_messages "
               "WHERE chat_jid = ? ORDER BY timestamp DESC, rowid DESC LIMIT ?) ORDER BY timestamp, rowid_")
        return store.conn.execute(sql, (chat_jid, limit)).fetchall()
    return store.conn.execute(sql, (chat_jid,)).fetchall()


# --------------------------------------------------------------------------------- the passes

def _kind(is_group: bool) -> str:
    return "group chat" if is_group else "one-to-one conversation between the user and one other person"


def _you(lang: str) -> str:
    return "du" if lang == "German" else "you"


def _map_slice(llm, config, model, chunk, names, label, is_group, lang) -> str:
    system = _MAP_SYSTEM.format(
        kind=_kind(is_group), lang=lang, me=U.user_label(lang), you=_you(lang),
        group_note=" (the other speakers are named in the messages)" if is_group else f"; the other person is {label}")
    user = U.transcript(chunk, names, other=label if not is_group else "unknown", me=U.user_label(lang))
    return U.ask(llm, config, system, user, model=model, max_tokens=MAP_OUT, temperature=0.2)


_SECTION = re.compile(r"(?m)^### (.+?)\s*$")


def _split_sections(notes: str) -> dict[str, str]:
    """{'Events & plans': '- ...', ...} in order; text before the first heading is dropped."""
    parts = _SECTION.split(notes)
    return {parts[i].strip(): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def _join_sections(sections: dict[str, str]) -> str:
    return "\n\n".join(f"### {name}\n{body}" for name, body in sections.items() if body.strip())


def _verify_commitments(llm, config, model, chunk, names, label, is_group, lang, notes: str) -> str:
    """Second look at 'Decisions & promises': an unanswered request is not a promise (the classic slip: 'Kannst du
    X mitbringen?' recorded as 'du sagst zu'). Unproven items move to 'Open questions'. Any failure keeps the notes."""
    sections = _split_sections(notes)
    promises = sections.get("Decisions & promises", "")
    if not promises.strip():
        return notes
    transcript = U.transcript(chunk, names, other=label if not is_group else "unknown", me=U.user_label(lang))
    user = (f"TRANSCRIPT:\n{transcript}\n\nNOTES TO CHECK:\n### Decisions & promises\n{promises}\n\n"
            f"### Open questions\n{sections.get('Open questions', '(none)')}")
    try:
        out = U.ask(llm, config, _VERIFY_SYSTEM.format(kind=_kind(is_group), lang=lang), user, model=model,
                    max_tokens=1200, temperature=0.0)
    except Exception:  # noqa: BLE001
        logger.warning("commitment check failed; keeping the notes as they were", exc_info=True)
        return notes
    checked = _split_sections(out)
    if "Decisions & promises" not in checked and "Open questions" not in checked:
        return notes
    merged = dict(sections)
    for name in ("Decisions & promises", "Open questions"):
        if name in checked:
            merged[name] = checked[name]
    return _join_sections(merged)


def _merge_notes(llm, config, model, notes: list[str], is_group, lang, budget: int) -> list[str]:
    """Stage-wise merge until all notes fit into `budget` tokens together."""
    while sum(U.est_tokens(n) for n in notes) > budget and len(notes) > 1:
        merged, batch, used = [], [], 0
        for n in notes:
            t = U.est_tokens(n)
            if batch and used + t > budget * 0.8:
                merged.append(batch)
                batch, used = [], 0
            batch.append(n)
            used += t
        merged.append(batch)
        notes = [b[0] if len(b) == 1 else U.ask(
            llm, config, _MERGE_SYSTEM.format(kind=_kind(is_group), lang=lang),
            "\n\n=== NEXT PART ===\n\n".join(b), model=model, max_tokens=MAP_OUT * 2, temperature=0.1) for b in merged]
    return notes


def _reduce(llm, config, model, notes, rows, is_group, lang, words) -> str:
    heads = _HEADINGS.get(lang, _HEADINGS["English"])
    system = _REDUCE_SYSTEM.format(
        kind=_kind(is_group), lang=lang, words=words, open_h=heads[3], me=U.user_label(lang), you=_you(lang),
        headings="\n".join(f"**{h}**" for h in heads))
    budget = U.input_budget(config, model, reserve_output=words * 3)
    notes = _merge_notes(llm, config, model, notes, is_group, lang, budget)
    body = "\n\n=== NEXT PART ===\n\n".join(notes)
    out = U.ask(llm, config, system, body, model=model, max_tokens=max(900, words * 3), temperature=0.2)
    # Only dates that occur in the notes (or the chat's own first/last day) may appear: plans for the future are
    # legitimate, invented or mangled dates are not.
    allowed = U.iso_dates(body) | {U.day_of(rows[0]["timestamp"]), U.day_of(rows[-1]["timestamp"])}
    out = U.normalize_dates(out, allowed)
    stray = U.dates_not_in(out, allowed)
    if stray:
        logger.info("summary mentions dates outside the chat's period %s - retrying once", stray)
        out = U.ask(llm, config, system,
                    body + f"\n\nIMPORTANT: your last attempt contained dates that do not occur in the notes "
                           f"({', '.join(stray)}). Use only dates from the notes.",
                    model=model, max_tokens=max(900, words * 3), temperature=0.1)
        out = U.normalize_dates(out, allowed)
    return out


def _header(rows, lang: str) -> str:
    lo, hi = U.day_of(rows[0]["timestamp"]), U.day_of(rows[-1]["timestamp"])
    return f"*{_PERIOD.get(lang, 'Period')}: {lo} – {hi} · {len(rows)} {_MSGS.get(lang, 'messages')}*"


def _build(store, llm, config, chat_jid, rows, *, words: int, use_cache: bool) -> str:
    model = config["models"]["background"]
    is_group = _is_group_chat(store, chat_jid)
    label = U.chat_label(store, chat_jid)
    names = U.name_map(store, rows)
    lang = U.language_hint([r["text"] for r in rows[-600:]])
    max_tokens = min(MAP_TOKENS, int(U.num_ctx(config, model) * 0.2))
    chunks = U.chunk_rows(rows, max_tokens)
    stored = {}
    if use_cache:
        for r in store.conn.execute("SELECT * FROM wa_chat_notes WHERE chat_jid = ? AND version = ?",
                                    (chat_jid, NOTES_VERSION)):
            stored[(r["first_rowid"], r["last_rowid"], r["n_msgs"])] = r["notes"]
    notes: list[str] = []
    keep_keys = []
    for chunk in chunks:
        key = (chunk[0]["rowid_"], chunk[-1]["rowid_"], len(chunk))
        keep_keys.append(key[0])
        text = stored.get(key)
        if text is None:
            text = _map_slice(llm, config, model, chunk, names, label, is_group, lang)
            if not text:
                raise RuntimeError("empty notes from the model")
            if config["whatsapp"].get("verify_commitments", True):
                text = _verify_commitments(llm, config, model, chunk, names, label, is_group, lang, text)
            if use_cache:
                store.conn.execute(
                    "INSERT OR REPLACE INTO wa_chat_notes (chat_jid, first_rowid, last_rowid, n_msgs, start_ts, "
                    "end_ts, notes, version, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    (chat_jid, key[0], key[1], key[2], chunk[0]["timestamp"], chunk[-1]["timestamp"], text,
                     NOTES_VERSION, _utcnow()))
                store.conn.commit()
        notes.append(f"[{U.day_of(chunk[0]['timestamp'])} – {U.day_of(chunk[-1]['timestamp'])}]\n{text}")
    if use_cache and keep_keys:
        q = ",".join("?" * len(keep_keys))
        store.conn.execute(f"DELETE FROM wa_chat_notes WHERE chat_jid = ? AND first_rowid NOT IN ({q})",
                           (chat_jid, *keep_keys))
        store.conn.commit()
    body = _reduce(llm, config, model, notes, rows, is_group, lang, words)
    return f"{_header(rows, lang)}\n\n{body}"


# ------------------------------------------------------------------------------------ public

def summarize_chat(store, llm: Any, config: dict[str, Any], chat_jid: str, depth: int | None = None) -> str | None:
    """The chat's summary (compact, stored) - or with `depth=N` a detailed summary of the last N messages.

    Returns None when the chat has fewer than `whatsapp.min_messages` messages. Incremental: unchanged
    slices reuse their stored notes, so new messages cost one slice call plus the reduce. A failing model call
    keeps the previous summary instead of replacing it with nothing."""
    wa = config["whatsapp"]
    ensure_tables(store)
    if _message_count(store, chat_jid) < wa.get("min_messages", 5):
        return None

    if depth is not None:
        rows = _rows(store, chat_jid, min(max(1, depth), MAX_DEPTH))
        return _build(store, llm, config, chat_jid, rows, words=wa.get("summary_words_detailed", DETAILED_WORDS),
                      use_cache=False) if rows else None

    rows = _rows(store, chat_jid)
    existing = _get_summary_row(store, chat_jid)
    last = rows[-1]
    if existing and existing["covered_through"] is not None and existing["covered_through"] >= last["timestamp"] \
            and _notes_current(store, chat_jid, last["rowid_"]):
        return existing["summary"]
    try:
        summary = _build(store, llm, config, chat_jid, rows, words=wa.get("summary_words", COMPACT_WORDS),
                         use_cache=True)
    except Exception:  # noqa: BLE001 - keep what we had
        logger.warning("Summarizing chat %s failed; keeping the previous summary.", chat_jid, exc_info=True)
        return existing["summary"] if existing else None
    _save_summary(store, chat_jid, summary, last["timestamp"], last["rowid_"])
    return summary


def _notes_current(store, chat_jid: str, max_rowid: int) -> bool:
    row = store.conn.execute(
        "SELECT MAX(last_rowid) AS m, MIN(version) AS v FROM wa_chat_notes WHERE chat_jid = ?", (chat_jid,)).fetchone()
    return bool(row and row["m"] is not None and row["m"] >= max_rowid and row["v"] == NOTES_VERSION)


def summarize_all(store, llm: Any, config: dict[str, Any], limit: int | None = None, on_item=None) -> dict[str, int]:
    """Summarize every chat whose notes/summary are not up to date. Chats still on the old format are upgraded.
    Returns {"summarized": n, "skipped": m}. `on_item(name)` is called before each chat."""
    ensure_tables(store)
    min_messages = config["whatsapp"].get("min_messages", 5)
    rows = store.conn.execute(
        "SELECT m.chat_jid AS chat_jid, MAX(m.timestamp) AS max_ts, MAX(m.rowid) AS max_rowid, COUNT(*) AS n "
        "FROM wa_messages m GROUP BY m.chat_jid HAVING n >= ? ORDER BY max_ts DESC", (min_messages,)).fetchall()

    from agent.governor import wait_until_clear

    summarized = skipped = 0
    for row in rows:
        wait_until_clear(config, on_wait=lambda r: logger.info("Background paused: %s", r))
        chat_jid = row["chat_jid"]
        existing = _get_summary_row(store, chat_jid)
        covered = existing["covered_through"] if existing else None
        if covered is not None and covered >= row["max_ts"] and _notes_current(store, chat_jid, row["max_rowid"]):
            skipped += 1
            continue
        if on_item is not None:
            on_item(U.chat_label(store, chat_jid))
        try:
            summarize_chat(store, llm, config, chat_jid)
            summarized += 1
        except Exception:  # noqa: BLE001 - one bad chat must not abort the batch
            logger.warning("Summarizing chat %s failed; continuing.", chat_jid)
            skipped += 1
        if limit is not None and summarized >= limit:
            break
    return {"summarized": summarized, "skipped": skipped}
