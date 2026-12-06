"""End-of-day summary — a written recap of the day's WhatsApp activity.

Runs ~22:00. Unlike the rolling per-chat summaries (stored in the DB), this is a
dated markdown FILE (data/day-summaries/YYYY-MM-DD.md). A file survives the DB
replica push, so the laptop can generate it as a fallback when the PC is off
without its work being overwritten. Idempotent: if today's file already exists
it is skipped, so whichever machine runs first "wins" and the other is a no-op.
"""

from __future__ import annotations

from whatsapp import llm_util as _U

import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

_MAX_CHATS = 25
_GIST_CAP = 120

_OVERVIEW_SYSTEM = (
    "You write a short, warm end-of-day recap of someone's messaging day, from "
    "the per-chat notes given. 2-4 sentences: who they talked to most, the mood, "
    "anything notable or that needs a reply. Plain and kind, no preamble."
)
_GIST_SYSTEM = (
    "In ONE short line (max ~18 words), say what happened in this chat today from "
    "the messages. Plain, factual, no preamble. Note if they're owed a reply."
)


def _dir(config: dict) -> Path:
    from agent.config import PROJECT_ROOT

    db = Path(config["data"]["db_path"])
    if not db.is_absolute():
        db = PROJECT_ROOT / db
    d = db.parent / "day-summaries"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path_for(config: dict, day: date) -> Path:
    return _dir(config) / f"{day.isoformat()}.md"


def _todays_chats(store, since: int):
    return store.conn.execute(
        """
        SELECT m.chat_jid AS jid, COALESCE(c.name, m.chat_jid) AS label,
               COUNT(*) AS n, SUM(CASE WHEN m.from_me=0 THEN 1 ELSE 0 END) AS incoming
        FROM wa_messages m LEFT JOIN wa_chats c ON c.jid = m.chat_jid
        WHERE m.timestamp >= ? AND m.chat_jid NOT LIKE '%@newsletter'
          AND m.chat_jid NOT LIKE '%@broadcast'
        GROUP BY m.chat_jid ORDER BY n DESC
        """,
        (since,),
    ).fetchall()


def _lines(store, jid: str, since: int) -> str:
    rows = store.conn.execute(
        "SELECT from_me, text, type FROM wa_messages WHERE chat_jid=? AND timestamp>=? "
        "ORDER BY timestamp DESC LIMIT ?",
        (jid, since, _GIST_CAP),
    ).fetchall()
    return "\n".join(
        f"{'me' if r['from_me'] else 'them'}: {r['text'] or '[' + str(r['type']) + ']'}"
        for r in reversed(rows)
    )


def day_summary(
    store, llm: Any, config: dict[str, Any], day: date | None = None,
    force: bool = False, log=lambda _m: None,
) -> Path | None:
    """Write (and return) today's day-summary file. Skips if it already exists
    (unless `force`). None if there was no activity to summarize."""
    day = day or datetime.now().astimezone().date()  # the user's local day
    out = path_for(config, day)
    if out.exists() and not force:
        log(f"{day} already summarized ({out.name})")
        return out

    # Local midnight → unix (message timestamps are absolute unix seconds).
    since = int(datetime(day.year, day.month, day.day).astimezone().timestamp())
    chats = _todays_chats(store, since)
    chats = [c for c in chats if c["incoming"]]  # days where others actually wrote
    if not chats:
        log("no activity today")
        return None

    model = config["models"]["background"]
    total = sum(c["n"] for c in chats)
    per_chat = []
    for c in chats[:_MAX_CHATS]:
        try:
            gist = "".join(llm.chat(
                messages=[{"role": "system", "content": _GIST_SYSTEM},
                          {"role": "user", "content": _lines(store, c["jid"], since)}],
                model=model, stream=False, num_ctx=_U.num_ctx(config, model), background=True,
            )).strip().splitlines()
            gist = gist[0] if gist else "(quiet)"
        except Exception:  # noqa: BLE001
            gist = "(couldn't summarize)"
        per_chat.append((c["label"], c["n"], gist))

    notes = "\n".join(f"- {label} ({n}): {g}" for label, n, g in per_chat)
    try:
        overview = "".join(llm.chat(
            messages=[{"role": "system", "content": _OVERVIEW_SYSTEM},
                      {"role": "user", "content": notes}],
            model=model, stream=False, num_ctx=_U.num_ctx(config, model), background=True,
        )).strip()
    except Exception:  # noqa: BLE001
        overview = ""

    body = [f"# Day summary — {day.isoformat()}",
            f"_{len(chats)} chats, {total} messages_\n"]
    if overview:
        body += ["## Overview", overview, ""]
    body += ["## Per chat", *[f"- **{label}** ({n}) — {g}" for label, n, g in per_chat]]
    out.write_text("\n".join(body) + "\n")
    log(f"wrote {out}")
    return out
