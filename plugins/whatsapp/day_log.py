"""Live running day-log — append what's new as it arrives.

The watcher calls `append_new_events` each pass: every new incoming message since
the last position is appended to data/day-log/<local-date>.md as a cheap one-line
event ("14:32  Tom: about the trip …"), no model call. The 22:00 day-summary then
turns the day-log + chats into an LLM recap. A per-message cursor in
wa_sync_state makes it resumable and non-duplicating.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

_CURSOR = "daylog_cursor"
_PREVIEW = 90
_BATCH = 500


def _dir(config: dict) -> Path:
    from agent.config import PROJECT_ROOT

    db = Path(config["data"]["db_path"])
    if not db.is_absolute():
        db = PROJECT_ROOT / db
    d = db.parent / "day-log"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cursor(store) -> int:
    row = store.conn.execute("SELECT v FROM wa_sync_state WHERE k=?", (_CURSOR,)).fetchone()
    try:
        return int(row["v"]) if row and row["v"] else 0
    except (ValueError, TypeError):
        return 0


def _save_cursor(store, rowid: int) -> None:
    store.conn.execute(
        "INSERT INTO wa_sync_state (k,v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
        (_CURSOR, str(rowid)),
    )
    store.conn.commit()


def append_new_events(store, config: dict[str, Any], log=lambda _m: None) -> int:
    """Append new incoming messages to today's day-log. Returns count appended."""
    cursor = _cursor(store)
    rows = store.conn.execute(
        """
        SELECT m.rowid AS rid, m.chat_jid AS jid, m.sender_jid AS sender,
               m.text AS text, m.type AS type, m.timestamp AS ts,
               COALESCE(c.name, m.chat_jid) AS chat_name
        FROM wa_messages m LEFT JOIN wa_chats c ON c.jid = m.chat_jid
        WHERE m.rowid > ? AND m.from_me = 0
          AND m.chat_jid NOT LIKE '%@newsletter' AND m.chat_jid NOT LIKE '%@broadcast'
        ORDER BY m.rowid LIMIT ?
        """,
        (cursor, _BATCH),
    ).fetchall()
    if not rows:
        return 0

    # Resolve sender names for group messages in one query.
    sender_jids = {r["sender"] for r in rows if r["jid"].endswith("@g.us") and r["sender"]}
    names: dict[str, str] = {}
    if sender_jids:
        q = ",".join("?" * len(sender_jids))
        names = {
            r["jid"]: r["name"]
            for r in store.conn.execute(
                f"SELECT jid, name FROM wa_contacts WHERE jid IN ({q}) AND name IS NOT NULL",
                tuple(sender_jids),
            ).fetchall()
        }

    last_rid = cursor
    n = 0
    for r in rows:
        dt = datetime.fromtimestamp(r["ts"]).astimezone()  # local time
        preview = (r["text"] or f"[{r['type']}]").replace("\n", " ").strip()[:_PREVIEW]
        if r["jid"].endswith("@g.us"):
            who = f"{r['chat_name']} — {names.get(r['sender']) or 'someone'}"
        else:
            who = r["chat_name"]
        line = f"- {dt.strftime('%H:%M')}  **{who}**: {preview}"
        path = _dir(config) / f"{dt.date().isoformat()}.md"
        if not path.exists():
            path.write_text(f"# Day log — {dt.date().isoformat()}\n\n")
        with path.open("a") as fh:
            fh.write(line + "\n")
        last_rid = r["rid"]
        n += 1

    _save_cursor(store, last_rid)
    log(f"day-log: +{n} events")
    return n
