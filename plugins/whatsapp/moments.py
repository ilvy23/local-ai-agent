"""On-this-day — messages from this calendar date in earlier years.

Pure SQL, no model, zero cost: a little hit of nostalgia that reuses the message
store as-is. "A year ago today you and Alex were planning the trip." Read-only.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

# How many sample lines to show per (contact, year) memory.
_SAMPLES = 4


def on_this_day(store, now: int | None = None, month_day: str | None = None) -> list[dict[str, Any]]:
    """Messages from today's month-day in previous years, grouped newest-first.

    Returns a list of {label, year, years_ago, count, lines} — one entry per
    contact per past year that had messages on this date. `month_day` (MM-DD)
    and `now` are injectable for testing. 1:1 chats and groups both included;
    newsletters/broadcasts excluded.
    """
    now = int(time.time()) if now is None else now
    today = datetime.fromtimestamp(now, UTC)
    md = month_day or today.strftime("%m-%d")
    this_year = today.year

    rows = store.conn.execute(
        """
        SELECT m.chat_jid AS jid,
               COALESCE(c.name, m.chat_jid) AS label,
               CAST(strftime('%Y', m.timestamp, 'unixepoch') AS INTEGER) AS year,
               m.from_me AS from_me, m.text AS text, m.type AS type, m.timestamp AS ts
        FROM wa_messages m
        LEFT JOIN wa_chats c ON c.jid = m.chat_jid
        WHERE strftime('%m-%d', m.timestamp, 'unixepoch') = ?
          AND CAST(strftime('%Y', m.timestamp, 'unixepoch') AS INTEGER) < ?
          AND m.chat_jid NOT LIKE '%@newsletter'
          AND m.chat_jid NOT LIKE '%@broadcast'
        ORDER BY m.timestamp
        """,
        (md, this_year),
    ).fetchall()

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for r in rows:
        key = (r["jid"], r["year"])
        g = grouped.setdefault(
            key,
            {"label": r["label"], "year": r["year"],
             "years_ago": this_year - r["year"], "count": 0, "lines": []},
        )
        g["count"] += 1
        if len(g["lines"]) < _SAMPLES:
            who = "you" if r["from_me"] else "them"
            g["lines"].append(f"{who}: {r['text'] or '[' + str(r['type']) + ']'}")

    return sorted(grouped.values(), key=lambda g: (g["years_ago"], -g["count"]))
