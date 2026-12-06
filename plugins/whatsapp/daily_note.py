"""Daily availability note — "when are you free / what are your plans today?".

One free-text row per day (wa_daily_note). Two ways in: `nightage wa brief`/`wa plans`
(asked on the first companion launch of the day), or `ingest_from_self_chat` - the
"message yourself" chat, read each sync pass (whatsapp/watch.py::refresh_once), which
lets the note be written by just texting it to yourself on your phone instead of
running a CLI command. The auto-responder reads the note verbatim so it can decline
plans that clash — no datetime parsing, the model reads prose fine.
"""

from __future__ import annotations

from datetime import UTC, date, datetime


def _today() -> str:
    return datetime.now().astimezone().date().isoformat()


def get_note(store, day: str | None = None) -> str | None:
    row = store.conn.execute(
        "SELECT note FROM wa_daily_note WHERE date = ?", (day or _today(),)
    ).fetchone()
    return row["note"] if row and row["note"] else None


def set_note(store, note: str, day: str | None = None) -> None:
    store.conn.execute(
        "INSERT INTO wa_daily_note (date, note, updated_at) VALUES (?, ?, ?) "
        "ON CONFLICT(date) DO UPDATE SET note = excluded.note, updated_at = excluded.updated_at",
        (day or _today(), note, datetime.now(UTC).isoformat()),
    )
    store.conn.commit()


def needs_intake(store, day: str | None = None) -> bool:
    """True if we haven't recorded today's availability note yet."""
    return get_note(store, day) is None


def own_jid(bridge) -> str | None:
    """The paired number's own JID ("message yourself" chat), or None if the bridge
    can't say (not running, or an old bridge build without /status's `me` field)."""
    jids = own_jids(bridge)
    return jids[0] if jids else None


def own_jids(bridge) -> list[str]:
    """Every JID the self-chat can live under: the phone-number JID and, since WhatsApp's
    move to @lid ids, the own @lid JID (bridge /status `me_lid`). Empty if the bridge is down."""
    try:
        st = bridge.status()
    except Exception:  # noqa: BLE001 - bridge down/unreachable is routine, never fatal here
        return []
    return [j for j in (f"{st['me']}@s.whatsapp.net" if st.get("me") else None,
                        f"{st['me_lid']}@lid" if st.get("me_lid") else None) if j]


def ingest_from_self_chat(store, bridge, day: str | None = None) -> str | None:
    """Build/replace today's note from today's self-sent messages in the "message
    yourself" chat (own_jid), newest-ignorant - oldest first, so a running
    morning-brain-dump reads in the order it was written. Returns the new note, or
    None when the bridge can't be reached or nothing has been self-sent today yet
    (in which case any existing note - from `wa brief`/`wa plans`, or an earlier
    pass today - is left untouched rather than wiped back to empty).

    Deliberately `type='text'` only, same guard as autoreply.py: a self-sent photo
    or voice note is not a plan to parse."""
    jids = own_jids(bridge)
    if not jids:
        return None
    d = day or _today()
    rows = store.conn.execute(
        f"SELECT text FROM wa_messages WHERE chat_jid IN ({','.join('?' * len(jids))}) AND from_me = 1 "
        "AND type = 'text' AND text IS NOT NULL AND length(text) > 0 "
        "AND date(timestamp, 'unixepoch', 'localtime') = ? "
        "ORDER BY timestamp ASC",
        (*jids, d),
    ).fetchall()
    if not rows:
        return None
    note = "Today's brief (from self-chat):\n" + "\n".join(f"- {r['text']}" for r in rows)
    set_note(store, note, d)
    return note


__all__ = ["get_note", "set_note", "needs_intake", "own_jid", "own_jids", "ingest_from_self_chat"]
