"""Merge @lid chats into their real phone-number contact.

WhatsApp increasingly addresses DMs by an opaque ``@lid`` identity instead of
the phone JID, so the same person shows up as two chats (e.g. Kim under
``127…@lid`` *and* ``49170…@s.whatsapp.net``) with their messages split between
them. The bridge records the ``@lid -> phone`` pairs it sees on live message
keys; this module mirrors that map locally and rewrites the stored data so each
person is one contact again.

`store_lid_map` saves the pairs; `merge_lids` applies them (idempotent — safe to
run after every sync). Reassigning ``chat_jid``/``sender_jid`` never collides
because a message row's primary key is its WhatsApp id, which is unchanged.
"""

from __future__ import annotations

from typing import Any


def store_lid_map(store, pairs: list[dict[str, Any]]) -> int:
    """Upsert bridge-provided ``{lid, pn}`` pairs into wa_lid_map. Returns count."""
    n = 0
    for p in pairs:
        lid, pn = (p.get("lid") or "").strip(), (p.get("pn") or "").strip()
        if lid.endswith("@lid") and pn.endswith("@s.whatsapp.net"):
            store.conn.execute(
                "INSERT INTO wa_lid_map (lid, pn) VALUES (?, ?) "
                "ON CONFLICT(lid) DO UPDATE SET pn = excluded.pn",
                (lid, pn),
            )
            n += 1
    store.conn.commit()
    return n


def _has_lid_data(store, lid: str) -> bool:
    c = store.conn
    return bool(
        c.execute("SELECT 1 FROM wa_messages WHERE chat_jid = ? OR sender_jid = ? LIMIT 1",
                  (lid, lid)).fetchone()
        or c.execute("SELECT 1 FROM wa_chats WHERE jid = ? LIMIT 1", (lid,)).fetchone()
    )


def _merge_one(store, lid: str, pn: str) -> bool:
    """Move everything under `lid` onto `pn`. Returns True if anything moved."""
    c = store.conn
    if lid == pn or not _has_lid_data(store, lid):
        return False

    moved_msgs = c.execute(
        "SELECT COUNT(*) FROM wa_messages WHERE chat_jid = ?", (lid,)
    ).fetchone()[0]

    # Reassign the messages (as the chat and as the sender) to the phone JID.
    c.execute("UPDATE wa_messages SET chat_jid = ? WHERE chat_jid = ?", (pn, lid))
    c.execute("UPDATE wa_messages SET sender_jid = ? WHERE sender_jid = ?", (pn, lid))

    # Fold the chat row into the phone chat: create/keep the phone row, prefer a
    # real name, keep the latest activity; then drop the @lid row.
    lid_chat = c.execute(
        "SELECT name, is_group, last_message_at, updated_at FROM wa_chats WHERE jid = ?",
        (lid,),
    ).fetchone()
    if lid_chat is not None:
        c.execute(
            "INSERT INTO wa_chats (jid, name, is_group, last_message_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT(jid) DO UPDATE SET "
            "name = COALESCE(wa_chats.name, excluded.name), "
            "last_message_at = MAX(COALESCE(wa_chats.last_message_at, 0), "
            "                      COALESCE(excluded.last_message_at, 0))",
            (pn, lid_chat["name"], lid_chat["is_group"] or 0,
             lid_chat["last_message_at"], lid_chat["updated_at"]),
        )
        c.execute("DELETE FROM wa_chats WHERE jid = ?", (lid,))

    # Carry a name over to the phone contact if it lacks one.
    c.execute(
        "UPDATE wa_contacts SET name = COALESCE(name, "
        "(SELECT name FROM wa_contacts WHERE jid = ?)) WHERE jid = ? AND name IS NULL",
        (lid, pn),
    )
    c.execute("DELETE FROM wa_contacts WHERE jid = ?", (lid,))

    # Reassign profiles if the phone side has none; drop the @lid ones otherwise.
    for table, key in (("wa_profiles", "contact_jid"),
                       ("wa_unrestricted_profiles", "contact_jid")):
        has_pn = c.execute(f"SELECT 1 FROM {table} WHERE {key} = ?", (pn,)).fetchone()
        if has_pn:
            c.execute(f"DELETE FROM {table} WHERE {key} = ?", (lid,))
        else:
            c.execute(f"UPDATE {table} SET {key} = ? WHERE {key} = ?", (pn, lid))

    # Auto-reply rows and aliases follow the contact, so a queued reply is not
    # left addressed to a JID the bridge allowlist no longer knows.
    c.execute("UPDATE wa_autoreply SET contact_jid = ? WHERE contact_jid = ?", (pn, lid))
    c.execute("UPDATE wa_aliases SET jid = ? WHERE jid = ?", (pn, lid))

    # Summaries can't be incrementally patched after messages move underneath
    # them (older merged-in messages sit before the cursor), so reset the phone
    # chat's summary + cursor to rebuild cleanly, and drop the @lid summary.
    if moved_msgs:
        c.execute("DELETE FROM wa_chat_summaries WHERE chat_jid IN (?, ?)", (lid, pn))
        c.execute("DELETE FROM wa_sync_state WHERE k IN (?, ?)",
                  (f"summ_cursor:{lid}", f"summ_cursor:{pn}"))
    else:
        c.execute("DELETE FROM wa_chat_summaries WHERE chat_jid = ?", (lid,))
        c.execute("DELETE FROM wa_sync_state WHERE k = ?", (f"summ_cursor:{lid}",))
    return True


def merge_lids(store) -> dict[str, int]:
    """Apply every known @lid->phone pair to the stored data. Idempotent.

    Returns {"pairs": total known, "merged": chats actually folded}."""
    pairs = store.conn.execute("SELECT lid, pn FROM wa_lid_map").fetchall()
    merged = 0
    for row in pairs:
        if _merge_one(store, row["lid"], row["pn"]):
            merged += 1
    store.conn.commit()
    return {"pairs": len(pairs), "merged": merged}
