"""Pull messages/contacts/chats from the WhatsApp bridge into the local DB.

`sync()` is the entry point: it reads the saved poll cursor from
`wa_sync_state`, pages through the bridge's `/messages` endpoint until
drained, UPSERTs everything into the v3 tables, and embeds new message
text into the vector index for semantic recall (Task 11 builds on top of
this). The cursor is persisted after every page, so a crash mid-sync
resumes from the last completed page instead of re-fetching from zero —
and since message ids are the primary key, even re-fetching the same
page again is a no-op.
"""

from __future__ import annotations

import os

import logging
from datetime import UTC, datetime
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_MESSAGE_PAGE_LIMIT = 500
_EMBED_BATCH_SIZE = 50

# Placeholder text the bridge emits for non-text messages (normalize.js), e.g.
# "[image] caption". Bare placeholders (no caption) carry no semantic content
# worth embedding, but are still stored so the message shows up in `wa chats`.
_PLACEHOLDER_TEXTS = {"[image]", "[video]", "[audio]", "[document]", "[sticker]", "[contact]", "[location]"}


class Bridge(Protocol):
    def messages(self, since: int, limit: int) -> dict[str, Any]: ...
    def contacts(self) -> dict[str, Any]: ...
    def chats(self) -> dict[str, Any]: ...


class LLM(Protocol):
    def embed(self, texts: list[str], model: str) -> list[list[float]]: ...


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _get_cursor(store) -> int:
    row = store.conn.execute("SELECT v FROM wa_sync_state WHERE k = 'cursor'").fetchone()
    return int(row["v"]) if row else 0


def _set_state(store, key: str, value: str) -> None:
    store.conn.execute(
        "INSERT INTO wa_sync_state (k, v) VALUES (?, ?) "
        "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        (key, value),
    )
    store.conn.commit()


def _is_embeddable(text: str | None) -> bool:
    if not text:
        return False
    return text.strip() not in _PLACEHOLDER_TEXTS


def _upsert_contact(store, contact: dict[str, Any]) -> None:
    store.conn.execute(
        "INSERT INTO wa_contacts (jid, name, is_group, updated_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(jid) DO UPDATE SET "
        "name = COALESCE(excluded.name, wa_contacts.name), "
        "is_group = excluded.is_group, updated_at = excluded.updated_at",
        (contact["jid"], contact.get("name"), contact.get("is_group"), _utcnow()),
    )


def _upsert_chat(
    store,
    jid: str,
    name: str | None = None,
    is_group: int | None = None,
    last_message_at: int | None = None,
) -> None:
    if is_group is None:
        is_group = 1 if jid.endswith("@g.us") else 0
    store.conn.execute(
        "INSERT INTO wa_chats (jid, name, is_group, last_message_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(jid) DO UPDATE SET "
        "name = COALESCE(excluded.name, wa_chats.name), "
        "is_group = excluded.is_group, "
        "last_message_at = MAX(COALESCE(excluded.last_message_at, 0), "
        "COALESCE(wa_chats.last_message_at, 0)), "
        "updated_at = excluded.updated_at",
        (jid, name, is_group, last_message_at, _utcnow()),
    )


def _upsert_message(store, message: dict[str, Any]) -> int | None:
    """Insert or update a message row; returns its rowid if newly inserted."""
    existing = store.conn.execute(
        "SELECT 1 FROM wa_messages WHERE id = ?", (message["id"],)
    ).fetchone()
    if existing:
        return None
    cursor = store.conn.execute(
        "INSERT INTO wa_messages "
        "(id, chat_jid, sender_jid, from_me, timestamp, text, type, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            message["id"],
            message.get("chat_jid"),
            message.get("sender_jid"),
            message.get("from_me"),
            message.get("timestamp"),
            message.get("text"),
            message.get("type"),
            _utcnow(),
        ),
    )
    return cursor.lastrowid


def _embed_and_store(store, vectors, llm: LLM, config: dict, pending: list[tuple[int, str]]) -> None:
    """Embed (rowid, text) pairs in batches; a failed batch is logged and skipped."""
    if not pending:
        return
    model = config["models"]["embed"]
    for start in range(0, len(pending), _EMBED_BATCH_SIZE):
        batch = pending[start : start + _EMBED_BATCH_SIZE]
        texts = [text for _rowid, text in batch]
        try:
            embeddings = llm.embed(texts, model=model)
        except Exception:  # noqa: BLE001 - embedding must never abort the sync
            # A whole-batch failure (e.g. a transient Ollama error, or a single
            # pathological input the model rejects even after truncation) must
            # not lose the other messages in the batch: retry each on its own
            # and skip only the ones that genuinely fail.
            embeddings = []
            for _rowid, text in batch:
                try:
                    embeddings.append(llm.embed([text], model=model)[0])
                except Exception:  # noqa: BLE001
                    embeddings.append(None)
            failures = sum(1 for e in embeddings if e is None)
            if failures:
                logger.warning(
                    "Embedding %d of %d WhatsApp message(s) failed; sync continues.",
                    failures,
                    len(batch),
                )
        for (rowid, text), embedding in zip(batch, embeddings, strict=True):
            if embedding is None:
                continue
            try:
                vectors.add("wa_message", rowid, text, embedding)
            except Exception:  # noqa: BLE001 - one bad vector must not abort the rest
                logger.warning("Storing embedding for wa_message rowid=%s failed.", rowid)


def _skip_chat(jid: str, is_group: int | None = None) -> bool:
    """Newsletters and status broadcasts are not synced; groups are (WA_SYNC_GROUPS=0 leaves them out)."""
    if os.environ.get("WA_SYNC_GROUPS") == "0" and (is_group or jid.endswith("@g.us")):
        return True
    return jid.endswith(("@newsletter", "@broadcast"))


def _embed_backlog(store, vectors, llm: LLM, config: dict) -> int:
    """Embed messages that were pulled without embedding (menu auto-pull) or that never got a vector."""
    rows = store.conn.execute(
        "SELECT m.rowid AS rid, m.text AS text FROM wa_messages m "
        "LEFT JOIN memory_items i ON i.kind = 'wa_message' AND i.ref_id = m.rowid "
        "WHERE i.id IS NULL AND m.text IS NOT NULL AND trim(m.text) != '' ORDER BY m.rowid"
    ).fetchall()
    pending = [(r["rid"], r["text"]) for r in rows if _is_embeddable(r["text"])]
    _embed_and_store(store, vectors, llm, config, pending)
    return len(pending)



def sync(store, vectors, llm: LLM, config: dict, bridge: Bridge, *, embed: bool = True) -> dict[str, int]:
    """Pull new contacts/chats/messages from the bridge into the local DB.

    Returns {"new_messages": int, "chats": int, "contacts": int} counts for
    this sync call. Safe to call repeatedly and to resume after a crash: the
    poll cursor is persisted after every page, and message ids are the
    primary key so re-fetching an already-ingested page is a no-op.
    """
    contacts_data = bridge.contacts().get("contacts", [])
    for contact in contacts_data:
        _upsert_contact(store, contact)

    chats_data = [c for c in bridge.chats().get("chats", []) if not _skip_chat(c["jid"], c.get("is_group"))]
    for chat in chats_data:
        _upsert_chat(
            store,
            chat["jid"],
            name=chat.get("name"),
            is_group=chat.get("is_group"),
            last_message_at=chat.get("last_message_at"),
        )
    store.conn.commit()

    cursor = _get_cursor(store)
    new_messages = 0

    while True:
        page = bridge.messages(since=cursor, limit=_MESSAGE_PAGE_LIMIT)
        messages = page.get("messages", [])
        next_cursor = page.get("next_cursor", cursor)

        if not messages:
            break

        pending_embeds: list[tuple[int, str]] = []
        for message in messages:
            if _skip_chat(message["chat_jid"]):
                continue
            rowid = _upsert_message(store, message)
            if rowid is not None:
                new_messages += 1
                _upsert_chat(
                    store,
                    message["chat_jid"],
                    last_message_at=message.get("timestamp"),
                )
                text = message.get("text")
                if _is_embeddable(text):
                    pending_embeds.append((rowid, text))

        store.conn.commit()
        made_progress = next_cursor != cursor
        cursor = next_cursor
        _set_state(store, "cursor", str(cursor))

        # Embed each page as it's ingested (not once at the very end): if the
        # process crashes partway through a long sync, only the in-flight
        # page's embeddings are at risk, not the whole sync's worth. Since
        # the cursor already advanced past this page, a message that never
        # got embedded here won't be retried by a later sync — acceptable,
        # since embedding failure is explicitly non-fatal per the ingest
        # contract (the message itself is never lost, only its embedding).
        if embed:
            _embed_and_store(store, vectors, llm, config, pending_embeds)

        # The cursor is a monotonic rowid; once it stops advancing the bridge
        # has nothing further to give us for this sync.
        if not made_progress:
            break

    if embed:
        _embed_backlog(store, vectors, llm, config)

    # Mirror the bridge's @lid<->phone map and fold duplicate @lid chats into
    # their real phone-number contact (best-effort; a bridge without the
    # endpoint or a network hiccup just skips it).
    try:
        from whatsapp.lidmerge import merge_lids, store_lid_map

        store_lid_map(store, bridge.lid_map().get("lid_map", []))
        merge_lids(store)
    except Exception:  # noqa: BLE001 - de-duplication must never break a sync
        logger.warning("lid merge skipped", exc_info=True)

    # Images (opt-in, whatsapp.download_images): copied after the messages, best effort like the lid merge.
    try:
        from whatsapp import media

        media.pull(store, bridge, config)
    except Exception:  # noqa: BLE001 - an image that cannot be fetched must never break a sync
        logger.warning("image pull skipped", exc_info=True)

    _set_state(store, "last_sync_at", _utcnow())

    return {
        "new_messages": new_messages,
        "chats": len(chats_data),
        "contacts": len(contacts_data),
    }
