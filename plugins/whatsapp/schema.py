"""The WhatsApp tables.

They live here, not in the agent's core schema: the agent knows nothing
about WhatsApp, and a plugin that needs storage should bring it. Created on
the shared connection when the plugin registers; CREATE TABLE IF NOT EXISTS
throughout, so it is safe every run.
"""

from __future__ import annotations

import sqlite3

WA_SCHEMA = """
CREATE TABLE IF NOT EXISTS wa_contacts (
    jid TEXT PRIMARY KEY,
    name TEXT,
    is_group INTEGER,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS wa_chats (
    jid TEXT PRIMARY KEY,
    name TEXT,
    is_group INTEGER,
    last_message_at INTEGER,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS wa_messages (
    id TEXT PRIMARY KEY,
    chat_jid TEXT,
    sender_jid TEXT,
    from_me INTEGER,
    timestamp INTEGER,
    text TEXT,
    type TEXT,
    created_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_wa_messages_chat_timestamp ON wa_messages(chat_jid, timestamp);

CREATE TABLE IF NOT EXISTS wa_sync_state (
    k TEXT PRIMARY KEY,
    v TEXT
);
CREATE TABLE IF NOT EXISTS wa_chat_summaries (
    chat_jid TEXT PRIMARY KEY,
    summary TEXT,
    covered_through INTEGER,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS wa_profiles (
    contact_jid TEXT PRIMARY KEY,
    profile TEXT,
    based_on_count INTEGER,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS wa_unrestricted_profiles (
    contact_jid TEXT PRIMARY KEY,
    profile TEXT,
    based_on_count INTEGER,
    effort TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS wa_lid_map (
    lid TEXT PRIMARY KEY,
    pn TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS wa_speech_profiles (
    contact_jid TEXT PRIMARY KEY,
    profile TEXT,
    based_on_count INTEGER,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS wa_daily_note (
    date TEXT PRIMARY KEY,
    note TEXT,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS wa_autoreply (
    id INTEGER PRIMARY KEY,
    contact_jid TEXT NOT NULL,
    incoming_id TEXT,
    incoming_text TEXT,
    draft TEXT,
    status TEXT NOT NULL,          -- draft | held | scheduled | sending | sent | shadow | shadow_sent | expired | failed | skipped | cancelled
    reason TEXT,
    send_at INTEGER,               -- unix time to send (scheduled)
    attempts INTEGER DEFAULT 0,    -- failed bridge attempts; after 3 the row is 'failed'
    created_at TEXT NOT NULL,
    sent_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_autoreply_status ON wa_autoreply(status);
CREATE TABLE IF NOT EXISTS wa_persona_clones (
    name TEXT PRIMARY KEY,
    contact_jid TEXT NOT NULL,
    model_path TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- User-defined nicknames for contacts that never got a real name synced
-- (most contacts: naming only happens once the OTHER person sends a
-- message with a push-name attached, and many never do). Checked by
-- resolve_contact() before its usual fuzzy name matching, so "Alex" can
-- resolve even though the phone number itself was never labeled.
CREATE TABLE IF NOT EXISTS wa_aliases (
    alias TEXT PRIMARY KEY,
    jid TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- Images of 1:1 chats (opt-in: whatsapp.download_images), copied from the bridge into a private folder.
CREATE TABLE IF NOT EXISTS wa_media (
    msg_id TEXT PRIMARY KEY,
    chat_jid TEXT NOT NULL,
    path TEXT NOT NULL,
    thumb_path TEXT NOT NULL,
    mime TEXT,
    bytes INTEGER,
    saved_at TEXT NOT NULL
);

-- What a vision model saw in an image. Only images with a row here count as "looked at": the analysis and the
-- explorer use nothing else, so an image no model has seen never shows up as if it had been understood.
CREATE TABLE IF NOT EXISTS wa_media_vision (
    msg_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    description TEXT NOT NULL,
    kind TEXT,
    text_in_image TEXT,
    viewed_at TEXT NOT NULL
);
"""


def _add_column_if_missing(conn: sqlite3.Connection, table: str, col_ddl: str) -> None:
    """ALTER TABLE ... ADD COLUMN, but only when the column is not already there -
    CREATE TABLE IF NOT EXISTS won't touch an existing table, so new columns need this.
    col_ddl is a full "<name> <type> <default>" clause, e.g. 'attempts INTEGER DEFAULT 0'."""
    name = col_ddl.split()[0]
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if name not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_ddl}")


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the WhatsApp tables if they are not there yet, and migrate old ones."""
    conn.executescript(WA_SCHEMA)
    _add_column_if_missing(conn, "wa_autoreply", "attempts INTEGER DEFAULT 0")
    conn.commit()
