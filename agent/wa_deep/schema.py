"""Tables owned by the deep engine (the plugin's own schema is untouched). Idempotent and versioned."""
from __future__ import annotations

SCHEMA_VERSION = 1

_DDL = """
CREATE TABLE IF NOT EXISTS wa_deep_cache(
  chat_jid TEXT, kind TEXT, params_hash TEXT, last_msg_id TEXT, n_msgs INTEGER, content_hash TEXT,
  model TEXT, prompt_version INTEGER, think TEXT, payload TEXT, created_at TEXT, took_s REAL,
  tokens_in INTEGER, tokens_out INTEGER, PRIMARY KEY(chat_jid, kind, params_hash));
CREATE TABLE IF NOT EXISTS wa_deep_msgmap(chat_jid TEXT, n INTEGER, msg_id TEXT, PRIMARY KEY(chat_jid, n));
CREATE TABLE IF NOT EXISTS wa_deep_emb(msg_id TEXT PRIMARY KEY, model TEXT, dim INTEGER, vec BLOB);
CREATE TABLE IF NOT EXISTS wa_deep_meta(k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS wa_deep_signals(msg_id TEXT, signal TEXT, version TEXT, value TEXT, PRIMARY KEY(msg_id, signal, version));
CREATE TABLE IF NOT EXISTS wa_deep_research(entity TEXT, kind TEXT, claim TEXT, source_url TEXT, excerpt TEXT, fetched_at TEXT, PRIMARY KEY(entity, kind, claim));
CREATE TABLE IF NOT EXISTS wa_deep_jobs(id TEXT PRIMARY KEY, kind TEXT, chat_jid TEXT, status TEXT, progress REAL, started_at TEXT, ended_at TEXT, error TEXT, report_path TEXT);
CREATE TABLE IF NOT EXISTS wa_deep_people(jid TEXT PRIMARY KEY, pronouns TEXT);
"""

TABLES = ("wa_deep_cache", "wa_deep_msgmap", "wa_deep_emb", "wa_deep_meta", "wa_deep_signals",
          "wa_deep_research", "wa_deep_jobs", "wa_deep_people")


def ensure(conn) -> None:
    conn.executescript(_DDL)
    conn.execute("INSERT OR IGNORE INTO wa_deep_meta(k, v) VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
    conn.commit()
