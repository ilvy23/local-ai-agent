"""`wa auto approve/discard`: only held/draft rows can be released or thrown away. Synthetic rows only."""
from __future__ import annotations

import contextlib
import sqlite3

import pytest
from typer.testing import CliRunner

from agent import wa_public


@pytest.fixture
def db(monkeypatch):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE wa_autoreply (id INTEGER PRIMARY KEY, contact_jid TEXT, draft TEXT, "
                 "status TEXT, reason TEXT, send_at INTEGER)")
    conn.executemany("INSERT INTO wa_autoreply (id, contact_jid, draft, status) VALUES (?,?,?,?)",
                     [(1, "a@s.whatsapp.net", "hi", "held"), (2, "a@s.whatsapp.net", "yo", "sent"),
                      (3, "a@s.whatsapp.net", "na", "draft")])

    class Store:
        pass
    store = Store()
    store.conn = conn
    monkeypatch.setattr(wa_public, "load_config", lambda: {})
    monkeypatch.setattr(wa_public, "open_store", lambda _c: contextlib.nullcontext(store))
    return conn


def run(*args):
    return CliRunner().invoke(wa_public.wa_app, ["auto", *args])


def test_approve_held_schedules_now_with_edited_text(db):
    assert run("approve", "1", "--text", "hallo").exit_code == 0
    r = db.execute("SELECT * FROM wa_autoreply WHERE id=1").fetchone()
    assert (r["status"], r["draft"], r["reason"]) == ("scheduled", "hallo", "approved by you") and r["send_at"]


def test_discard_draft(db):
    assert run("discard", "3").exit_code == 0
    assert db.execute("SELECT status FROM wa_autoreply WHERE id=3").fetchone()[0] == "cancelled"


def test_sent_rows_cannot_be_touched(db):
    assert run("approve", "2").exit_code == 1
    assert run("discard", "2").exit_code == 1
    assert db.execute("SELECT status FROM wa_autoreply WHERE id=2").fetchone()[0] == "sent"
