"""End-to-end dry run of WhatsApp auto-reply with the REAL drafting model and a FAKE bridge.

Nothing can reach WhatsApp: the database is a temp file with an invented chat, and the "bridge" is an object that
only records what would have been sent. Run from the repo root:

    .venv/bin/python scripts/wa_autoreply_e2e.py
"""
from __future__ import annotations

import copy
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".config" / "agent" / "plugins"))

from agent.llm import OllamaClient  # noqa: E402
from agent.wa_shared import load_config  # noqa: E402
from whatsapp import autoreply  # noqa: E402
from whatsapp.schema import ensure_schema  # noqa: E402

JID = "4900000000000@s.whatsapp.net"   # invented number, never a real contact
CHAT = [  # (from_me, text) - an invented, harmless chat
    (0, "na wie wars beim zahnarzt"), (1, "ging klar, nix gebohrt haha"), (0, "glück gehabt 😄"),
    (1, "jo zum glück"), (0, "was machst du am wochenende"), (1, "eig nix, bisschen zocken vllt"),
    (0, "schon wieder cyberpunk?"), (1, "ja der neue mod ist krass"), (0, "du nerd"), (1, "selber"),
    (0, "hast du das mit tim gehört"), (1, "ne was denn"), (0, "der hat sich nen hund geholt"),
    (1, "nice welche rasse"), (0, "irgendein mischling, voll süß"), (1, "muss ich sehen"),
    (0, "kommst du morgen zur uni"), (1, "ja erst ab 10"), (0, "ok dann mensa?"), (1, "safe"),
]


class FakeBridge:
    def __init__(self):
        self.sent: list[tuple[str, str]] = []

    def send(self, jid: str, text: str) -> dict:
        self.sent.append((jid, text))
        return {"ok": True}


class Store:
    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        ensure_schema(self.conn)
        self.conn.execute("INSERT INTO wa_chats (jid, name, is_group) VALUES (?, 'Lena Test', 0)", (JID,))
        self.conn.execute("INSERT OR IGNORE INTO wa_contacts (jid, name) VALUES (?, 'Lena Test')", (JID,))
        self.n = 0

    def get_active_facts(self):  # the real store also holds memory facts; the dry run has none
        return []

    def msg(self, me: int, text: str, ts: int) -> None:
        self.n += 1
        self.conn.execute(
            "INSERT INTO wa_messages (id, chat_jid, sender_jid, from_me, text, timestamp, type) VALUES (?,?,?,?,?,?,'text')",
            (f"m{self.n}", JID, "me" if me else JID, me, text, ts))
        self.conn.commit()


def main() -> int:
    config = copy.deepcopy(load_config())
    config["whatsapp"]["auto_reply_contacts"] = ["Lena Test"]
    config["whatsapp"]["auto_reply"] = {"mode": "auto", "speed": "instant", "daily_cap": 8}
    config["models"]["responder"] = "qwen4:35b-a3b-ud-q3"
    with tempfile.TemporaryDirectory() as d:
        store = Store(str(Path(d) / "e2e.db"))
        now = int(time.time())
        for i, (me, text) in enumerate(CHAT):
            store.msg(me, text, now - 3600 + i * 60)
        llm, bridge = OllamaClient(), FakeBridge()
        assert autoreply.handle_inbound(store, llm, config) == 0, "first run must only set the baseline"
        store.msg(0, "hast du heute abend zeit? kino um 8?", now)
        t0 = time.time()
        queued = autoreply.handle_inbound(store, llm, config, log=print)
        sent = autoreply.flush_due(store, config, bridge, log=print)
        print(f"queued={queued} sent={sent} in {time.time() - t0:.0f}s")
        print("FAKE bridge got:", bridge.sent)
        rows = [dict(r) for r in store.conn.execute("SELECT status, reason, draft FROM wa_autoreply")]
        print("rows:", rows)
        assert queued == 1 and sent == 1 and len(bridge.sent) == 1 and bridge.sent[0][0] == JID
        assert autoreply.flush_due(store, config, bridge) == 0 and len(bridge.sent) == 1, "no second send"
    print("E2E OK (nothing left this machine)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
