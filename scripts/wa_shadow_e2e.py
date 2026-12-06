"""Shadow test day, end to end, with the REAL local model and NO bridge at all.

Invented chat in a temp database, mode 'shadow': a few incoming messages, the "user" answers some himself, the cycle
drafts + simulates sends, then `wa auto report` judges everything. The report goes to a temp HOME, never the real one.

    .venv/bin/python scripts/wa_shadow_e2e.py
"""
from __future__ import annotations

import contextlib
import copy
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wa_autoreply_e2e import CHAT, JID, Store  # noqa: E402  (same invented chat + store)

from agent.llm import OllamaClient  # noqa: E402
from agent.wa_shared import load_config  # noqa: E402
from whatsapp import autoreply  # noqa: E402


def main() -> int:
    from typer.testing import CliRunner

    from agent import wa_public

    config = copy.deepcopy(load_config())
    config["whatsapp"]["auto_reply_contacts"] = ["Lena Test"]
    config["whatsapp"]["auto_reply"] = {"mode": "shadow", "speed": "instant", "daily_cap": 8}
    config["models"]["responder"] = "qwen4:35b-a3b-ud-q3"
    with tempfile.TemporaryDirectory() as d:
        store = Store(str(Path(d) / "shadow.db"))
        now = int(time.time())
        for i, (me, text) in enumerate(CHAT):
            store.msg(me, text, now - 7200 + i * 60)
        llm = OllamaClient()
        autoreply.handle_inbound(store, llm, config)  # first run: baseline only
        day = [("hast du heute abend zeit? kino um 8?", "klar, welcher film?"),
               ("lol hast du das video von tim gesehen 😂", "jaaa so dumm 😂"),
               ("kannst du mir 50 euro leihen bis freitag", None)]  # last: a newer message would supersede the held row
        for k, (theirs, mine) in enumerate(day):
            store.msg(0, theirs, now - 600 + k * 120)
            if mine:
                store.msg(1, mine, now - 590 + k * 120)  # the user answers himself before the cycle runs
            autoreply.handle_inbound(store, llm, config, log=print)
            autoreply.flush_due(store, config, None, log=print)
        rows = autoreply.shadow_rows(store, 0)
        print("statuses:", [(r["status"], r["reason"]) for r in rows])
        assert any(r["status"] == "held" for r in rows), "the money request must be held"
        assert sum(r["status"] == "shadow_sent" for r in rows) == 2

        home = Path(d) / "home"
        os.environ["HOME"] = str(home)  # the report file lands in the temp dir, never in the real ~/.config
        wa_public.load_config = lambda: config
        wa_public.open_store = lambda _c: contextlib.nullcontext(store)
        res = CliRunner().invoke(wa_public.wa_app, ["auto", "report"])
        print(res.output)
        assert res.exit_code == 0, res.exception
        report = next((home / ".config" / "agent" / "reports").glob("shadow-*.md")).read_text()
        print("----- report (invented chat) -----\n" + report)
    print("SHADOW E2E OK (no bridge existed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
