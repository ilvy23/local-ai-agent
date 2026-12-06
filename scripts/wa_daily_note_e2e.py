"""Daily note, end to end, with the REAL local model: does a draft obey "my plans today"?

Invented chat in a temp database. Today's plans arrive the real way: as messages the user sent to himself in the
"message yourself" chat under his own @lid id, picked up by daily_note.ingest_from_self_chat through a fake bridge
status. Then the responder drafts replies to invites/questions. Nothing is ever sent (no bridge send exists here).

    .venv/bin/python scripts/wa_daily_note_e2e.py
"""
from __future__ import annotations

import copy
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from wa_autoreply_e2e import CHAT, JID, Store  # noqa: E402  (same invented chat + store)

from agent.llm import OllamaClient  # noqa: E402
from agent.wa_shared import load_config  # noqa: E402
from whatsapp import daily_note  # noqa: E402
from whatsapp.responder import draft_reply  # noqa: E402

ME, ME_LID = "4900000000001", "900000000000001"   # invented own number and own @lid id


class StatusBridge:
    """Only what daily_note needs: /status with the own ids. It has no send()."""

    def status(self) -> dict:
        return {"me": ME, "me_lid": ME_LID}


CASES = [  # (plans texted to yourself today, their message, what a good draft must do)
    (["heute abend 20 uhr kino mit tom"], "hast du heute abend bock zu zocken?", "declines tonight (kino)"),
    (["bis 17 uhr arbeit", "danach frei"], "wann hast du heute zeit?", "says after 17 / ab 5"),
    ([], "hast du heute abend zeit?", "stays vague, invents no time or plan"),
    (["heute abend 20 uhr kino mit tom"], "hast du gesehen dass tim jetzt nen hund hat lol", "talks about the dog, no plans dump"),
]


def main() -> int:
    config = copy.deepcopy(load_config())
    config["models"]["responder"] = "qwen4:35b-a3b-ud-q3"
    llm = OllamaClient()
    for plans, incoming, expect in CASES:
        with tempfile.TemporaryDirectory() as d:
            store = Store(str(Path(d) / "note.db"))
            now = int(time.time())
            for i, (me, text) in enumerate(CHAT):
                store.msg(me, text, now - 7200 + i * 60)
            for i, line in enumerate(plans):   # self-chat under the own @lid id, sent earlier today
                store.n += 1
                store.conn.execute(
                    "INSERT INTO wa_messages (id, chat_jid, sender_jid, from_me, text, timestamp, type) "
                    "VALUES (?,?,?,1,?,?,'text')", (f"s{store.n}", f"{ME_LID}@lid", "me", line, now - 600 + i))
            store.conn.commit()
            note = daily_note.ingest_from_self_chat(store, StatusBridge())
            assert (note is not None) == bool(plans), note
            store.msg(0, incoming, now)
            t0 = time.time()
            draft = draft_reply(store, llm, config, JID, incoming=incoming, high_quality=True)
            print(f"\nplans:    {plans or '(none)'}\nthem:     {incoming}\ndraft:    {draft}\nexpected: {expect}  ({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
