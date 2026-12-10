"""Simulated replies for one contact: random plans notes, plausible incoming messages, real draft pipeline, judged.

Never sends anything: it calls the drafting function directly, no bridge involved. The real daily note in the database is
not touched (get_note is replaced for the run). Output: one JSON line per case (note, incoming, draft, checks, judge).

    python scripts/wa_reply_sim.py CONTACT --n 100 --seed 1 --out results.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ACTS_DE = ["kino", "training", "arbeit", "zahnarzt", "vorlesung", "essen bei oma", "konzert", "fußball", "date", "lernen für die prüfung",
           "friseur", "zocken mit den jungs", "familienessen", "probe mit der band"]
ACTS_EN = ["cinema", "gym", "work", "dentist", "lecture", "dinner at grandma's", "concert", "football", "date", "studying for the exam"]
QUESTIONS = [
    "hey kannst du heute um {t} raus?", "bock heute {dp} was zu machen?", "was machst du heute abend?", "hast du heute zeit?",
    "bist du heute um {t} zuhause?", "kommst du um {t} mit in die stadt?", "wollen wir heute {dp} zocken?", "wann bist du heute frei?",
    "gehst du heute noch raus?", "lust auf döner um {t}?", "bist du später online?", "können wir heute {dp} telefonieren?",
    "was hast du heute noch vor?", "treffen wir uns um {t} am bahnhof?", "bock auf kino heute abend?", "hast du heute {dp} was vor?",
    "kannst du mich um {t} abholen?", "bist du gerade beschäftigt?", "wie siehts heute bei dir aus?", "heute noch chillen?",
    "wie gehts dir eigentlich", "hast du das neue album schon gehört", "alter hast du das video gesehen 😂", "gute nacht 😴",
    "warum antwortest du nicht", "danke nochmal für gestern", "was geht", "ich bin so müde heute man",
]
DAYPARTS = ["nachmittag", "abend", "mittag", "später", "nach der arbeit"]


def clock(rnd: random.Random, english: bool) -> tuple[int, int, str]:
    h = rnd.choice([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21])
    m = rnd.choice([0, 0, 0, 30, 15])
    if english:
        hh = h - 12 if h > 12 else h
        return h, m, f"{hh}{':%02d' % m if m else ''}{'pm' if h >= 12 else 'am'}"
    return h, m, rnd.choice([f"{h}{':%02d' % m if m else ''} uhr", f"{h}:{m:02d}", f"um {h}" + (f":{m:02d}" if m else "")])


def random_note(rnd: random.Random, lang: str = "mix") -> str:
    if rnd.random() < 0.15:
        return ""
    english = lang == "en" or (lang == "mix" and rnd.random() < 0.3)
    acts = ACTS_EN if english else ACTS_DE
    lines = []
    for _ in range(rnd.choice([1, 1, 2, 2, 3])):
        _h, _m, t = clock(rnd, english)
        a = rnd.choice(acts)
        lines.append(rnd.choice([f"{a} {t}", f"{t} {a}", f"today {a} at {t}" if english else f"heute {t} {a}"]))
    return "\n".join(f"- {line}" for line in lines)


def question(rnd: random.Random) -> str:
    q = rnd.choice(QUESTIONS)
    return q.format(t=rnd.choice(["15", "16 uhr", "18", "19:30", "20 uhr", "21", "halb 8", "8"]), dp=rnd.choice(DAYPARTS))


JUDGE = (
    "You check a WhatsApp reply drafted for a young German user to a close friend. You get the user's plans note for today "
    "(the ONLY source for availability), the friend's message, and the reply. Answer ONLY JSON: "
    '{"plan_ok": true/false (the reply never contradicts the note: not free when the note says busy at that time, no time or activity '
    'that is not in the note; with an empty note it gives no concrete time or yes/no about today; a relaxed, hedged yes '
    '("müsste gehen", "eig schon") for a time the note does not touch is FINE, a firm promise or a yes shortly after a planned '
    'activity started is not), '
    '"invents": true/false (invents availability, plans, promises, questions or facts that are not in the note or the message), '
    '"natural": 1-5 (natural colloquial German texting between friends; odd wording like "hab um 8 kino" instead of "bin um 8 im kino", '
    'English words or stiff phrasing lower it), "fits": 1-5 (answers what was asked, right length and tone), '
    '"issue": "short: what is wrong, or empty"}'
)


def checks(draft: str) -> list[str]:
    bad = []
    if re.search(r"\*\*|\[\d+\]|^#|^- ", draft, re.M):
        bad.append("markup")
    if re.search(r"\b(cinema|work|dentist|lecture|today|gym|tonight)\b", draft, re.I):
        bad.append("english-word")
    if len(draft) > 220:
        bad.append("long")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("contact")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note-lang", choices=("mix", "de", "en"), default="mix", help="language of the random plans notes")
    a = ap.parse_args()

    from agent.config import load_config
    from agent.llm import OllamaClient
    from agent.wa_shared import _PLUGIN_DIR, open_store
    sys.path.insert(0, _PLUGIN_DIR)
    import whatsapp.daily_note as dn
    from whatsapp import llm_util as U
    from whatsapp import vibe as V
    from whatsapp.responder import draft_reply
    from whatsapp.tools import resolve_contact

    cfg, llm, rnd = load_config(), OllamaClient(), random.Random(a.seed)
    out = Path(a.out)
    done = sum(1 for _ in out.open()) if out.exists() else 0
    current = {"note": ""}
    dn.get_note = lambda *_a, **_k: current["note"] or None          # the run's note; the database is never written
    with open_store(cfg) as store:
        res = resolve_contact(store, a.contact)
        if not res.jid:
            print("contact not found", file=sys.stderr)
            return 1
        cases = [(random_note(rnd, a.note_lang), question(rnd)) for _ in range(a.n)]
        for i, (note, incoming) in enumerate(cases[done:], done + 1):
            current["note"] = note
            t0 = time.time()
            vibe = V.read_vibe(store, llm, cfg, res.jid, incoming) or {}
            draft = draft_reply(store, llm, cfg, res.jid, incoming=incoming, vibe=vibe) or ""
            took = time.time() - t0
            verdict = {}
            try:
                raw = U.ask(llm, cfg, JUDGE, f"Plans note:\n{note or '(empty)'}\n\nFriend: {incoming}\n\nReply: {draft}",
                            model=cfg["models"].get("responder"), max_tokens=400, temperature=0.0)
                verdict = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
            except Exception as exc:  # noqa: BLE001 - a judge hiccup only loses the score of this case
                verdict = {"error": str(exc)[:120]}
            row = {"i": i, "note": note, "incoming": incoming, "draft": draft, "checks": checks(draft), "judge": verdict, "s": round(took)}
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{i}/{a.n} {took:.0f}s plan_ok={verdict.get('plan_ok')} natural={verdict.get('natural')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
