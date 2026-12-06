"""Synthetic contract for the demo page and the tests. No real data, deterministic."""
from __future__ import annotations

import random

TOPICS = [("musik", "Musik", "#7cc4ff"), ("uni", "Uni und Arbeit", "#ffb86b"), ("essen", "Essen", "#6fd6a3"),
          ("plaene", "Pläne", "#c79bff"), ("alltag", "Alltag", "#f0e07a"), ("film", "Filme und Serien", "#ff7b8a")]
LINES = {
    "musik": ["Hast du das neue Album schon gehört?", "Der Song läuft bei mir seit Tagen in Dauerschleife", "Wir müssen mal wieder zusammen auf ein Konzert", "Die Gitarre in dem Lied ist einfach schön"],
    "uni": ["Die Abgabe ist morgen und ich habe noch nichts", "Das Seminar war heute ziemlich zäh", "Ich bin gerade im Büro, melde mich später", "Prüfung bestanden, endlich"],
    "essen": ["Wollen wir heute Pizza bestellen?", "Ich koche heute Abend Nudeln", "Das Café an der Ecke hat neue Kuchen", "Kaffee?"],
    "plaene": ["Am Wochenende hätte ich Zeit", "Sollen wir den Ausflug auf Samstag legen?", "Ich schaffe es leider doch nicht, tut mir leid", "Passt, dann bis Samstag"],
    "alltag": ["Guten Morgen", "Bin gleich da", "Schlecht geschlafen heute", "Gute Nacht, bis morgen"],
    "film": ["Die Serie ist besser als erwartet", "Den Film müssen wir zusammen sehen", "Das Ende war überraschend", "Welche Folge bist du?"],
}
TOPIC_MOOD = {"musik": 0.5, "uni": -0.1, "essen": 0.35, "plaene": -0.2, "alltag": 0.1, "film": 0.3}
JOKE = "Nudeln mit Pesto, du weißt schon"
MOODS = [(-0.8, "traurig"), (-0.4, "gedrückt"), (0.0, "neutral"), (0.4, "freundlich"), (0.8, "froh")]


def make_contract(n: int = 600, seed: int = 7) -> dict:
    rnd = random.Random(seed)
    t = 1_700_000_000
    msgs, by_topic = [], {}
    topic = TOPICS[0][0]
    for i in range(n):
        t += int(rnd.expovariate(1 / 5000)) + 20
        if rnd.random() < 0.05:
            t += rnd.randint(8, 40) * 3600                                   # silent gaps
        if rnd.random() < 0.004:
            t += rnd.randint(90, 200) * 3600                                 # quiet phases of several days
        if rnd.random() < 0.12:
            topic = rnd.choice(TOPICS)[0]
        text = JOKE if rnd.random() < 0.025 else rnd.choice(LINES[topic])
        if rnd.random() < 0.15:
            text += " haha"
        drift = -0.35 * max(0.0, i / n - 0.6) if topic == "plaene" else 0.0           # plans turn sour late in the chat
        score = max(-1.0, min(1.0, rnd.gauss(TOPIC_MOOD[topic] + drift, 0.35)))
        label = min(MOODS, key=lambda m: abs(m[0] - score))[1]
        msgs.append({"id": f"s{i}", "ts": t, "sender": "me" if rnd.random() < 0.5 else "contact", "text": text, "len": len(text),
                     "mood": {"label": label, "score": round(score, 2)}, "topic": topic, "flags": ["frage"] if text.endswith("?") else []})
        by_topic.setdefault(topic, []).append(i)
    edges = []
    for lst in by_topic.values():
        for a, b in zip(lst[::7], lst[7::7]):
            edges.append({"from": msgs[a]["id"], "to": msgs[b]["id"], "kind": "topic"})
    for k in range(0, max(0, n - 60), max(1, n // 25)):
        edges.append({"from": msgs[k]["id"], "to": msgs[k + rnd.randint(20, 59)]["id"], "kind": rnd.choice(["callback", "callback", "song", "reply"])})
    for k in range(0, max(0, n - 200), max(1, n // 60)):                       # callbacks: a late message picks up an early one, often across topics
        j = k + rnd.randint(80, 199)
        edges.append({"from": msgs[k]["id"], "to": msgs[j]["id"], "kind": "callback", "why": f"greift „{msgs[k]['text'][:30]}“ wieder auf"})
        if rnd.random() < 0.5:
            edges.append({"from": msgs[rnd.randint(0, k)]["id"], "to": msgs[j]["id"], "kind": "callback", "why": "weiteres Echo derselben Stelle"})
    jokes = [i for i, m in enumerate(msgs) if m["text"] == JOKE]
    for a, b in zip(jokes, jokes[1:]):
        edges.append({"from": msgs[a]["id"], "to": msgs[b]["id"], "kind": "joke", "why": "Insider-Witz: " + JOKE})

    def ev(i, phrase):
        text = msgs[i]["text"]
        s = text.find(phrase)
        return {"msg_id": msgs[i]["id"], "phrase": phrase, "start": s, "end": s + len(phrase)}

    def pick(w):
        return [i for i, m in enumerate(msgs) if w in m["text"]] or [0]

    findings = [
        {"id": "f1", "title": "Musik ist ein gemeinsames Thema", "claim": "Über den gesamten Zeitraum kommt das Gespräch immer wieder auf Musik zurück.", "confidence": "medium",
         "evidence": [ev(i, "Song" if "Song" in msgs[i]["text"] else "Album") for i in (pick("Song")[:2] + pick("Album")[:1])], "counter_evidence": [ev(pick("Pizza")[0], "Pizza")]},
        {"id": "f2", "title": "Pläne werden manchmal verschoben", "claim": "Mehrere Verabredungen werden abgesagt oder verlegt.", "confidence": "low",
         "evidence": [ev(i, "leider") for i in pick("leider")[:2]], "counter_evidence": []},
    ]
    bands = ["Die Wanderer", "Nachtschicht", "Blaue Stunde"]
    taste = [{"label": b, "msg_ids": [msgs[i]["id"] for i in (pick("Song") + pick("Album") + pick("Konzert"))[j::3][:18]]} for j, b in enumerate(bands)]
    return {"taste": taste, "meta": {"contact_label": "Demo-Kontakt", "generated_at": "2026-11-27T12:00", "model": "synthetisch"},
            "messages": msgs, "edges": edges, "topics": [{"id": a, "label": b, "color": c} for a, b, c in TOPICS], "findings": findings}
