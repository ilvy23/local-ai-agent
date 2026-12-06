"""Synthetic contract for the demo page and the tests. No real data, deterministic."""
from __future__ import annotations

import random

TOPICS = [("music", "Music", "#56B4E9"), ("work", "Work and study", "#E69F00"), ("food", "Food", "#009E73"),
          ("plans", "Plans", "#CC79A7"), ("everyday", "Everyday life", "#F0E442"), ("film", "Films and series", "#D55E00")]
LINES = {
    "music": ["Have you heard the new album yet?", "That song has been on repeat for days", "We should go to a concert together again", "The guitar in that track is just beautiful"],
    "work": ["The deadline is tomorrow and I have nothing yet", "The seminar was pretty slow today", "At the office right now, I'll get back to you", "Passed the exam, finally"],
    "food": ["Shall we order pizza tonight?", "I'm making pasta this evening", "The cafe on the corner has new cakes", "Coffee?"],
    "plans": ["I'd have time at the weekend", "Shall we move the trip to Saturday?", "I can't make it after all, sorry", "Fine, see you Saturday then"],
    "everyday": ["Good morning", "Almost there", "Slept badly last night", "Good night, talk tomorrow"],
    "film": ["The series is better than expected", "We have to watch that film together", "The ending was a surprise", "Which episode are you on?"],
}
TOPIC_MOOD = {"music": 0.5, "work": -0.1, "food": 0.35, "plans": -0.2, "everyday": 0.1, "film": 0.3}
JOKE = "Pasta with pesto, you know the one"
MOODS = [(-0.8, "sad"), (-0.4, "low"), (0.0, "neutral"), (0.4, "friendly"), (0.8, "happy")]


def make_contract(n: int = 600, seed: int = 7) -> dict:
    rnd = random.Random(seed)
    t = 1_700_000_000
    msgs, by_topic = [], {}
    topic = TOPICS[0][0]
    prev = "contact"
    for i in range(n):
        phase = i / n
        # in the second half a pursue-withdraw loop builds up: "me" writes more, the contact answers later and later,
        # and my mood sinks with it - so the dynamics view of the demo has something real to find
        sender = "me" if rnd.random() < (0.5 if phase < 0.55 else 0.64) else "contact"
        t += int(rnd.expovariate(1 / 5000)) + 20
        if sender == "contact" and prev == "me" and phase > 0.55:
            t += int(rnd.expovariate(1 / (6000 + 60000 * (phase - 0.55))))
        if rnd.random() < 0.05:
            t += rnd.randint(8, 40) * 3600                                   # silent gaps
        if rnd.random() < 0.004:
            t += rnd.randint(90, 200) * 3600                                 # quiet phases of several days
        if rnd.random() < 0.12:
            topic = rnd.choice(TOPICS)[0]
        text = JOKE if rnd.random() < 0.025 else rnd.choice(LINES[topic])
        if rnd.random() < 0.15:
            text += " haha"
        drift = -0.35 * max(0.0, phase - 0.6) if topic == "plans" else 0.0             # plans turn sour late in the chat
        if sender == "me":
            drift -= 0.9 * max(0.0, phase - 0.55)
        score = max(-1.0, min(1.0, rnd.gauss(TOPIC_MOOD[topic] + drift, 0.35)))
        label = min(MOODS, key=lambda m: abs(m[0] - score))[1]
        if sender == "me" and phase > 0.55 and rnd.random() < 0.3:
            text += " ... are you there?"
        msgs.append({"id": f"s{i}", "ts": t, "sender": sender, "text": text, "len": len(text),
                     "mood": {"label": label, "score": round(score, 2)}, "topic": topic, "flags": ["question"] if text.endswith("?") else []})
        prev = sender
        by_topic.setdefault(topic, []).append(i)
    edges = []
    for lst in by_topic.values():
        for a, b in zip(lst[::7], lst[7::7]):
            edges.append({"from": msgs[a]["id"], "to": msgs[b]["id"], "kind": "topic"})
    for k in range(0, max(0, n - 60), max(1, n // 25)):
        edges.append({"from": msgs[k]["id"], "to": msgs[k + rnd.randint(20, 59)]["id"], "kind": rnd.choice(["callback", "callback", "song", "reply"])})
    for k in range(0, max(0, n - 200), max(1, n // 60)):                       # callbacks: a late message picks up an early one, often across topics
        j = k + rnd.randint(80, 199)
        edges.append({"from": msgs[k]["id"], "to": msgs[j]["id"], "kind": "callback", "why": f"picks up \"{msgs[k]['text'][:30]}\" again"})
        if rnd.random() < 0.5:
            edges.append({"from": msgs[rnd.randint(0, k)]["id"], "to": msgs[j]["id"], "kind": "callback", "why": "another echo of the same moment"})
    jokes = [i for i, m in enumerate(msgs) if m["text"] == JOKE]
    for a, b in zip(jokes, jokes[1:]):
        edges.append({"from": msgs[a]["id"], "to": msgs[b]["id"], "kind": "joke", "why": "inside joke: " + JOKE})

    def ev(i, phrase):
        text = msgs[i]["text"]
        s = text.find(phrase)
        return {"msg_id": msgs[i]["id"], "phrase": phrase, "start": s, "end": s + len(phrase)}

    def pick(w):
        return [i for i, m in enumerate(msgs) if w in m["text"]] or [0]

    findings = [
        {"id": "f1", "title": "Music is a shared topic", "claim": "Over the whole period the conversation keeps coming back to music.", "confidence": "medium",
         "evidence": [ev(i, "song" if "song" in msgs[i]["text"] else "album") for i in (pick("song")[:2] + pick("album")[:1])], "counter_evidence": [ev(pick("pizza")[0], "pizza")]},
        {"id": "f2", "title": "Plans get moved now and then", "claim": "Several meetings are cancelled or moved.", "confidence": "low",
         "evidence": [ev(i, "sorry") for i in pick("sorry")[:2]], "counter_evidence": []},
        {"id": "f3", "title": "One side starts to pursue, the other to withdraw", "claim": "In the later months one person writes more and checks in, while the replies come later.",
         "confidence": "medium", "cls": "interpretation", "alternative": "The contact may simply have had a busier phase.",
         "evidence": [ev(i, "are you there?") for i in pick("are you there?")[:3]], "counter_evidence": []},
    ]
    bands = ["The Wanderers", "Night Shift", "Blue Hour"]
    taste = [{"label": b, "msg_ids": [msgs[i]["id"] for i in (pick("song") + pick("album") + pick("concert"))[j::3][:18]]} for j, b in enumerate(bands)]
    images = []
    for k in range(3, n, max(7, n // 40)):                                    # a few photos "looked at" by a model
        topic = msgs[k]["topic"]
        desc, kind = IMAGES.get(topic, IMAGES["everyday"])
        msgs[k]["text"] = "[image] " + msgs[k]["text"]
        images.append({"msg_id": msgs[k]["id"], "description": desc, "kind": kind, "text": "", "model": "demo-vision",
                       "viewed_at": "2026-11-27T12:00", "thumb": _thumb(topic, k)})
    return {"taste": taste, "meta": {"contact_label": "Demo contact", "generated_at": "2026-11-27T12:00", "model": "synthetisch"},
            "messages": msgs, "edges": edges, "topics": [{"id": a, "label": b, "color": c} for a, b, c in TOPICS], "findings": findings,
            "images": images}


IMAGES = {"music": ("A concert stage with spotlights and a crowd seen from behind.", "photo"),
          "work": ("A desk with a laptop, a notepad and a cup of coffee.", "photo"),
          "food": ("A plate of pasta with green pesto on a wooden table.", "photo"),
          "plans": ("Screenshot of a train connection for Saturday morning.", "screenshot"),
          "everyday": ("A window view of a rainy street in the evening.", "photo"),
          "film": ("A television in a dark living room showing the end credits.", "photo")}


def _thumb(topic: str, k: int) -> str:
    """A small generated picture (no real photo), tinted by topic, so the demo can show images."""
    import base64

    col = dict((a, c) for a, _, c in TOPICS).get(topic, "#888888")
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240"><rect width="240" height="240" fill="#1b1b1b"/>'
           f'<circle cx="{60 + k % 120}" cy="80" r="46" fill="{col}" opacity=".85"/><rect x="0" y="150" width="240" height="90" fill="#2c2c2c"/>'
           f'<rect x="{20 + k % 90}" y="120" width="110" height="70" rx="8" fill="#d8d8d8" opacity=".55"/></svg>')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()
