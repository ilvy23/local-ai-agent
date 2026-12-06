"""Friction and repair episodes: descriptive, about the EXCHANGE, never a verdict on a person. Deterministic candidates (negative
affect, metric dips), the model confirms and describes them, repair is computed from timestamps."""
from __future__ import annotations

import re

from agent.wa_deep import enrich, metrics, prompts, verify
from agent.wa_deep.context import day_of
from agent.wa_deep.findings import chat_json, parse_findings
from agent.wa_deep.signals import lexicon

BANNED = re.compile(r"(?i)narzis|borderline|psychopath|soziopath|depressiv|depression|bipolar|toxi[sc]|manipulativ|gaslight|"
                    r"störung|disorder|pathologi|traumatis|abusive|missbrauch")
LABELS = re.compile(r"(?i)\b(ist|war|wirkt|is|seems)\s+(ein[e]?\s+)?(manipul|toxi|narziss|gaslight|abusiv|böse|evil)\w*")
GAP = 6 * 3600


def candidates(ctx, scores: dict[int, dict], ser: list[dict], *, thr: float = -0.5, group_gap: int = GAP) -> list[dict]:
    hot = set()
    for m in ctx.msgs:
        sc = scores.get(m.n)
        if m.is_text and sc and sc["polarity"] <= thr and not lexicon.is_jokey(m.text):
            hot.add(m.n)
    for i, w in enumerate(ser):                                   # metric dips: the window's longest silence marks a candidate
        z = w.get("z") or {}
        if (z.get("per_day") or 0) < -1.2 and (z.get("lat_other") or 0) > 1.0:
            ms = [m for m in ctx.msgs if w["start"] <= m.ts < w["end"]]
            gaps = [(b.ts - a.ts, b.n) for a, b in zip(ms, ms[1:])]
            if gaps:
                hot.add(max(gaps)[1])
    groups: list[list[int]] = []
    for n in sorted(hot):
        if groups and ctx.get(n).ts - ctx.get(groups[-1][-1]).ts <= group_gap:
            groups[-1].append(n)
        else:
            groups.append([n])
    return [{"first": g[0], "last": g[-1], "n": len(g)} for g in groups]


def repair(ctx, last_n: int) -> dict:
    """After the episode: who first wrote after a pause, how many hours later, and whether the tone was warmer (laughter / thanks / apology)."""
    ms = ctx.msgs
    i = ctx.index_of(last_n)
    if i is None or i + 1 >= len(ms):
        return {"status": "open", "note": "no later messages"}
    base = ms[i].ts
    for j in range(i + 1, len(ms)):
        m = ms[j]
        if m.ts - ms[j - 1].ts > 2 * 3600:
            warm = bool(lexicon.markers(m.text)["apology"] or lexicon.markers(m.text)["thanks"] or lexicon.markers(m.text)["laugh"])
            return {"status": "repaired" if warm else "resumed", "reached_out_first": "you" if m.from_me else "other", "after_hours": round((m.ts - base) / 3600, 1),
                    "msg_id": m.mid, "date": day_of(m.ts)}
    return {"status": "open"}


TASK = ("TASK: decide for each numbered candidate whether it is a real friction episode (tone dropped, replies slowed, an exchange turned sharp) "
        "or not. Describe the EXCHANGE neutrally; never judge or label a person. JSON: {\"episodes\": [{\"i\": 1, \"is_episode\": true, "
        "\"title\": \"neutral, about the exchange\", \"what_happened\": \"2 sentences\", \"trigger\": {\"msg_id\": \"m1\"}, \"confidence\": \"low|medium|high\", "
        "\"alternative\": \"another plausible reading\", \"evidence\": [{\"msg_id\": \"m1\", \"from\": \"..\", \"to\": \"..\"}]}]}")


def run(ctx, llm, cfg: dict, sig: dict, *, lang: str = "German", batch: int = 8) -> dict:
    cands = candidates(ctx, sig["scores"], sig["series"])
    out, dropped = [], 0
    for s in range(0, len(cands), batch):
        chunk = cands[s:s + batch]
        lines = []
        for k, c in enumerate(chunk, 1):
            lines.append(f"{k}.\n" + ctx.transcript(max(1, c["first"] - 8), c["last"] + 6))
        obj = chat_json(llm, [{"role": "system", "content": prompts.system(TASK, lang)}, {"role": "user", "content": "\n\n".join(lines)}])
        for e in (obj or {}).get("episodes", []) if isinstance(obj, dict) else []:
            try:
                c = chunk[int(e["i"]) - 1]
            except (KeyError, ValueError, IndexError, TypeError):
                continue
            if not e.get("is_episode"):
                continue
            title, what = str(e.get("title", "")), str(e.get("what_happened", ""))
            if BANNED.search(title + what) or LABELS.search(title + what):
                dropped += 1                                      # a person-level label: the episode is dropped, not rephrased
                continue
            fs, _ = parse_findings({"findings": [{"claim": title or "episode", "class": "interpretation", "alternative": e.get("alternative") or "other readings possible",
                                                 "evidence": e.get("evidence") or []}]})
            kept, _, _ = verify.verify_findings(ctx, fs, fuzzy_min=cfg["fuzzy_min"])
            if not kept:
                continue
            out.append({"title": title, "what_happened": what, "confidence": str(e.get("confidence", "low")), "alternative": str(e.get("alternative", "")),
                        "from": day_of(ctx.get(c["first"]).ts), "to": day_of(ctx.get(c["last"]).ts), "repair": repair(ctx, c["last"]),
                        "cards": [enrich.card(ctx, x, 4, 4) for x in kept[0].evidence]})
    return {"episodes": out, "candidates": len(cands), "dropped_labels": dropped, "label": "interpretation about exchanges, not people"}
