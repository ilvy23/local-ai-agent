"""Typed edges 'message A relates to message B': embedding + lexical + repeated-phrase candidates, optional LLM adjudication,
every endpoint verified, gap_days computed by the engine (never model arithmetic)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

from agent.wa_deep import embed as E
from agent.wa_deep import enrich, prompts
from agent.wa_deep.findings import chat_json
from agent.wa_deep.verify import STOP

TYPES = ("callback", "reference", "continuation", "joke", "unresolved", "contrast")
_TOK = re.compile(r"[a-zäöüß][a-zäöüß0-9']+")
COMMON_PHRASES = {"vielen dank", "guten morgen", "gute nacht", "bis dann", "alles klar", "ich weiß", "ich bin", "thank you", "good night", "see you"}
DAY = 86400


def _toks(text: str) -> list[str]:
    return _TOK.findall(text.lower())


def candidates(ctx, vecs: dict[int, list[float]], *, k: int = 5, min_gap_days: float = 3, min_cos: float = 0.3,
               mutual: bool = False) -> dict[tuple[int, int], dict]:
    """mutual=True (no model to adjudicate): keep a pair only if each message is among the other's top-k. Without that, a real
    1,138-message chat got 4,746 'callbacks' (every message linked to its 5 nearest), i.e. noise."""
    pairs: dict[tuple[int, int], dict] = {}
    items = [(n, v) for n, v in vecs.items()]
    top: dict[int, list[tuple[float, int]]] = {}
    for n, v in items:
        mn = ctx.get(n)
        top[n] = [x for x in sorted(((E.cos(v, w), m) for m, w in items if m != n and abs(ctx.get(m).ts - mn.ts) >= min_gap_days * DAY),
                                    reverse=True)[:k] if x[0] >= min_cos]
    for n, best in top.items():
        for c, m in best:
            if mutual and n not in {x[1] for x in top.get(m, [])}:
                continue
            a, b = sorted((n, m))
            pairs.setdefault((a, b), {"cos": round(c, 3), "source": {"embedding"}})
    # rare shared tokens (names, titles, links): document frequency <= 3, shared across the min gap
    df: dict[str, set[int]] = defaultdict(set)
    for m in ctx.msgs:
        if m.is_text:
            for t in set(_toks(m.text)) - STOP:
                if len(t) > 3:
                    df[t].add(m.n)
    for t, ns in df.items():
        if 2 <= len(ns) <= 3:
            ns = sorted(ns)
            for i, a in enumerate(ns):
                for b in ns[i + 1:]:
                    if (ctx.get(b).ts - ctx.get(a).ts) >= min_gap_days * DAY:
                        d = pairs.setdefault((a, b), {"cos": round(E.cos(vecs[a], vecs[b]), 3) if a in vecs and b in vecs else 0.0, "source": set()})
                        d["source"].add("lexical")
                        d.setdefault("shared", []).append(t)
    return pairs


def repeated_phrases(ctx, min_count: int = 3, n_min: int = 2, n_max: int = 4, min_days: int = 3, max_phrases: int = 25) -> list[dict]:
    """Inside-joke detector: a 2-4 word phrase used >= min_count times on >= min_days different days that contains a RARE content
    word (in <= 2 % of messages). Measured: the looser rule produced thousands of 'joke' links from everyday phrases."""
    from datetime import datetime

    texts = [m for m in ctx.msgs if m.is_text]
    wdf: dict[str, int] = defaultdict(int)
    for m in texts:
        for t in set(_toks(m.text)):
            wdf[t] += 1
    rare = max(3, len(texts) // 50)
    day = {m.n: datetime.fromtimestamp(m.ts).date() for m in texts}
    seen: dict[str, list[int]] = defaultdict(list)
    for m in ctx.msgs:
        if not m.is_text:
            continue
        w = _toks(m.text)
        for n in range(n_min, n_max + 1):
            for i in range(len(w) - n + 1):
                seen[" ".join(w[i:i + n])].append(m.n)
    out = []
    for ph, ns in seen.items():
        ns = sorted(set(ns))
        words = ph.split()
        if (len(ns) >= min_count and ph not in COMMON_PHRASES and len({day.get(n) for n in ns}) >= min_days
                and any(w not in STOP and len(w) > 3 and wdf.get(w, 0) <= rare for w in words)):
            out.append({"phrase": ph, "ns": ns})
    # keep the longest phrase of overlapping groups
    out.sort(key=lambda d: (-len(d["phrase"].split()), -len(d["ns"])))
    keep, covered = [], []
    for d in out:
        if not any(set(d["ns"]) <= set(c) and d["phrase"] in k["phrase"] for c, k in zip(covered, keep)):
            keep.append(d)
            covered.append(d["ns"])
    keep.sort(key=lambda d: -len(d["ns"]))
    return keep[:max_phrases]


ADJ_TASK = ("TASK: for each numbered pair of messages (with context) decide whether B is a callback/reference/continuation/joke/unresolved/contrast "
            "of A or NOT related. JSON: {\"verdicts\": [{\"i\": 1, \"related\": true, \"type\": \"callback\", \"why\": \"one line\"}]}.")


def adjudicate(ctx, llm, pairs: list[tuple[int, int]], lang="German", batch: int = 40) -> dict[tuple[int, int], dict]:
    out = {}
    for s in range(0, len(pairs), batch):
        chunk = pairs[s:s + batch]
        lines = []
        for i, (a, b) in enumerate(chunk, 1):
            ca, cb = ctx.get(a), ctx.get(b)
            ra, rb = ctx.around(a, 2, 2), ctx.around(b, 2, 2)
            f = lambda r: " / ".join(m.text[:80] for m in r["before"])        # noqa: E731
            lines.append(f"{i}. A {ca.mid} ({enrich.row(ca)['date']}): {ca.text[:160]} [before: {f(ra)}]\n   B {cb.mid} ({enrich.row(cb)['date']}): {cb.text[:160]} [before: {f(rb)}]")
        obj = chat_json(llm, [{"role": "system", "content": prompts.system(ADJ_TASK, lang)}, {"role": "user", "content": "\n".join(lines)}])
        for v in (obj or {}).get("verdicts", []) if isinstance(obj, dict) else []:
            try:
                out[chunk[int(v["i"]) - 1]] = v
            except (KeyError, ValueError, IndexError, TypeError):
                continue
    return out


def build(ctx, vecs, *, llm=None, proposed: list[dict] | None = None, lang="German", min_gap_days: float = 3, min_cos: float = 0.3) -> list[dict]:
    """-> edges [{from_n, to_n, type, why, gap_days, provenance, confidence, weak, shared}] sorted by time."""
    cand = candidates(ctx, vecs, min_gap_days=min_gap_days, min_cos=min_cos, k=5 if llm else 2, mutual=not llm)
    edges: dict[tuple[int, int], dict] = {}
    verdicts = adjudicate(ctx, llm, sorted(cand), lang) if llm and cand else {}
    for (a, b), c in cand.items():
        v = verdicts.get((a, b))
        if llm and not (v and v.get("related")):
            continue
        typ = (v or {}).get("type") if (v or {}).get("type") in TYPES else "callback"
        edges[(a, b)] = {"from_n": a, "to_n": b, "type": typ, "why": str((v or {}).get("why", "")),
                         "provenance": "both" if v and c["source"] else ("llm" if v else "embedding"), "cos": c["cos"],
                         "shared": c.get("shared", []), "weak": False}
    for p in proposed or []:                                     # LLM edges from the whole-chat pass
        from agent.wa_deep.context import parse_mid
        a, b = parse_mid(p.get("from")), parse_mid(p.get("to"))
        if not a or not b or ctx.get(a) is None or ctx.get(b) is None or a == b:
            continue
        a, b = sorted((a, b))
        sim = E.cos(vecs[a], vecs[b]) if a in vecs and b in vecs else 0.0
        e = edges.get((a, b)) or {"from_n": a, "to_n": b, "type": p.get("type") if p.get("type") in TYPES else "callback", "why": str(p.get("why", "")),
                                  "provenance": "llm", "cos": round(sim, 3), "shared": []}
        e["weak"] = bool(e["provenance"] == "llm" and sim < 0.25 and not (set(_toks(ctx.get(a).text)) & set(_toks(ctx.get(b).text)) - STOP))
        if (a, b) in edges:
            e["provenance"] = "both"
        edges[(a, b)] = e
    for p in repeated_phrases(ctx):
        ns = p["ns"]
        for a, b in zip(ns, ns[1:]):
            if ctx.get(b).ts - ctx.get(a).ts >= min_gap_days * DAY:
                if (a, b) in edges and edges[(a, b)]["provenance"] in ("both", "llm"):
                    continue                                # an adjudicated edge keeps its LLM type
                edges[(a, b)] = ({"from_n": a, "to_n": b, "type": "joke", "why": f"repeated phrase: {p['phrase']}", "provenance": "lexical",
                                          "cos": 0.0, "shared": [p["phrase"]], "weak": False})
    out = []
    for (a, b), e in edges.items():
        ma, mb = ctx.get(a), ctx.get(b)
        e["gap_days"] = enrich.gap_days(ma.ts, mb.ts)                     # computed, never model arithmetic
        e["confidence"] = "high" if e["provenance"] == "both" else "medium" if not e["weak"] else "low"
        out.append(e)
    return sorted(out, key=lambda e: (e["from_n"], e["to_n"]))
