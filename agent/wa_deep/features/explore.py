"""Cheap, deterministic features (no model call): find, open, topics, voice. Each returns plain dicts."""
from __future__ import annotations

import re
import statistics
from collections import Counter
from datetime import datetime

from agent.wa_deep import embed as E
from agent.wa_deep import enrich
from agent.wa_deep.context import ChatContext, day_of
from agent.wa_deep.signals import lexicon
from agent.wa_deep.verify import STOP, norm

DAY = 86400
_W = re.compile(r"[a-zäöüß0-9]{3,}")


# ------------------------------------------------------------------ find
def find(conn, jids: list[str], query: str, *, since=None, until=None, limit: int = 20, embedder=None, ctxs: dict | None = None) -> list[dict]:
    """Hybrid retrieval: every query token present (lexical) + optional embedding similarity. Returns dated cards with context
    and state-at-time, in time order. Never touches a model."""
    q = norm(query)
    toks = [t for t in _W.findall(q) if t not in STOP] or _W.findall(q)
    hits = []
    for jid in jids:
        ctx = (ctxs or {}).get(jid) or ChatContext.load(conn, jid, since=since, until=until, persist=False)
        vecs = E.ensure(conn, ctx, embedder) if embedder else {}
        qv = embedder([query])[0] if embedder else None
        for m in ctx.msgs:
            if not m.is_text:
                continue
            nt = norm(m.text)
            lex = sum(t in nt for t in toks) / max(len(toks), 1)
            sim = E.cos(qv, vecs[m.n]) if qv is not None and m.n in vecs else 0.0
            score = max(lex if lex == 1.0 or q in nt else lex * 0.5, sim if sim > 0.55 else 0.0)
            if score > 0:
                hits.append((score, ctx, m))
    hits.sort(key=lambda h: (-h[0], h[2].ts))
    out = []
    for score, ctx, m in sorted(hits[:limit], key=lambda h: h[2].ts):
        from agent.wa_deep.findings import Evidence
        ev = Evidence(msg_id=m.mid, quote=m.text, verdict="whole", n=m.n, ts=m.ts, from_me=m.from_me, span=(0, len(m.text)))
        out.append({"chat": ctx.chat_jid, "other": ctx.other, "score": round(score, 2), **enrich.card(ctx, ev, 3, 3)})
    return out


# ------------------------------------------------------------------ open threads
_PROMISE = re.compile(r"(?i)\b(ich (schick|sende|melde|ruf|bring|schreib|check|kümmere|frag)\w*|wir (treffen|sehen|telefonieren|machen)\w*|bis (gleich|morgen|später|bald)|"
                      r"i('ll| will) (send|call|text|check|bring)|let'?s (meet|talk|call|do)|ich (muss|werde) noch)\b")


def open_loops(ctx: ChatContext, *, answer_hours: float = 48, promise_days: float = 7, now: int | None = None) -> dict:
    """Questions nobody answered and promises with no follow-up, in both directions. Candidates only: 'still relevant?' is uncertain."""
    qs, promises = [], []
    ms = ctx.msgs
    end = now if now is not None else ms[-1].ts           # silence is measured up to `now` when given (quiet chats)
    for i, m in enumerate(ms):
        if not m.is_text:
            continue
        if m.text.rstrip().endswith("?") and len(m.text) > 8:
            later = [x for x in ms[i + 1:] if x.ts - m.ts <= answer_hours * 3600 and x.from_me != m.from_me]
            if not later and end - m.ts > answer_hours * 3600:
                qs.append({**_card(ctx, m), "days_open": round((end - m.ts) / DAY, 1), "side": "you" if m.from_me else "other"})
        if _PROMISE.search(m.text):
            words = {w for w in _W.findall(norm(m.text)) if w not in STOP}
            follow = [x for x in ms[i + 1:] if x.is_text and x.from_me == m.from_me and x.ts - m.ts <= promise_days * DAY and words & set(_W.findall(norm(x.text)))]
            if not follow and end - m.ts > promise_days * DAY:
                promises.append({**_card(ctx, m), "days_open": round((end - m.ts) / DAY, 1), "side": "you" if m.from_me else "other"})
    return {"questions": qs, "promises": promises, "note": "Candidates only; whether they are still relevant is uncertain by design."}


def _card(ctx, m) -> dict:
    from agent.wa_deep.findings import Evidence
    return enrich.card(ctx, Evidence(msg_id=m.mid, quote=m.text, verdict="whole", n=m.n, ts=m.ts, from_me=m.from_me, span=(0, len(m.text))), 2, 2, False)


# ------------------------------------------------------------------ topics timeline
def topic_timeline(ctx: ChatContext, topics: dict, *, return_gap_days: float = 14) -> list[dict]:
    out = []
    for t in topics["topics"]:
        ns = sorted(n for n, tid in topics["topic_of"].items() if tid == t["id"])
        ms = [ctx.get(n) for n in ns]
        months = Counter(datetime.fromtimestamp(m.ts).strftime("%Y-%m") for m in ms)
        returns = []
        for a, b in zip(ms, ms[1:]):
            if b.ts - a.ts > return_gap_days * DAY:
                returns.append({"after_days": enrich.gap_days(a.ts, b.ts), "raised_by": "you" if b.from_me else "other", "date": day_of(b.ts), "msg_id": b.mid})
        out.append({"id": t["id"], "label": t["label"], "size": len(ns), "first": day_of(ms[0].ts), "last": day_of(ms[-1].ts), "peak_month": months.most_common(1)[0][0],
                    "started_by": "you" if ms[0].from_me else "other", "returns": returns, "n_returns": len(returns)})
    return sorted(out, key=lambda x: -x["size"])


# ------------------------------------------------------------------ voice
def _side_stats(ms: list) -> dict:
    t = [m.text for m in ms if m.is_text]
    r = lexicon.rates(t) if t else {}
    return {"messages": len(ms), "mean_len": round(sum(map(len, t)) / max(len(t), 1), 1), "emoji_rate": round(r.get("emoji_rate", 0), 2),
            "laugh_rate": round(r.get("laugh_rate", 0), 2), "question_rate": round(r.get("question_rate", 0), 2), "hedge_rate": round(r.get("hedge_rate", 0), 2),
            "exclaim_rate": round(r.get("exclaim_rate", 0), 2)}


def voice(ctx: ChatContext, epochs: list[dict]) -> dict:
    rows = []
    for i, e in enumerate(epochs or [{"start": 0, "end": 1 << 40}], 1):
        ms = [m for m in ctx.msgs if e["start"] <= m.ts < e["end"]]
        rows.append({"epoch": f"E{i}", "from": day_of(ms[0].ts) if ms else "", "to": day_of(ms[-1].ts) if ms else "",
                     "me": _side_stats([m for m in ms if m.from_me]), "other": _side_stats([m for m in ms if not m.from_me])})
    shifts = []
    for a, b in zip(rows, rows[1:]):
        for side in ("me", "other"):
            la, lb = a[side]["mean_len"], b[side]["mean_len"]
            if la and lb and (lb / la > 1.5 or lb / la < 0.67):
                shifts.append({"side": side, "between": f"{a['epoch']}->{b['epoch']}", "mean_len": f"{la} -> {lb}"})
    return {"epochs": rows, "register_shifts": shifts, "label": "measured"}
