"""Deterministic enrichment of verified evidence: dates, weekday, context before/after, state-at-time. The renderers print
what is built here, never model text."""
from __future__ import annotations

from datetime import datetime

from agent.wa_deep import metrics
from agent.wa_deep.context import ChatContext, day_of, weekday_of


def row(m) -> dict:
    return {"mid": m.mid, "ts": m.ts, "date": day_of(m.ts), "who": m.sender, "from_me": m.from_me, "text": m.text}


def card(ctx: ChatContext, ev, before: int = 6, after: int = 6, with_state: bool = True) -> dict:
    a = ctx.around(ev.n, before, after)
    out = {"msg_id": ev.msg_id, "n": ev.n, "ts": ev.ts, "date": day_of(ev.ts), "weekday": weekday_of(ev.ts),
           "time": datetime.fromtimestamp(ev.ts).strftime("%H:%M"), "who": ctx.get(ev.n).sender, "from_me": ev.from_me,
           "quote": ev.quote, "span": list(ev.span) if ev.span else None, "verdict": ev.verdict, "ratio": ev.ratio, "flags": ev.flags,
           "before": [row(m) for m in a["before"]], "after": [row(m) for m in a["after"]], "cut_by_gap": a["cut_by_gap"]}
    if with_state:
        st = metrics.state_at(ctx, ev.ts)
        out["state"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st.items() if k != "z"}
        out["state_z"] = {k: round(v, 2) for k, v in st.get("z", {}).items()}
    return out


def gap_days(a_ts: int, b_ts: int) -> float:
    return round(abs(b_ts - a_ts) / 86400, 1)
