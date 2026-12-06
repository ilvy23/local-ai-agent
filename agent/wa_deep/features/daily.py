"""Grounded, model-free upgrades of the everyday commands: on-this-day with context, repair precedents."""
from __future__ import annotations

from datetime import date, datetime

from agent.wa_deep import enrich
from agent.wa_deep.context import ChatContext

DAY = 86400


def memories(ctxs: list[ChatContext], today: date | None = None, *, window_days: int = 1, per_chat: int = 3, edges: dict | None = None) -> list[dict]:
    """Messages written on this calendar day (+/- window) in earlier years, with the messages around them, the state back then and
    the links that point to or from them (edges: {chat_jid: [edge dicts]})."""
    today = today or date.today()
    out = []
    for ctx in ctxs:
        hits = []
        for m in ctx.msgs:
            if not m.is_text or len(m.text) < 12:
                continue
            d = datetime.fromtimestamp(m.ts).date()
            if d.year >= today.year:
                continue
            try:
                anniv = d.replace(year=today.year)
            except ValueError:                                  # 29 Feb
                continue
            if abs((anniv - today).days) <= window_days:
                hits.append(m)
        hits = sorted(hits, key=lambda m: -len(m.text))[:per_chat]
        linked = {}
        for e in (edges or {}).get(ctx.chat_jid, []):
            linked.setdefault(e["from_n"], []).append(e)
            linked.setdefault(e["to_n"], []).append(e)
        for m in sorted(hits, key=lambda m: m.ts):
            from agent.wa_deep.findings import Evidence
            ev = Evidence(msg_id=m.mid, quote=m.text, verdict="whole", n=m.n, ts=m.ts, from_me=m.from_me, span=(0, len(m.text)))
            out.append({"chat": ctx.other, "years_ago": today.year - datetime.fromtimestamp(m.ts).year, **enrich.card(ctx, ev, 3, 3),
                        "links": [{"type": e["type"], "gap_days": e["gap_days"], "other": ctx.get(e["to_n"] if e["from_n"] == m.n else e["from_n"]).mid} for e in linked.get(m.n, [])]})
    return sorted(out, key=lambda r: (r["years_ago"], r["chat"]))
