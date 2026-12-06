"""Mood and closeness timelines (labelled 'measured proxy', never truth) and the compact signal sheet for the 27B."""
from __future__ import annotations

import bisect
import statistics

from agent.wa_deep import metrics
from agent.wa_deep.context import day_of
from agent.wa_deep.signals import lexicon

DAY = 86400
WEIGHTS = {"per_day": 1.0, "share_me": -0.0, "lat_other": -0.5, "lat_me": -0.5, "init_me": 0.0, "mean_len": 0.5,
           "laugh_rate": 1.0, "night_share": 0.3, "question_rate": 0.5}


def mood_series(ctx, scores: dict[int, dict], window_days: int = 14, step_days: int = 7) -> list[dict]:
    """Per rolling window and per side: mean polarity. -> [{start, end, me, other, all, n}] (None when < 3 scored messages)."""
    if not ctx.msgs:
        return []
    sc = [(m, scores[m.n]["polarity"]) for m in ctx.msgs if m.n in scores]
    tss = [m.ts for m, _ in sc]
    out, s, t1 = [], ctx.msgs[0].ts, ctx.msgs[-1].ts
    while s <= t1:
        i, j = bisect.bisect_left(tss, s), bisect.bisect_left(tss, s + window_days * DAY)
        w = sc[i:j]
        mean = lambda xs: statistics.mean(xs) if len(xs) >= 3 else None            # noqa: E731
        out.append({"start": s, "end": s + window_days * DAY, "n": len(w),
                    "me": mean([p for m, p in w if m.from_me]), "other": mean([p for m, p in w if not m.from_me]),
                    "all": mean([p for _, p in w])})
        s += step_days * DAY
    return out


def closeness_series(ser: list[dict]) -> list[float | None]:
    """Composite of the metric z-scores (documented weights above). Proxy only."""
    out = []
    for w in ser:
        z = w.get("z")
        if not z:
            out.append(None)
            continue
        parts = [(WEIGHTS[f], z[f]) for f in WEIGHTS if z.get(f) is not None and WEIGHTS[f]]
        tw = sum(abs(a) for a, _ in parts)
        out.append(sum(a * b for a, b in parts) / tw if tw else None)
    return out


def epochs(ctx, ser: list[dict], max_epochs: int = 8) -> list[dict]:
    """Segment the chat at metric change points (largest z-score shifts). 4 to 12 epochs when the chat is long enough."""
    if not ser:
        return []
    cps = metrics.change_points(ser, top=max(1, max_epochs - 1))
    bounds = [0] + cps + [len(ser)]
    out = []
    for a, b in zip(bounds, bounds[1:]):
        if b <= a:
            continue
        out.append({"start": ser[a]["start"], "end": ser[min(b, len(ser)) - 1]["end"], "from_i": a, "to_i": b})
    return out


def signal_sheet(ctx, scores: dict[int, dict], eps: list[dict], budget_tokens: int = 3000, top_neg: int = 3) -> str:
    """One compact block per epoch with message ids the 27B can look up. Truncated to the token budget."""
    lines = []
    for i, e in enumerate(eps, 1):
        ms = [m for m in ctx.msgs if e["start"] <= m.ts < e["end"]]
        if not ms:
            continue
        texts = [m.text for m in ms if m.is_text]
        r = lexicon.rates(texts)
        pol = [scores[m.n]["polarity"] for m in ms if m.n in scores]
        neg = sorted((m for m in ms if m.n in scores), key=lambda m: scores[m.n]["polarity"])[:top_neg]
        days = max((e["end"] - e["start"]) / DAY, 1)
        lines.append(
            f"epoch E{i} {day_of(ms[0].ts)}..{day_of(ms[-1].ts)}: msgs/day {len(ms) / days:.1f}, share_me {sum(m.from_me for m in ms) / len(ms):.0%}, "
            f"polarity {statistics.mean(pol) if pol else 0:+.2f}, hedge {r['hedge_rate']:.0%}, laugh {r['laugh_rate']:.0%}, "
            f"we/I {r['we_i_ratio']:.2f}, question {r['question_rate']:.0%}; most negative: {', '.join(m.mid for m in neg)}")
    text = "\n".join(lines)
    return text[: budget_tokens * 3]
