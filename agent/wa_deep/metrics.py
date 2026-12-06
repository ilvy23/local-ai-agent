"""Deterministic relationship metrics: rolling windows with the chat's own baseline (z-scores). No LLM."""
from __future__ import annotations

import re
import statistics
from datetime import datetime

DAY = 86400
GAP = 6 * 3600                 # same rule as the plugin's initiation balance: a new conversation starts after 6 h of silence
_LAUGH = re.compile(r"(?i)\b(ha(ha)+|he(he)+|lol|lmao|rofl|xd+|hihi|kek)\b|[😂🤣😆😹]")
FIELDS = ("per_day", "share_me", "lat_me", "lat_other", "init_me", "mean_len", "question_rate", "laugh_rate", "night_share", "longest_silence_h")
MIN_MSGS = 3


def _window_stats(ms: list, days: float) -> dict | None:
    if len(ms) < MIN_MSGS:
        return None
    texts = [m for m in ms if m.is_text]
    lat = {True: [], False: []}
    for a, b in zip(ms, ms[1:]):
        if a.from_me != b.from_me and 0 <= b.ts - a.ts < GAP:
            lat[b.from_me].append(b.ts - a.ts)
    starts = [ms[0]] + [b for a, b in zip(ms, ms[1:]) if b.ts - a.ts > GAP]
    night = sum(1 for m in ms if datetime.fromtimestamp(m.ts).hour in (0, 1, 2, 3, 4, 5))
    sil = max((b.ts - a.ts for a, b in zip(ms, ms[1:])), default=0)
    nt = max(len(texts), 1)
    return {
        "n": len(ms),
        "per_day": len(ms) / max(days, 1e-9),
        "share_me": sum(m.from_me for m in ms) / len(ms),
        "lat_me": statistics.median(lat[True]) / 60 if lat[True] else None,
        "lat_other": statistics.median(lat[False]) / 60 if lat[False] else None,
        "init_me": sum(m.from_me for m in starts) / len(starts),
        "mean_len": sum(len(m.text) for m in texts) / nt,
        "question_rate": sum("?" in m.text for m in texts) / nt,
        "laugh_rate": sum(bool(_LAUGH.search(m.text)) for m in texts) / nt,
        "night_share": night / len(ms),
        "longest_silence_h": sil / 3600,
    }


def series(ctx, window_days: int = 14, step_days: int = 7) -> list[dict]:
    """Rolling windows over the whole chat. Each entry: start, end, stats (None if < MIN_MSGS messages) and z-scores."""
    if not ctx.msgs:
        return []
    t0, t1 = ctx.msgs[0].ts, ctx.msgs[-1].ts
    out = []
    s = t0
    import bisect
    tss = [m.ts for m in ctx.msgs]
    while s <= t1:
        e = s + window_days * DAY
        i, j = bisect.bisect_left(tss, s), bisect.bisect_left(tss, e)
        out.append({"start": s, "end": e, "stats": _window_stats(ctx.msgs[i:j], window_days)})
        s += step_days * DAY
    base = {}
    for f in FIELDS:
        vals = [w["stats"][f] for w in out if w["stats"] and w["stats"][f] is not None]
        base[f] = (statistics.mean(vals), statistics.pstdev(vals)) if len(vals) >= 2 else None
    for w in out:
        st = w["stats"]
        w["z"] = None if not st else {
            f: (None if st[f] is None or base[f] is None or base[f][1] == 0 else (st[f] - base[f][0]) / base[f][1]) for f in FIELDS}
    return out


def state_at(ctx, ts: int, half_window_days: int = 14) -> dict:
    """Relationship state around a point in time. Too little data returns {'state': 'unknown'}, never zeros."""
    import bisect
    tss = [m.ts for m in ctx.msgs]
    i = bisect.bisect_left(tss, ts - half_window_days * DAY)
    j = bisect.bisect_right(tss, ts + half_window_days * DAY)
    st = _window_stats(ctx.msgs[i:j], half_window_days * 2)
    if st is None:
        return {"state": "unknown", "n": j - i}
    # z relative to the chat's own windows
    ser = [w for w in series(ctx) if w["stats"]]
    z = {}
    for f in FIELDS:
        vals = [w["stats"][f] for w in ser if w["stats"][f] is not None]
        if st[f] is not None and len(vals) >= 2 and statistics.pstdev(vals) > 0:
            z[f] = (st[f] - statistics.mean(vals)) / statistics.pstdev(vals)
    return {"state": "ok", **st, "z": z}


def change_points(ser: list[dict], top: int = 6) -> list[int]:
    """Indices of the windows with the largest simultaneous shift of the z-scores versus the previous window."""
    scored = []
    for i in range(1, len(ser)):
        a, b = ser[i - 1].get("z"), ser[i].get("z")
        if not a or not b:
            continue
        d = sum(abs((b[f] or 0) - (a[f] or 0)) for f in FIELDS)
        scored.append((d, i))
    return sorted(i for _, i in sorted(scored, reverse=True)[:top])
