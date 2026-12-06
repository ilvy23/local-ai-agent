"""Real-message corpus for the clone: (stimulus -> reply) exchanges from the contact's own replies, with the only augmentation
allowed: windowing, dedupe and balanced sampling of REAL messages. Nothing here ever writes synthetic text."""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

from agent.wa_deep.persona import style

_STOP = set("der die das und ich du ist es nicht ein eine zu mit auf für den dem dass wir sie er aber auch the a an and i you is it to of in".split())
_W = re.compile(r"[a-zäöüß]{3,}", re.IGNORECASE)


@dataclass(frozen=True)
class Exchange:
    stimulus: tuple[str, ...]        # the user's message(s) the contact answered
    reply: tuple[str, ...]           # the contact's real reply burst
    n: int                           # message number (m-number) of the first reply message: orders exchanges in time
    context: tuple[tuple[str, str], ...] = ()    # up to `window` earlier turns as (who, text)


def words(text: str) -> set[str]:
    return {w.lower() for w in _W.findall(text or "") if w.lower() not in _STOP}


def exchanges(ctx, window: int = 4) -> list[Exchange]:
    """Consecutive same-speaker text messages form one turn; every user turn directly followed by a contact turn is an exchange."""
    turns: list[tuple[bool, list]] = []
    for m in ctx.msgs:
        if not m.is_text:
            continue
        if turns and turns[-1][0] == m.from_me:
            turns[-1][1].append(m)
        else:
            turns.append((m.from_me, [m]))
    out = []
    for i in range(1, len(turns)):
        (me_a, a), (me_b, b) = turns[i - 1], turns[i]
        if me_a and not me_b:
            hist = tuple(("me" if t[0] else "them", " / ".join(x.text for x in t[1])) for t in turns[max(0, i - 1 - window):i - 1])
            out.append(Exchange(tuple(x.text for x in a), tuple(x.text for x in b), b[0].n, hist))
    return out


def contact_replies(msgs) -> list[list[str]]:
    """The contact's reply bursts (lists of texts), for style metrics incl. response structure."""
    out: list[list[str]] = []
    prev_me = True
    for m in msgs:
        if not m.is_text:
            continue
        if m.from_me:
            prev_me = True
        elif prev_me:
            out.append([m.text])
            prev_me = False
        else:
            out[-1].append(m.text)
    return out


def real_features(ctx, before_n: int | None = None) -> dict:
    """Style features of the contact's real messages (optionally only those before message number `before_n`)."""
    bursts = contact_replies([m for m in ctx.msgs if before_n is None or m.n < before_n])
    return style.features([t for b in bursts for t in b], [len(b) for b in bursts])


def training_examples(exs: list[Exchange], max_n: int = 400, seed: int = 7) -> list[Exchange]:
    """Dedupe identical pairs, drop empty/one-character replies, then sample balanced over reply-length buckets (real data only)."""
    seen, uniq = set(), []
    for e in exs:
        key = (e.stimulus, e.reply)
        if key in seen or not "".join(e.reply).strip():
            continue
        seen.add(key)
        uniq.append(e)
    if len(uniq) <= max_n:
        return uniq
    buckets: dict[int, list[Exchange]] = {}
    for e in uniq:
        buckets.setdefault(style._bucket(len(" ".join(e.reply))), []).append(e)
    rng, out = random.Random(seed), []
    pools = [rng.sample(v, len(v)) for v in buckets.values()]
    while len(out) < max_n and any(pools):
        for p in pools:
            if p and len(out) < max_n:
                out.append(p.pop())
    return sorted(out, key=lambda e: e.n)


def balanced_sample(texts: list[str], k: int) -> list[str]:
    """Up to k real messages spread over short/medium/long so the prompt shows the whole range of the style, not only one-word replies."""
    if len(texts) <= k:
        return list(texts)
    srt = sorted(texts, key=len)
    third = len(srt) // 3
    out = []
    for g, share in zip((srt[:third], srt[third:2 * third], srt[2 * third:]), (0.3, 0.4, 0.3)):
        take = max(1, int(k * share))
        out += g[::max(1, len(g) // take)][:take]
    return out[:k]
