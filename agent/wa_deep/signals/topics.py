"""Topic clusters: greedy agglomerative clustering of message windows. The embedder is pluggable (bge-m3 vectors when
available); the default is a deterministic hashed bag-of-words so it works offline with no model."""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter

from agent.wa_deep.verify import STOP

_W = re.compile(r"[a-zäöüß]{3,}")
DIM = 256


def hash_embed(texts: list[str]) -> list[list[float]]:
    out = []
    for t in texts:
        v = [0.0] * DIM
        for w in _W.findall(t.lower()):
            if w not in STOP:
                v[zlib.crc32(w.encode()) % DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([x / n for x in v])
    return out


def _cos(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def _merge_small(cents, members, wins, max_topics: int, min_msgs: int):
    """Fold the smallest cluster into its most similar one until there are at most max_topics and none under min_msgs.
    Measured: the greedy pass alone gave over a hundred 'topics' for about a thousand messages."""
    alive = [i for i in range(len(cents))]
    size = {i: sum(len(wins[j]) for j in members[i]) for i in alive}
    while len(alive) > 1:
        small = min(alive, key=lambda i: size[i])
        if len(alive) <= max_topics and size[small] >= min_msgs:
            break
        other = max((i for i in alive if i != small), key=lambda i: _cos(cents[small], cents[i]))
        tot = size[small] + size[other]
        cents[other] = [(a * size[other] + b * size[small]) / tot for a, b in zip(cents[other], cents[small])]
        members[other] += members[small]
        size[other] = tot
        alive.remove(small)
    return {j: i for i in alive for j in members[i]}


def cluster(ctx, embed=hash_embed, *, window: int = 3, threshold: float = 0.35, min_size: int = 3, max_topics: int = 18) -> dict:
    """-> {'topic_of': {n: topic_id|None}, 'topics': [{id, label, size, first, last}]}. Windows of up to `window`
    consecutive text messages embed together (one-word noise); labels = top c-TF-IDF terms."""
    tm = [m for m in ctx.msgs if m.is_text]
    wins = [tm[i:i + window] for i in range(0, len(tm), window)]
    vecs = embed([" ".join(m.text for m in w) for w in wins])
    cents: list[list[float]] = []
    members: list[list[int]] = []
    assign = []
    for v in vecs:
        best, bi = -1.0, -1
        for i, c in enumerate(cents):
            s = _cos(v, c)
            if s > best:
                best, bi = s, i
        if bi >= 0 and best >= threshold:
            members[bi].append(len(assign))
            cents[bi] = [(a * (len(members[bi]) - 1) + b) / len(members[bi]) for a, b in zip(cents[bi], v)]
        else:
            cents.append(list(v))
            members.append([len(assign)])
            bi = len(cents) - 1
        assign.append(bi)
    n_text = sum(len(w) for w in wins)
    remap = _merge_small(cents, members, wins, max_topics, max(min_size, n_text // 100))
    assign = [remap.get(j, assign[j]) for j in range(len(assign))]
    sizes = Counter()
    for j, w in enumerate(wins):
        sizes[assign[j]] += len(w)
    keep = {i for i, c in sizes.items() if c >= min_size}
    topic_of: dict[int, int | None] = {m.n: None for m in ctx.msgs}
    docs: dict[int, Counter] = {}
    for j, w in enumerate(wins):
        for m in w:
            if assign[j] in keep:
                topic_of[m.n] = assign[j]
                docs.setdefault(assign[j], Counter()).update(x for x in _W.findall(m.text.lower()) if x not in STOP)
    df = Counter(t for c in docs.values() for t in c)
    topics = []
    for tid, c in sorted(docs.items()):
        ns = [n for n, t in topic_of.items() if t == tid]
        score = {t: f * math.log(1 + len(docs) / df[t]) for t, f in c.items()}
        label = " ".join(t for t, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))[:3]) or f"topic {tid}"
        topics.append({"id": tid, "label": label, "size": len(ns), "first": min(ns), "last": max(ns)})
    return {"topic_of": topic_of, "topics": topics}
