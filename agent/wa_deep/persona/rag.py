"""Retrieve the real exchanges closest to a new message: lexical overlap, plus embedding similarity when an embedder is given."""
from __future__ import annotations

from collections import Counter

from agent.wa_deep.embed import cos
from agent.wa_deep.persona.corpus import Exchange, words


def retrieve(exs: list[Exchange], query: str, k: int = 8, *, embed=None, before_n: int | None = None, w_embed: float = 0.5) -> list[Exchange]:
    """embed: callable(list[str]) -> list[vector] (e.g. embed.OllamaEmbedder / HashEmbedder). before_n: only exchanges older than this
    message number (leak-free evaluation). Exchanges with no signal at all are not returned (no padding with unrelated text)."""
    pool = [e for e in exs if before_n is None or e.n < before_n]
    if not pool or not query.strip():
        return []
    q = words(query)
    ws = [words(" ".join(e.stimulus)) for e in pool]
    df = Counter(x for w in ws for x in w)
    # idf-weighted overlap: a word that appears in every stimulus ("hast", "heute") counts less than a rare one
    lex = [sum(1.0 / (1 + df[x]) for x in q & w) / (len(q) or 1) for w in ws]
    top = max(lex) or 1.0
    lex = [x / top for x in lex]
    sem = [0.0] * len(pool)
    if embed is not None:
        vecs = embed([query] + [" ".join(e.stimulus) for e in pool])
        sem = [max(cos(vecs[0], v), 0.0) for v in vecs[1:]]
    score = [(1 - w_embed) * a + w_embed * b if embed else a for a, b in zip(lex, sem)]
    order = sorted(range(len(pool)), key=lambda i: (-score[i], -pool[i].n))
    return [pool[i] for i in order[:k] if score[i] > 0]
