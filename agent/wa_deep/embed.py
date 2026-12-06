"""Per-message embeddings in wa_deep_emb (own table, dimension stored per row; a model/dim change recomputes)."""
from __future__ import annotations

import array
import math

from agent.wa_deep.signals.topics import hash_embed

EMBED_BATCH = 32


class OllamaEmbedder:
    """bge-m3 through the existing client, CPU only (num_gpu=0). Never logs text."""

    def __init__(self, client, model: str) -> None:
        self.client, self.name = client, model

    def __call__(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            out += self.client.embed(texts[i:i + EMBED_BATCH], self.name, num_gpu=0)
        return out


class HashEmbedder:
    name = "hash256"

    def __call__(self, texts):
        return hash_embed(texts)


def _windows(ctx, size: int = 3) -> list[list]:
    """Runs of up to `size` consecutive same-speaker text messages embed together (one-word messages are noise alone)."""
    wins, cur = [], []
    for m in ctx.msgs:
        if not m.is_text:
            continue
        if cur and (cur[-1].from_me != m.from_me or len(cur) >= size):
            wins.append(cur)
            cur = []
        cur.append(m)
    if cur:
        wins.append(cur)
    return wins


def _pack(v) -> bytes:
    return array.array("f", v).tobytes()


def _unpack(b: bytes) -> list[float]:
    a = array.array("f")
    a.frombytes(b)
    return list(a)


def ensure(conn, ctx, embedder) -> dict[int, list[float]]:
    """-> {n: vector}. Only messages without a row for this embedder are embedded."""
    name = getattr(embedder, "name", "custom")
    have = {r["msg_id"]: _unpack(r["vec"]) for r in conn.execute(
        "SELECT msg_id, vec FROM wa_deep_emb WHERE model=?", (name,))}
    todo = [w for w in _windows(ctx) if any(m.id not in have for m in w)]
    if todo:
        vecs = embedder([" ".join(m.text for m in w) for w in todo])
        for w, v in zip(todo, vecs):
            for m in w:
                have[m.id] = v
                conn.execute("INSERT OR REPLACE INTO wa_deep_emb VALUES(?,?,?,?)", (m.id, name, len(v), _pack(v)))
        conn.commit()
    return {m.n: have[m.id] for m in ctx.msgs if m.id in have}


def cos(a, b) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0
