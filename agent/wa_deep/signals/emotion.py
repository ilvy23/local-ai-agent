"""Per-message polarity/emotion. Backends: a lexicon fallback (always available) and an optional local transformers
model. The model is loaded with local_files_only=True: this code never downloads anything (the owner downloads once)."""
from __future__ import annotations

import json
import os

from agent.wa_deep.signals import lexicon

EMOTIONS = ("joy", "anger", "sadness", "fear")


class Unavailable(RuntimeError):
    pass


class LexiconBackend:
    name, version = "lexicon", "1"

    def score(self, texts: list[str]) -> list[dict]:
        out = []
        for t in texts:
            m = lexicon.markers(t)
            pos, neg = m["pos"] + m["affection"] + m["laugh"], m["neg"] + m["anger"] + m["sadness"]
            out.append({"polarity": (pos - neg) / (pos + neg + 1.0), "joy": float(bool(pos)), "anger": float(bool(m["anger"])),
                        "sadness": float(bool(m["sadness"])), "fear": float(bool(m["worry"]))})
        return out


class TransformersBackend:
    """3-class sentiment (negative/neutral/positive) model run on CPU. Optional extra `nlp`."""

    def __init__(self, model: str) -> None:
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from transformers import pipeline          # type: ignore
            self._pipe = pipeline("text-classification", model=model, top_k=None, truncation=True, max_length=128,
                                  model_kwargs={"local_files_only": True}, device=-1)
        except Exception as e:                           # noqa: BLE001 - missing package or model files
            raise Unavailable(str(e)[:120]) from e
        self.name, self.version = model, "1"

    def score(self, texts: list[str]) -> list[dict]:
        out = []
        for res in self._pipe(list(texts), batch_size=64):
            d = {r["label"].lower(): r["score"] for r in res}
            pos = max((v for k, v in d.items() if k.startswith(("pos", "label_2", "joy"))), default=0.0)
            neg = max((v for k, v in d.items() if k.startswith(("neg", "label_0"))), default=0.0)
            out.append({"polarity": pos - neg, "joy": d.get("joy", pos), "anger": d.get("anger", 0.0),
                        "sadness": d.get("sadness", 0.0), "fear": d.get("fear", 0.0)})
        return out


def get_backend(model: str = "") -> tuple[object, str]:
    """-> (backend, note). Falls back to the lexicon with a visible note; never raises, never downloads."""
    if model:
        try:
            return TransformersBackend(model), ""
        except Unavailable as e:
            return LexiconBackend(), f"emotion model not installed ({e}): lexicon/metrics only"
    return LexiconBackend(), "no emotion model configured: lexicon/metrics only"


def score_chat(conn, ctx, backend) -> dict[int, dict]:
    """{n: scores} for every text message. Cached per message id + backend version; only new messages are scored."""
    sig = f"emotion:{backend.name}"
    have = {r["msg_id"]: json.loads(r["value"]) for r in conn.execute(
        "SELECT msg_id, value FROM wa_deep_signals WHERE signal=? AND version=?", (sig, backend.version))}
    todo = [m for m in ctx.msgs if m.is_text and m.id not in have]
    for i in range(0, len(todo), 64):
        batch = todo[i:i + 64]
        for m, s in zip(batch, backend.score([m.text for m in batch])):
            have[m.id] = s
            conn.execute("INSERT OR REPLACE INTO wa_deep_signals VALUES(?,?,?,?)", (m.id, sig, backend.version, json.dumps(s)))
    conn.commit()
    return {m.n: have[m.id] for m in ctx.msgs if m.id in have}
