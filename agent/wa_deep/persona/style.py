"""Style metrics for a list of messages (one person's real texts, or a clone's output) and a distance between two such lists.
Deterministic, no model. Lower distance = closer style; fidelity = 1 - distance."""
from __future__ import annotations

import re
from collections import Counter

from agent.wa_deep.signals import lexicon

BUCKETS = ((0, 3), (4, 10), (11, 30), (31, 80), (81, 10**9))          # message length in characters
PUNCT = ("?", "!", "...", ".", ",")
_TOK = re.compile(r"[a-zäöüß0-9']+", re.IGNORECASE)


def _bucket(n: int) -> int:
    return next(i for i, (a, b) in enumerate(BUCKETS) if a <= n <= b)


def _q(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0.0


def features(texts: list[str], bursts: list[int] | None = None) -> dict:
    """bursts = messages per reply (response structure); pass [] / None when unknown."""
    texts = [t.strip() for t in texts if t and t.strip()]
    n = max(len(texts), 1)
    lens = [len(t) for t in texts]
    dist = [0.0] * len(BUCKETS)
    for x in lens:
        dist[_bucket(x)] += 1 / n
    punct = {p: sum(t.count(p) for t in texts) / n for p in PUNCT}
    toks = [w.lower() for t in texts for w in _TOK.findall(t)]
    cb = Counter(min(b, 5) for b in (bursts or []))
    nb = max(sum(cb.values()), 1)
    return {
        "n": len(texts), "len_mean": sum(lens) / n, "len_p50": _q(lens, 0.5), "len_p90": _q(lens, 0.9), "len_dist": dist,
        "emoji_rate": sum(bool(lexicon._EMOJI.search(t)) for t in texts) / n,
        "laugh_rate": sum(bool(lexicon._LAUGH.search(t)) for t in texts) / n,
        "punct": punct, "ends_with_period": sum(t.endswith(".") for t in texts) / n,
        "lower_start": sum(t[0].islower() for t in texts) / n, "all_lower": sum(t == t.lower() for t in texts) / n,
        "burst_dist": [cb.get(i, 0) / nb for i in range(1, 6)],
        "vocab": Counter(toks),
        "top_emoji": [e for e, _ in Counter(x for t in texts for x in lexicon._EMOJI.findall(t)).most_common(3)],
        "top_laugh": [w for w, _ in Counter(m.group(0).lower() for t in texts for m in lexicon._LAUGH.finditer(t)).most_common(2)],
    }


def slang_overlap(real: dict, clone: dict, top: int = 60) -> float:
    """Share of the clone's tokens that the real person also uses (1.0 = nothing invented). Content words count too, so this is a
    lexical-fit measure, not proof of style on its own."""
    tot = sum(clone["vocab"].values())
    if not tot:
        return 0.0
    return sum(c for w, c in clone["vocab"].items() if w in real["vocab"]) / tot


def _tv(a: list[float], b: list[float]) -> float:
    return 0.5 * sum(abs(x - y) for x, y in zip(a, b))


def distance(real: dict, clone: dict) -> tuple[float, dict[str, float]]:
    """-> (0..1, parts). Each part is 0..1; the score is their weighted mean."""
    scale = max(real["len_mean"], 1.0)
    parts = {
        "length": min(abs(real["len_mean"] - clone["len_mean"]) / scale, 1.0),
        "length_dist": _tv(real["len_dist"], clone["len_dist"]),
        "emoji": min(abs(real["emoji_rate"] - clone["emoji_rate"]), 1.0),
        "laugh": min(abs(real["laugh_rate"] - clone["laugh_rate"]), 1.0),
        "punct": min(sum(abs(real["punct"][p] - clone["punct"][p]) for p in PUNCT) / len(PUNCT), 1.0),
        "case": (abs(real["lower_start"] - clone["lower_start"]) + abs(real["all_lower"] - clone["all_lower"]) +
                 abs(real["ends_with_period"] - clone["ends_with_period"])) / 3,
        "lexicon": 1.0 - slang_overlap(real, clone),
    }
    if sum(real["burst_dist"]) and sum(clone["burst_dist"]):
        parts["structure"] = _tv(real["burst_dist"], clone["burst_dist"])
    return sum(parts.values()) / len(parts), parts


def rules_text(f: dict) -> str:
    """Concrete speech rules for the prompt, measured from the real messages."""
    top = [w for w, _ in f["vocab"].most_common(25) if len(w) > 1][:15]
    return "\n".join([
        f"- typical message length: median {f['len_p50']:.0f} characters, 90% under {f['len_p90']:.0f}; mean {f['len_mean']:.0f}",
        f"- emoji in {f['emoji_rate']:.0%} of messages, laughter tokens in {f['laugh_rate']:.0%}"
        + (f"; favourite emoji: {' '.join(f.get('top_emoji') or [])}" if f.get("top_emoji") else ""),
        f"- starts lowercase {f['lower_start']:.0%}, writes entirely lowercase {f['all_lower']:.0%}, ends with a full stop {f['ends_with_period']:.0%}",
        f"- question marks per message {f['punct']['?']:.2f}, exclamation marks {f['punct']['!']:.2f}, ellipses {f['punct']['...']:.2f}",
        f"- frequent words: {', '.join(top)}",
    ])
