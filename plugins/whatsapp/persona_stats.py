"""Measurable style of one person's texting - the part of cloning that needs no model at all.

A language model can be told "write like Alex", but it cannot count. This module counts: how long his messages
are, how many he sends in a burst, how often he starts lower-case, ends with a full stop, uses emojis, which
emojis, which laugh tokens, which words he uses far more than everybody else in the archive, how fast he answers.
The result (the fingerprint) is used twice: as concrete rules in the prompt ("median 34 characters, 1-3 short
messages, no final period") and as a ruler to score generated candidates (`style_distance`) so the one that is
statistically closest to the real person wins, and AI-isms ("Natürlich!", markdown, em dashes) are penalised hard.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import median
from typing import Any, Iterable

BURST_GAP_S = 150                 # messages of one side closer together than this form one turn
CONTEXT_ROWS = 30
MIN_LEX_COUNT = 4
LEX_MIN_RATIO = 2.5

_WORD = re.compile(r"[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß0-9']*")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐❤]️?")
_LAUGH = re.compile(r"\b(ha(?:ha)+h?|he(?:he)+|hi(?:hi)+|lol|lmao|rofl|xd+|ahah\w*|jaja\w*)\b|[😂🤣😆💀]", re.IGNORECASE)
_STRETCH = re.compile(r"([A-Za-zäöüÄÖÜ])\1{2,}")
_CAPS = re.compile(r"\b[A-ZÄÖÜ]{3,}\b")
_NOT_VOCATIVE = frozenset("da wann wo passt ja jo joa nee nö ok okay klar hier jetzt heute morgen gleich dann also doch mal "
                          "schon noch auch eh halt eben ne".split())
_STOP = frozenset("hat hab habe mach machen kein keine wann immer bin war wird kann will sind gleich also dann jetzt "
                  "der die das und oder ist ja nein ich du er sie es wir ihr nicht auch aber so wie was wo wer mit von zu "
                  "den dem des ein eine einen im in an auf für bei nach als doch noch mal nur schon dann the a an and or "
                  "is are to of it you i he she we they not but so".split())

# Things a chat partner does not write but an assistant does. Each hit is a heavy penalty.
AI_ISMS: list[tuple[re.Pattern, str]] = [(re.compile(p, re.IGNORECASE), label) for p, label in [
    (r"^\s*(natürlich|gerne|sehr gern|selbstverständlich|absolut|definitiv)[!,.]", "Assistenten-Einstieg"),
    (r"\b(ich verstehe|das tut mir leid|als ki|als sprachmodell|ich kann dir helfen|gerne helfe ich)\b", "Assistenten-Floskel"),
    (r"(\*\*|__|^#{1,3} |^\s*[-*•] |^\s*\d+[.)] )", "Markdown/Liste"),
    (r"[—–]", "Gedankenstrich"),
    (r";", "Semikolon"),
    (r"[„“”«»]", "typografische Anführungszeichen"),
    (r"\b(zusammenfassend|abschließend|außerdem|darüber hinaus|des weiteren|folglich)\b", "Amtsdeutsch"),
    (r"\b(wie kann ich dir (heute )?helfen|lass mich wissen|zögere nicht)\b", "Servicesprache"),
]]


# ------------------------------------------------------------------------------------------ turns

@dataclass
class Turn:
    side: str                         # "them" | "me"
    rows: list
    start: float
    end: float

    @property
    def texts(self) -> list[str]:
        return [(r["text"] or "").strip() for r in self.rows if (r["text"] or "").strip()]


def _ts(r) -> float:
    t = float(r["timestamp"])
    return t / 1000 if t > 1e11 else t


def segment_turns(rows: Iterable, gap: float = BURST_GAP_S) -> list[Turn]:
    """Group consecutive messages of the same side (gap <= `gap` s) into turns - one 'burst' of texting."""
    turns: list[Turn] = []
    for r in rows:
        side = "me" if r["from_me"] else "them"
        t = _ts(r)
        if turns and turns[-1].side == side and t - turns[-1].end <= gap:
            turns[-1].rows.append(r)
            turns[-1].end = t
        else:
            turns.append(Turn(side, [r], t, t))
    return turns


@dataclass
class Exchange:
    """What `them` wrote in answer to a situation: the preceding rows (context) and their reply turn."""
    context: list
    reply: Turn
    stimulus: Turn | None             # the `me` turn right before (None = they opened the conversation)
    latency: float | None             # seconds between the stimulus' end and the first reply message


def exchanges(rows: list, context_rows: int = CONTEXT_ROWS) -> list[Exchange]:
    turns = segment_turns(rows)
    out: list[Exchange] = []
    flat_index = 0
    starts = []
    for t in turns:
        starts.append(flat_index)
        flat_index += len(t.rows)
    for i, t in enumerate(turns):
        if t.side != "them" or not t.texts:
            continue
        stim = turns[i - 1] if i > 0 and turns[i - 1].side == "me" else None
        begin = max(0, starts[i] - context_rows)
        context = rows[begin:starts[i]]
        out.append(Exchange(context, t, stim, (t.start - stim.end) if stim else None))
    return out


# ------------------------------------------------------------------------------------ features

def _quant(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def _msg_features(text: str) -> dict[str, Any]:
    stripped = text.strip()
    letters = [c for c in stripped if c.isalpha()]
    return {
        "len": len(stripped),
        "words": len(_WORD.findall(stripped)),
        "lower_start": bool(stripped) and stripped[0].isalpha() and stripped[0].islower(),
        "ends_period": stripped.endswith(".") and not stripped.endswith(".."),
        "ends_q": stripped.endswith("?"),
        "ends_excl": stripped.endswith("!"),
        "emoji": len(_EMOJI.findall(stripped)),
        "ends_emoji": bool(_EMOJI.search(stripped[-3:])) if stripped else False,
        "laugh": bool(_LAUGH.search(stripped)),
        "ellipsis": "..." in stripped or "…" in stripped,
        "stretch": bool(_STRETCH.search(stripped)),
        "caps": bool(_CAPS.search(stripped)),
        "question": "?" in stripped,
        "all_lower": bool(letters) and all(c.islower() for c in letters),
        "comma": "," in stripped,
    }


def _share(feats: list[dict], key: str) -> float:
    return round(sum(1 for f in feats if f[key]) / len(feats), 3) if feats else 0.0


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def distinctive_lexicon(person_texts: list[str], background_texts: list[str], top: int = 40) -> list[tuple[str, int, float]]:
    """Words and bigrams this person uses far more than everybody else: (token, count, ratio). Names of people they talk
    about show up too - that is fine, they are part of the voice."""
    def count(texts):
        c: Counter = Counter()
        for t in texts:
            ws = tokens(t)
            c.update(w for w in ws if len(w) > 1)
            c.update(f"{a} {b}" for a, b in zip(ws, ws[1:]) if not (a in _STOP and b in _STOP))
        return c

    a, b = count(person_texts), count(background_texts)
    na, nb = max(1, sum(a.values())), max(1, sum(b.values()))
    vocab = len(a) + len(b) + 1
    scored = []
    for w, ca in a.items():
        if ca < MIN_LEX_COUNT or (w in _STOP):
            continue
        ra, rb = (ca + 1) / (na + vocab), (b.get(w, 0) + 1) / (nb + vocab)
        ratio = ra / rb
        if ratio >= LEX_MIN_RATIO:
            scored.append((w, ca, round(ratio, 1), ca * math.log(ratio)))
    scored.sort(key=lambda x: -x[3])
    # a bigram is redundant when its words already made the list
    out, seen = [], set()
    for w, ca, ratio, _s in scored:
        if " " in w and all(p in seen for p in w.split()):
            continue
        out.append((w, ca, ratio))
        seen.update(w.split())
        if len(out) >= top:
            break
    return out


def vocatives(texts: list[str], lexicon: set[str], min_count: int = 6) -> list[str]:
    """How they address the user: words at the end of a message (or set off by a comma at the start) that follow MANY
    different words (at least 3, or half of its uses). A real vocative ('digga', 'bro', a pet name) can follow anything; a noun
    that merely ends a recurring sentence ('...nen Transporter') always follows the same one or two words."""
    count: Counter = Counter()
    before: dict[str, set[str]] = {}
    for t in texts:
        ws = tokens(t)
        if len(ws) >= 2:
            count[ws[-1]] += 1
            before.setdefault(ws[-1], set()).add(ws[-2])
            if t.strip().lower().startswith(ws[0] + ","):
                count[ws[0]] += 1
                before.setdefault(ws[0], set()).add("^")
    out = []
    for w, n in count.most_common(15):
        if n < min_count or w in _STOP or w in _NOT_VOCATIVE or w not in lexicon:
            continue
        distinct = len(before.get(w, ()))
        if distinct >= 3 or distinct / n >= 0.5:
            out.append(w)
    return out[:5]


def fingerprint(
    exs: list[Exchange], background_texts: list[str], *, name: str = "", hours: list[int] | None = None,
) -> dict[str, Any]:
    """The measurable style of the replies in `exs`."""
    msgs = [t for e in exs for t in e.reply.texts]
    feats = [_msg_features(t) for t in msgs]
    if not feats:
        return {"n_msgs": 0}
    bursts = [len(e.reply.texts) for e in exs]
    emojis: Counter = Counter()
    for t in msgs:
        emojis.update(m.group(0) for m in _EMOJI.finditer(t))
    laughs: Counter = Counter()
    for t in msgs:
        laughs.update(m.group(0).lower() for m in _LAUGH.finditer(t))
    lengths = [f["len"] for f in feats]
    lat = [e.latency for e in exs if e.latency is not None and 0 <= e.latency <= 6 * 3600]
    lex = distinctive_lexicon(msgs, background_texts)
    openers: Counter = Counter()
    for e in exs:
        if e.stimulus is None and e.reply.texts:
            ws = tokens(e.reply.texts[0])
            if ws:
                openers[ws[0]] += 1
    return {
        "name": name,
        "n_msgs": len(msgs), "n_turns": len(exs),
        "len_p10": _quant(lengths, 0.1), "len_p50": _quant(lengths, 0.5), "len_p90": _quant(lengths, 0.9),
        "words_p50": _quant([f["words"] for f in feats], 0.5),
        "burst_mean": round(sum(bursts) / len(bursts), 2), "burst_p50": _quant(bursts, 0.5), "burst_p90": _quant(bursts, 0.9),
        "burst_max": max(bursts),
        "single_share": round(sum(1 for b in bursts if b == 1) / len(bursts), 3),
        "lower_start": _share(feats, "lower_start"), "all_lower": _share(feats, "all_lower"),
        "ends_period": _share(feats, "ends_period"), "ends_q": _share(feats, "ends_q"), "ends_excl": _share(feats, "ends_excl"),
        "emoji_share": round(sum(1 for f in feats if f["emoji"]) / len(feats), 3),
        "emoji_end_share": _share(feats, "ends_emoji"),
        "top_emojis": [(e, n) for e, n in emojis.most_common(8)],
        "laugh_share": _share(feats, "laugh"), "top_laughs": [(e, n) for e, n in laughs.most_common(5)],
        "ellipsis_share": _share(feats, "ellipsis"), "stretch_share": _share(feats, "stretch"), "caps_share": _share(feats, "caps"),
        "question_share": _share(feats, "question"), "comma_share": _share(feats, "comma"),
        "lexicon": lex, "vocatives": vocatives(msgs, {w for w, _, _ in lex}),
        "openers": openers.most_common(5),
        "latency_p25": round(_quant(lat, 0.25)), "latency_p50": round(_quant(lat, 0.5)), "latency_p75": round(_quant(lat, 0.75)),
        "active_hours": hours or [],
    }


def rules_text(fp: dict[str, Any]) -> str:
    """The fingerprint as concrete, checkable writing rules for the prompt (German names, English instructions)."""
    if not fp.get("n_msgs"):
        return ""
    r = [f"Typical message: {int(fp['len_p50'])} characters (10% under {int(fp['len_p10'])}, 10% over {int(fp['len_p90'])}), "
         f"about {int(fp['words_p50'])} words."]
    r.append(f"Sends {fp['burst_mean']:.1f} messages in a row on average ({int(fp['single_share'] * 100)}% of the time exactly one; "
             f"rarely more than {int(fp['burst_p90'])}). Write each message on its own line.")
    r.append("Starts lower-case" + (f" ({int(fp['lower_start'] * 100)}% of messages)" if fp["lower_start"] < 0.98 else "")
             + (", writes everything lower-case." if fp["all_lower"] > 0.6 else ".")
             if fp["lower_start"] > 0.6 else "Normal capitalisation at the start of messages.")
    if fp["ends_period"] < 0.06:
        r.append("Almost never ends a message with a full stop.")
    elif fp["ends_period"] > 0.4:
        r.append("Often ends with a full stop.")
    if fp["emoji_share"] < 0.08:
        r.append("Almost never uses emojis - use none.")
    else:
        top = " ".join(e for e, _ in fp["top_emojis"][:5])
        r.append(f"Emoji in {int(fp['emoji_share'] * 100)}% of messages (mostly at the end: {int(fp['emoji_end_share'] * 100)}%); "
                 f"favourites: {top}. Do not use any other emoji.")
    if fp["laugh_share"] > 0.05:
        r.append("Laughs in text: " + ", ".join(t for t, _ in fp["top_laughs"][:4]) + f" ({int(fp['laugh_share'] * 100)}% of messages).")
    if fp["ellipsis_share"] > 0.05:
        r.append(f"Uses '...' in {int(fp['ellipsis_share'] * 100)}% of messages.")
    if fp["stretch_share"] > 0.03:
        r.append("Stretches letters sometimes ('sooo', 'jaaa').")
    if fp["lexicon"]:
        r.append("Words and phrases that are typical for this person (use naturally, not all at once): "
                 + ", ".join(w for w, _, _ in fp["lexicon"][:25]))
    if fp.get("vocatives"):
        r.append("Addresses the user as: " + ", ".join(fp["vocatives"]))
    return "\n".join(f"- {x}" for x in r)


# ----------------------------------------------------------------------------------------- scoring

def ai_ism_hits(messages: list[str]) -> list[str]:
    hits = []
    for m in messages:
        for pattern, label in AI_ISMS:
            if pattern.search(m) and label not in hits:
                hits.append(label)
    return hits


def style_distance(fp: dict[str, Any], messages: list[str]) -> tuple[float, dict[str, float]]:
    """0 = statistically indistinguishable from the real person on the measured features; larger = worse. Returns
    (total, per-feature penalties) so a bad candidate can be explained."""
    msgs = [m.strip() for m in messages if m and m.strip()]
    if not msgs or not fp.get("n_msgs"):
        return 99.0, {"empty": 99.0}
    feats = [_msg_features(m) for m in msgs]
    pen: dict[str, float] = {}
    med = float(median(f["len"] for f in feats))
    pen["length"] = min(3.0, abs(math.log((med + 5) / (fp["len_p50"] + 5))) * 1.6)
    longest = max(f["len"] for f in feats)
    if longest > max(fp["len_p90"] * 2.5, 60):
        pen["too_long"] = min(2.5, (longest / max(fp["len_p90"] * 2.5, 60) - 1) * 1.5)
    k = len(msgs)
    pen["burst"] = min(2.0, max(0.0, k - max(fp["burst_p90"], 1)) * 0.7 + (0.4 if k == 1 and fp["single_share"] < 0.2 else 0.0))
    ls = sum(f["lower_start"] for f in feats) / k
    pen["lower_start"] = abs(ls - fp["lower_start"]) * 1.4
    ep = sum(f["ends_period"] for f in feats) / k
    pen["final_period"] = max(0.0, ep - fp["ends_period"] - 0.15) * 2.0
    has_emoji = sum(1 for f in feats if f["emoji"]) / k
    if fp["emoji_share"] < 0.08:
        pen["emoji"] = has_emoji * 1.6
    else:
        top = {e for e, _ in fp["top_emojis"]}
        used = {m.group(0) for t in msgs for m in _EMOJI.finditer(t)}
        pen["emoji"] = len(used - top) * 0.8 + (0.4 if has_emoji == 0 and fp["emoji_share"] > 0.45 else 0.0)
    if fp["lexicon"]:
        words = set(tokens(" ".join(msgs)))
        lex = {w for w, _, _ in fp["lexicon"][:25]}
        pen["voice_words"] = 0.0 if (words & lex) or fp["lexicon"][0][1] < 12 else 0.3
    ai = ai_ism_hits(msgs)
    if ai:
        pen["ai_isms"] = min(6.0, 3.0 * len(ai))
    return round(sum(pen.values()), 3), {k_: round(v, 3) for k_, v in pen.items() if v}


def parse_messages(raw: str, max_msgs: int = 8, speakers: tuple[str, ...] = ()) -> list[str]:
    """One message per non-empty line. Strips bullets/numbering and a leading speaker label ('Alex: ...') but only
    for the given speaker names, so a message like 'ja: kein bock' stays intact."""
    out = []
    names = tuple(s.lower() for s in speakers)
    for line in (raw or "").splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line.strip())
        m = re.match(r"^([^:\n]{1,20}):\s+(.+)$", line)
        if m and m.group(1).strip().lower() in names:
            line = m.group(2)
        line = line.strip().strip('"').strip()
        if line:
            out.append(line)
    return out[:max_msgs]


def verify_quote(quote: str, texts_norm: list[str]) -> bool:
    """A claimed quote must really occur (normalised, whitespace-insensitive) in something the person wrote."""
    q = re.sub(r"\s+", " ", (quote or "").strip().lower()).strip(" .\"'„“”")
    if len(q) < 6:
        return False
    return any(q in t for t in texts_norm)


def normalize_texts(texts: list[str]) -> list[str]:
    return [re.sub(r"\s+", " ", t.strip().lower()) for t in texts]
