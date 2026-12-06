"""Small-chat boosters for the persona clone. Most one-to-one chats are short: many have under 25 messages from the
contact, so the chat alone rarely teaches a voice. Three extra sources, all the user's own local WhatsApp data:
- group voice: the same person's messages in group chats (sender_jid or its LID), as style data, examples and own words;
- idiolect: the person's exact spelling habits ("nd", "ambesten", "jaaa"), measured against everyone else's messages;
- style neighbours: for very thin data, real exchanges of the contacts whose measurable style is closest (form only, never facts).
Everything is cut at a timestamp so evaluation never sees the future."""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

from agent.wa_deep.persona import corpus, style

_TOK = re.compile(r"[a-zäöüß]+", re.IGNORECASE)
_ELONG = re.compile(r"([a-zäöü])\1{2,}", re.IGNORECASE)
GROUP_GAP_S = 1800              # a group message counts as the stimulus of a reply when it came at most 30 min earlier
NEIGHBOUR_MIN = 60              # a contact needs this many own messages to serve as a style neighbour


@dataclass
class GroupMsg:
    ts: int
    text: str
    prev: str = ""              # the message right before it in the group, by someone else (stimulus), "" when none/too old


@dataclass
class Extra:
    group: list[GroupMsg] = field(default_factory=list)
    ref: Counter = field(default_factory=Counter)           # token counts over everyone else's messages (spelling reference)
    neighbours: list[tuple[str, list[corpus.Exchange]]] = field(default_factory=list)   # (label, exchanges), closest first

    def group_before(self, ts: int | None) -> list[GroupMsg]:
        return [g for g in self.group if ts is None or g.ts < ts]


def _ids(conn, jid: str) -> list[str]:
    ids = {jid}
    for lid, pn in conn.execute("SELECT lid, pn FROM wa_lid_map").fetchall():
        if pn and (pn == jid or pn.split("@")[0] == jid.split("@")[0]):
            ids.add(lid)
    return list(ids)


def load(conn, jid: str, *, neighbours: bool = True) -> Extra:
    """All boosters for contact `jid` (a one-to-one chat jid)."""
    from agent.wa_deep.context import _slot

    ids = _ids(conn, jid)
    ph = ",".join("?" * len(ids))
    group: list[GroupMsg] = []
    gchats = [r[0] for r in conn.execute(
        f"SELECT DISTINCT chat_jid FROM wa_messages WHERE chat_jid LIKE '%@g.us' AND from_me = 0 AND sender_jid IN ({ph})", ids)]
    for g in gchats:
        rows = conn.execute("SELECT sender_jid, from_me, timestamp, text, type FROM wa_messages WHERE chat_jid = ? ORDER BY timestamp, rowid",
                            (g,)).fetchall()
        prev = None
        for r in rows:
            text, is_text = _slot(r)
            mine = not r["from_me"] and r["sender_jid"] in ids
            if mine and is_text:
                ok = prev is not None and not prev[0] and int(r["timestamp"] or 0) - prev[1] <= GROUP_GAP_S
                group.append(GroupMsg(int(r["timestamp"] or 0), text, prev[2] if ok else ""))
            if is_text:
                prev = (mine, int(r["timestamp"] or 0), text)
    group.sort(key=lambda g: g.ts)
    ref: Counter = Counter()
    for (t,) in conn.execute(f"SELECT text FROM wa_messages WHERE text IS NOT NULL AND text != '' AND NOT (from_me = 0 AND sender_jid IN ({ph}))"
                             f" AND chat_jid != ?", (*ids, jid)):
        ref.update(w.lower() for w in _TOK.findall(t))
    return Extra(group=group, ref=ref, neighbours=_neighbours(conn, jid) if neighbours else [])


def _neighbours(conn, jid: str) -> list[tuple[str, list[corpus.Exchange]]]:
    """Other one-to-one chats with enough contact messages, as (label, exchanges). Ranked later against the target's style."""
    from agent.wa_deep.context import ChatContext

    out = []
    for (other,) in conn.execute("SELECT chat_jid FROM wa_messages WHERE chat_jid LIKE '%@s.whatsapp.net' AND chat_jid != ? AND from_me = 0 "
                                 "AND text IS NOT NULL AND text != '' GROUP BY chat_jid HAVING COUNT(*) >= ?", (jid, NEIGHBOUR_MIN)):
        ctx = ChatContext.load(conn, other, persist=False)
        out.append((f"n{len(out) + 1}", corpus.exchanges(ctx)))
    return out


def closest_neighbours(ex: Extra, target: dict, k: int = 2) -> list[list[corpus.Exchange]]:
    """The k neighbour corpora whose reply style is closest to the target's measured style."""
    scored = []
    for _, exs in ex.neighbours:
        replies = [e.reply for e in exs]
        f = style.features([t for r in replies for t in r], [len(r) for r in replies])
        scored.append((style.distance(f, target)[0], exs))
    return [exs for _, exs in sorted(scored, key=lambda x: x[0])[:k]]


def group_exchanges(msgs: list[GroupMsg]) -> list[corpus.Exchange]:
    """Group replies with a fresh stimulus by someone else, as exchanges (n=0: they are not part of this chat's numbering)."""
    return [corpus.Exchange(stimulus=(g.prev[:300],), reply=(g.text,), n=0, context=(("group", "[Gruppenchat]"),)) for g in msgs if g.prev]


def idiolect(texts: list[str], ref: Counter, *, min_ref: int | None = None, std_min: int | None = None) -> dict:
    """Spelling habits: {standard: (variant, share)} for words the person writes differently from how everyone else writes them, plus
    elongation ("jaaa"). A variant counts when the person uses it at least twice, others almost never do, and it is one edit, or a
    missing space, away from a very frequent standard word (std_min: keeps names and rare real words from being "corrected")."""
    total = sum(ref.values())
    min_ref = min_ref or max(3, total // 10000)              # real DB: ~300k tokens -> 30 / 150
    std_min = std_min or max(5, total // 2000)
    low = [t.lower() for t in texts]
    mine = Counter(w for t in low for w in _TOK.findall(t))
    common = {w for w, c in ref.items() if c >= min_ref}
    frequent = {w for w, c in ref.items() if c >= std_min}
    subs: dict[str, tuple[str, float]] = {}
    for w, c in mine.most_common():
        if c < 2 or w in common or len(w) < 2 or ref.get(w, 0) > 3:
            continue
        std = _standard(w, frequent, ref)
        if not std or std in subs:
            continue
        n_std = sum(len(re.findall(rf"\b{re.escape(std)}\b", t)) for t in low)
        share = c / (c + n_std)
        if share >= 0.34:
            subs[std] = (w, round(share, 2))
        if len(subs) >= 20:
            break
    elong = sum(bool(_ELONG.search(t)) for t in texts) / max(len(texts), 1)
    return {"subs": subs, "elongation": round(elong, 2)}


def _standard(w: str, common: set[str], ref: Counter) -> str | None:
    for i in range(1, len(w)):                                    # missing space: "ambesten" -> "am besten"
        a, b = w[:i], w[i:]
        if a in common and b in common and len(a) > 1 and len(b) > 2:
            return f"{a} {b}"
    best = None
    for cand in _edits1(w):                                       # one edit: "nd" -> "und", "wiso" -> "wieso"
        if cand in common and (best is None or ref[cand] > ref[best]):
            best = cand
    return best


def _edits1(w: str) -> set[str]:
    letters = "abcdefghijklmnopqrstuvwxyzäöüß"
    splits = [(w[:i], w[i:]) for i in range(len(w) + 1)]
    return ({a + b[1:] for a, b in splits if b} | {a + c + b for a, b in splits for c in letters}
            | {a + c + b[1:] for a, b in splits if b for c in letters} | {a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1})


def idiolect_text(idio: dict) -> str:
    if not idio.get("subs") and idio.get("elongation", 0) < 0.05:
        return ""
    lines = [f"- writes '{v}' instead of '{s}' ({share:.0%} of the time)" for s, (v, share) in idio["subs"].items()]
    if idio.get("elongation", 0) >= 0.05:
        lines.append(f"- stretches words ('jaaa', 'neee') in {idio['elongation']:.0%} of messages")
    return "\n".join(lines)


def enforce(lines: list[str], real: dict, idio: dict | None = None, seed: str = "") -> list[str]:
    """Deterministic style pass over a generated reply: the habits the model is told about are applied for sure, at the measured
    rates (spelling variants, lowercase, final full stop, signature emoji). The model writes WHAT is said; this fixes HOW it looks."""
    rng = random.Random(seed or "|".join(lines))
    out = []
    for ln in lines:
        for std, (var, share) in (idio or {}).get("subs", {}).items():
            if rng.random() < share:
                ln = re.sub(rf"(?i)\b{re.escape(std)}\b", lambda m: var if m.group(0)[0].islower() else var[:1].upper() + var[1:], ln)
        if real.get("all_lower", 0) >= 0.8:
            ln = ln.lower()
        elif real.get("lower_start", 0) >= 0.8 and ln[:1].isupper():
            ln = ln[:1].lower() + ln[1:]
        if real.get("ends_with_period", 1) <= 0.1 and ln.endswith(".") and not ln.endswith(".."):
            ln = ln[:-1]
        out.append(ln)
    laugh = real.get("top_laugh") or []
    if out and laugh and real.get("laugh_rate", 0) >= 0.6 and not any(style.lexicon._LAUGH.search(x) for x in out):
        out[-1] = f"{out[-1]} {laugh[0]}"
    emo = real.get("top_emoji") or []
    if out and emo and real.get("emoji_rate", 0) >= 0.6 and not any(style.lexicon._EMOJI.search(x) for x in out):
        out[-1] = f"{out[-1]} {emo[0]}"
    return out
