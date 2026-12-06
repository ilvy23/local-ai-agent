"""Quote verification. The engine, not the model, owns the quoted text: every evidence item ends up carrying the REAL
DB text of the cited message (or an exact span of it); anything that cannot be matched goes to `rejected`."""
from __future__ import annotations

import difflib
import re
import unicodedata

from agent.wa_deep.context import ChatContext, day_of, parse_mid, weekday_of
from agent.wa_deep.findings import Evidence, Finding

_ZW = {0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF}
_PUNCT = str.maketrans({"‘": "'", "’": "'", "‚": "'", "“": '"', "”": '"', "„": '"', "–": "-", "—": "-", "…": "..."})
_WORD = re.compile(r"\w+", re.UNICODE)
STOP = set("der die das und ist ich du er sie es wir ihr ein eine nicht mit auf the a an and is i you he she it we they of to in for on that this".split())


def norm_map(text: str) -> tuple[str, list[int]]:
    """Normalised text plus, for each normalised char, the index of its source char in `text`."""
    out: list[str] = []
    idx: list[int] = []
    space = False
    for i, ch in enumerate(text or ""):
        if ord(ch) in _ZW or 0xFE00 <= ord(ch) <= 0xFE0F:
            continue
        ch = ch.translate(_PUNCT)
        for c in unicodedata.normalize("NFKC", ch).casefold():
            if c.isspace():
                if not space and out:
                    out.append(" ")
                    idx.append(i)
                space = True
            else:
                out.append(c)
                idx.append(i)
                space = False
    while out and out[-1] == " ":
        out.pop()
        idx.pop()
    return "".join(out), idx


def norm(text: str) -> str:
    return norm_map(text)[0]


def _orig_span(idx: list[int], a: int, b: int, text: str) -> tuple[int, int]:
    return idx[a], min(len(text), idx[b - 1] + 1)


def _content_words(s: str) -> set[str]:
    return {w for w in _WORD.findall(s) if w not in STOP and len(w) > 2}


def _best_fuzzy(q: str, t: str) -> tuple[float, int, int]:
    """Best alignment of q inside t: (ratio, start, end) over sliding windows of len(q) +/- 20%."""
    if not q or not t:
        return 0.0, 0, 0
    best = (0.0, 0, 0)
    lo, hi = max(1, int(len(q) * 0.8)), max(1, int(len(q) * 1.2))
    step = max(1, len(q) // 6)
    for w in sorted({lo, len(q), hi}):
        for s in range(0, max(1, len(t) - w + 1), step):
            seg = t[s:s + w]
            r = difflib.SequenceMatcher(None, q, seg, autojunk=False).ratio()
            if r > best[0]:
                best = (r, s, s + len(seg))
        if len(t) <= w:
            break
    return best


def _match_in(q: str, text: str, fuzzy_min: float) -> tuple[str, float, tuple[int, int]] | None:
    """Try exact, fragments, fuzzy of normalised quote q in one message text. -> (verdict, ratio, orig_span)"""
    nt, idx = norm_map(text)
    if not q or not nt:
        return None
    a = nt.find(q)
    if a >= 0:
        return "exact", 1.0, _orig_span(idx, a, a + len(q), text)
    if ".." in q:
        parts = [p.strip(" .") for p in re.split(r"\.{2,}", q) if p.strip(" .")]
        pos, first, last = 0, None, 0
        for p in parts:
            k = nt.find(p, pos)
            if k < 0:
                break
            first = k if first is None else first
            pos = last = k + len(p)
        else:
            if parts:
                return "exact_fragments", 1.0, _orig_span(idx, first, last, text)
    r, s, e = _best_fuzzy(q, nt)
    if r >= fuzzy_min and e > s:
        return "fuzzy", r, _orig_span(idx, s, e, text)
    return None


def _classify_fuzzy(q: str, matched: str, ratio: float) -> str:
    """Typo-level differences stay `fuzzy`; a quote whose content words are not in the matched span is a paraphrase."""
    return "fuzzy" if ratio >= 0.93 or _content_words(q) <= _content_words(norm(matched)) else "paraphrase"


def _fill(ev: Evidence, m, verdict: str, ratio: float, span, flags=()) -> Evidence:
    ev.verdict, ev.ratio, ev.n, ev.ts, ev.from_me = verdict, round(ratio, 3), m.n, m.ts, m.from_me
    ev.msg_id = m.mid
    ev.span = span
    ev.quote = m.text[span[0]:span[1]] if span else m.text
    ev.flags = list(flags)
    return ev


def _anchor(ev: Evidence, m) -> tuple[int, int] | None:
    """Cut the span between the anchor words out of the DB text. Both anchors empty = whole message."""
    text = m.text
    if not ev.anchor_from and not ev.anchor_to:
        return (0, len(text))
    nt, idx = norm_map(text)
    a = nt.find(norm(ev.anchor_from)) if ev.anchor_from else 0
    if a < 0:
        return None
    if ev.anchor_to:
        tq = norm(ev.anchor_to)
        b = nt.find(tq, a)
        if b < 0:
            return None
        end = b + len(tq)
    else:
        end = min(len(nt), a + len(norm(ev.anchor_from)))
    return _orig_span(idx, a, end, text)


def verify_evidence(ctx: ChatContext, ev: Evidence, *, fuzzy_min: float = 0.80, quote_mode: str = "anchors",
                    _index: dict | None = None) -> Evidence:
    n = parse_mid(ev.msg_id)
    m = ctx.get(n) if n else None
    anchored = bool(ev.anchor_from or ev.anchor_to) or not ev.model_quote
    if anchored:                                                 # anchor mode: the model never retyped anything
        if m is None:
            ev.verdict = "unverified"
            return ev
        span = _anchor(ev, m)
        if span is None:
            ev.verdict = "unverified"
            return ev
        return _fill(ev, m, "anchor" if (ev.anchor_from or ev.anchor_to) else "whole", 1.0, span)
    q = norm(ev.model_quote)
    if not q:
        ev.verdict = "unverified"
        return ev

    def attempt(msg, flag=()):
        r = _match_in(q, msg.text, fuzzy_min)
        if not r:
            return None
        verdict, ratio, span = r
        flags = list(flag)
        if verdict == "fuzzy":
            verdict = _classify_fuzzy(q, msg.text[span[0]:span[1]], ratio)
            if verdict == "paraphrase":
                flags.append("model_paraphrased")
        return _fill(ev, msg, verdict, ratio, span, flags)

    if m is not None and (res := attempt(m)):
        return res
    if n is not None:                                            # neighbour: ID off by a little
        for d in (1, -1, 2, -2, 3, -3):
            nb = ctx.get(n + d)
            if nb is not None and (res := attempt(nb, ["id_corrected"])):
                res.verdict = "neighbour" if res.verdict in ("exact", "exact_fragments", "fuzzy") else res.verdict
                return res
    hits = [x for x in ctx.msgs if x.is_text and q in norm(x.text)]                     # relocated, exact anywhere
    if not hits and len(q) >= 12:
        wt = _trigrams(q)
        for x in ctx.msgs:
            if x.is_text and wt & _trigrams(norm(x.text)) and (r := _match_in(q, x.text, fuzzy_min)):
                hits.append(x)
    if hits:
        pick = min(hits, key=lambda x: abs(x.n - (n or 0)))
        res = attempt(pick, ["relocated"] + (["ambiguous"] if len(hits) > 1 else []))
        if res:
            res.verdict = "relocated" if res.verdict in ("exact", "exact_fragments", "fuzzy") else res.verdict
            return res
    ev.verdict = "unverified"
    return ev


def _trigrams(s: str) -> set:
    w = _WORD.findall(s)
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)} or set(w)


# ------------------------------------------------------------------ claim-level checks
_WEEKDAYS = {"montag": 0, "dienstag": 1, "mittwoch": 2, "donnerstag": 3, "freitag": 4, "samstag": 5, "sonntag": 6,
             "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6}
_ISO = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def stray_dates(claim: str, evidence: list[Evidence]) -> list[str]:
    """ISO dates or weekday names in the claim that match none of its verified messages."""
    days = {day_of(e.ts) for e in evidence if e.ts}
    wds = {__import__("datetime").datetime.fromtimestamp(e.ts).weekday() for e in evidence if e.ts}
    bad = [d for d in _ISO.findall(claim) if d not in days]
    low = claim.lower()
    bad += [w for w, k in _WEEKDAYS.items() if re.search(rf"\b{w}\b", low) and k not in wds]
    return bad


def speaker_mismatch(claim_who: str | None, evidence: list[Evidence]) -> bool:
    """claim_who 'me'|'them': every verified evidence message must be from that side."""
    if claim_who not in ("me", "them"):
        return False
    return any(e.from_me is not None and e.from_me != (claim_who == "me") for e in evidence)


def verify_findings(ctx: ChatContext, findings: list[Finding], *, fuzzy_min: float = 0.80, quote_mode: str = "anchors",
                    repair=None) -> tuple[list[Finding], list[Finding], dict]:
    """-> (kept, withdrawn, stats). `repair(list[dict]) -> list[dict]` is called at most once with the failed items
    ({finding, claim, bad:[{msg_id, quote}]}) and returns [{finding, evidence:[...]}] or [] ; results are re-verified, then frozen."""
    from agent.wa_deep.findings import evidence_from

    def run(f: Finding) -> None:
        good, bad = [], []
        for e in f.evidence:
            verify_evidence(ctx, e, fuzzy_min=fuzzy_min, quote_mode=quote_mode)
            (bad if e.verdict == "unverified" else good).append(e)
        f.evidence, f.rejected = good, f.rejected + bad
        if any(e.verdict == "paraphrase" for e in good) and "paraphrase" not in f.flags:
            f.flags.append("paraphrase")
        if stray := stray_dates(f.claim, good):
            f.flags.append("date_mismatch:" + ",".join(stray))
        who = f.extra.get("who")
        if speaker_mismatch(who, good):
            f.flags.append("speaker_mismatch")

    for f in findings:
        run(f)
    failed = [f for f in findings if f.rejected and not f.evidence or "speaker_mismatch" in f.flags]
    if repair and failed:
        asked = [{"finding": f.id, "claim": f.claim, "bad": [{"msg_id": e.msg_id, "quote": e.model_quote} for e in f.rejected]} for f in failed]
        fixes = {d.get("finding"): d for d in (repair(asked) or []) if isinstance(d, dict)}
        for f in failed:
            d = fixes.get(f.id)
            if not d:
                continue
            f.flags = [x for x in f.flags if x != "speaker_mismatch"]
            f.rejected = []
            f.evidence = [e for e in (evidence_from(x) for x in d.get("evidence") or []) if e]
            run(f)
    kept, withdrawn = [], []
    for f in findings:
        hard = "speaker_mismatch" in f.flags
        (withdrawn if (not f.evidence or hard) else kept).append(f)
    allev = [e for f in findings for e in f.evidence + f.rejected]
    counts: dict[str, int] = {}
    for e in allev:
        counts[e.verdict] = counts.get(e.verdict, 0) + 1
    ok = sum(v for k, v in counts.items() if k != "unverified")
    stats = {"evidence_total": len(allev), "verified": ok, "by_verdict": counts, "withdrawn": len(withdrawn),
             "paraphrased": counts.get("paraphrase", 0),
             "line": f"verified {ok}/{len(allev)} evidence items, {len(withdrawn)} findings withdrawn"}
    return kept, withdrawn, stats
