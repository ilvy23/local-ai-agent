"""Mandatory self-check: try to refute every claim before it is printed. Deterministic triage and counter-retrieval, one
adversary call per batch on the same transcript prefix, verdicts applied in code (max one rewrite, no loops)."""
from __future__ import annotations

import re

from agent.wa_deep import prompts, research_notes, verify
from agent.wa_deep.findings import Evidence, Finding, chat_json, evidence_from

UNIVERSAL = re.compile(r"(?i)\b(never|always|all|none|every|everyone|nobody|no one|only|nie|niemals|immer|alle|alles|keine?[rsmn]?|niemand|jede[rsmn]?|nur|stets|ständig)\b")
CONTRAST = re.compile(r"(?i)\b(aber|doch|but|however|trotzdem|nicht|kein|not|nie|never)\b")
_W = re.compile(r"[a-zäöüß]{4,}")


def classify(f: Finding, entities: list[str] | None = None) -> str:
    c = f.claim
    low = c.lower()
    if f.extra.get("world") or any(e.lower() in low for e in (entities or []) if len(e) > 3) and re.search(r"(?i)\b(slow|fast|genre|album|song|lied|band|langsam|schnell|ballad)", c):
        return "world_fact"
    if UNIVERSAL.search(c):
        return "universal"
    if re.search(r"\b\d+\b", c) and f.cls == "stated" and re.search(r"(?i)\b(mal|times|messages|nachrichten|tage|days|uhr)\b", c):
        return "chat_fact"
    return "quote_fact" if f.cls == "stated" else "interpretation"


def candidates(ctx, f: Finding, limit: int = 6) -> list[int]:
    """Lexical counter-retrieval, no LLM: messages sharing >= 2 key terms with the claim that carry a contrast marker, plus
    the nearest messages outside the cited date range."""
    terms = {w for w in _W.findall(f.claim.lower())} - verify.STOP
    cited = {e.n for e in f.evidence}
    scored = []
    for m in ctx.msgs:
        if not m.is_text or m.n in cited:
            continue
        low = set(_W.findall(m.text.lower()))
        s = len(terms & low)
        if s >= 2 or (s >= 1 and CONTRAST.search(m.text)):
            scored.append((s + (1 if CONTRAST.search(m.text) else 0), -m.n, m.n))
    return [n for _, _, n in sorted(scored, reverse=True)[:limit]]


TASK = ("TASK: try to REFUTE each claim. For each, look at the claim, its evidence, the counter-candidates (message ids with context) and the "
        "research notes, then decide: supported | partly | contradicted | unsupported. List counter-examples as evidence items. "
        "For 'partly'/'contradicted' you may give one qualified rewrite of the claim. JSON: {\"verdicts\": [{\"id\": \"f1\", \"verdict\": \"...\", "
        "\"counter\": [{\"msg_id\": \"m1\", \"from\": \"..\", \"to\": \"..\"}], \"qualified\": \"...\"}]}. A world fact (about songs, bands, events) "
        "is only supported by a research note, never by your memory.")


def adversary(ctx, llm, claims: list[tuple[Finding, str, list[int]]], notes: dict[str, list[dict]], lang: str = "German") -> dict[str, dict]:
    out: dict[str, dict] = {}
    for i in range(0, len(claims), 10):
        batch = claims[i:i + 10]
        lines = []
        for f, kind, cand in batch:
            ev = "; ".join(f"{e.msg_id}: {e.quote[:100]!r}" for e in f.evidence)
            cx = "; ".join(f"{ctx.get(n).mid}: {ctx.get(n).text[:100]!r}" for n in cand if ctx.get(n))
            lines.append(f"{f.id} [{kind}] CLAIM: {f.claim}\n  evidence: {ev}\n  counter-candidates: {cx or 'none'}")
        note_txt = "\n".join(f"{e}: {n['claim']} (source {n['source_url']})" for e, ns in notes.items() for n in ns) or "no research notes"
        obj = chat_json(llm, [{"role": "system", "content": prompts.system(TASK, lang)},
                              {"role": "user", "content": f"CHAT:\n{ctx.transcript()}"},
                              {"role": "user", "content": "\n".join(lines) + f"\n\nRESEARCH NOTES:\n{note_txt}"}])
        for v in (obj or {}).get("verdicts", []) if isinstance(obj, dict) else []:
            if isinstance(v, dict) and v.get("id"):
                out[str(v["id"])] = v
    return out


def make_counter_fn(llm, cfg: dict, *, conn=None, entities: list[str] | None = None, lang: str = "German"):
    """-> fn(ctx, findings) -> (kept, changed). `changed` are removed or modified findings, listed in the report."""
    def fn(ctx, kept: list[Finding]):
        entities_ = entities or []
        notes = {e: research_notes.get(conn, e) for e in entities_} if conn is not None else {}
        triaged = []
        for f in kept:
            kind = classify(f, entities_)
            f.extra["claim_kind"] = kind
            if kind in ("universal", "world_fact", "chat_fact") or f.cls == "interpretation":
                triaged.append((f, kind, candidates(ctx, f)))
        verdicts = adversary(ctx, llm, triaged, {e: n for e, n in notes.items() if n}, lang) if triaged else {}
        out, changed = [], []
        has_note = any(notes.values())
        for f in kept:
            kind = f.extra.get("claim_kind")
            v = verdicts.get(f.id)
            if kind == "world_fact" and not has_note:
                f.flags.append("unchecked")
                if UNIVERSAL.search(f.claim):
                    f.flags.append("withdrawn:unsupported_world_fact")
                    changed.append(f)
                    continue
            if not v:
                out.append(f)
                continue
            counter = []
            for c in v.get("counter") or []:
                e = evidence_from(c)
                if e:
                    verify.verify_evidence(ctx, e, fuzzy_min=cfg["fuzzy_min"])
                    if e.verdict != "unverified":
                        counter.append(e)
            f.extra["counter_evidence"] = [{"msg_id": e.msg_id, "quote": e.quote} for e in counter]
            verdict = str(v.get("verdict", "supported")).lower()
            if verdict in ("contradicted", "unsupported") or verdict == "partly" and False:
                q = str(v.get("qualified") or "").strip()
                if verdict == "contradicted" and q and counter:           # one rewrite round: qualified form keeps the original evidence
                    f.extra["original_claim"], f.claim = f.claim, q
                    f.flags.append("rewritten_after_counter_check")
                    f.extra["exceptions"] = f.extra["counter_evidence"]
                    out.append(f)
                    changed.append(f)
                else:
                    f.flags.append(f"withdrawn:{verdict}")
                    changed.append(f)
                continue
            if verdict == "partly":
                order = ["low", "medium", "high"]
                f.confidence = order[max(0, order.index(f.confidence) - 1)] if f.confidence in order else f.confidence
                f.extra["exceptions"] = f.extra["counter_evidence"]
                f.flags.append("partly_after_counter_check")
                changed.append(f)
            else:
                f.flags.append("survived_counter_check")
            out.append(f)
        return out, changed
    return fn
