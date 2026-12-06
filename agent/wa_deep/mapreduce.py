"""Map-reduce over a chat that does not fit one window: slices with overlap and GLOBAL ids, per-slice cache, merge-dedupe,
verify BEFORE reduce (the reduce step only ever sees verified evidence)."""
from __future__ import annotations

import difflib
import hashlib

from agent.wa_deep import cache, enrich, prompts, verify
from agent.wa_deep.context import fp_hash
from agent.wa_deep.findings import Finding, chat_json, parse_findings

MAP_TASK = ("TASK (map stage): extract everything relevant to the task below from THIS part of the chat as JSON "
            "{{\"findings\": [{{\"id\": \"f1\", \"section\": \"...\", \"claim\": \"...\", \"class\": \"stated|interpretation\", \"confidence\": "
            "\"low|medium|high\", \"alternative\": \"...\", \"evidence\": [{{\"msg_id\": \"m12\", \"from\": \"..\", \"to\": \"..\"}}]}}]}}. "
            "Message ids are global; keep them.\nTask: {task}")
REDUCE_TASK = ("TASK (reduce stage): below are VERIFIED findings with ids (F1, F2, ...) in chronological order. For each section write 2-5 "
               "neutral sentences that only use these findings; end every sentence with the finding ids it relies on like [F3,F7]. "
               "JSON: {{\"sections\": {{\"<section>\": \"text\"}}}}.\nTask: {task}")


def task_hash(task: str) -> str:
    return hashlib.sha256(task.encode()).hexdigest()[:10]


def _similar(a: Finding, b: Finding) -> bool:
    ea, eb = {e.msg_id for e in a.evidence}, {e.msg_id for e in b.evidence}
    if ea & eb and a.claim and difflib.SequenceMatcher(None, a.claim.lower(), b.claim.lower()).ratio() >= 0.6:
        return True
    return difflib.SequenceMatcher(None, a.claim.lower(), b.claim.lower()).ratio() >= 0.9


def merge(findings: list[Finding]) -> list[Finding]:
    """Dedupe by claim similarity / evidence overlap, keeping the union of evidence (by message)."""
    out: list[Finding] = []
    for f in findings:
        for g in out:
            if _similar(f, g) and f.extra.get("section") == g.extra.get("section"):
                have = {e.n for e in g.evidence}
                g.evidence += [e for e in f.evidence if e.n not in have]
                break
        else:
            out.append(f)
    return out


def run(conn, ctx, task: str, llm, cfg: dict, *, max_tokens: int, lang: str = "German", progress=None) -> dict:
    """-> {findings: [Finding], sections: {name: text}, stats, slices, computed, cached}"""
    kind = f"map:{task_hash(task)}"
    slices = ctx.slices(max_tokens, cfg["overlap_pct"], cfg["overlap_min_msgs"])
    all_f: list[Finding] = []
    computed = cached = 0
    for i, sl in enumerate(slices):
        if progress:
            progress(f"map {i + 1}/{len(slices)}", i / len(slices))
        key = f"{kind}:{sl[0].n}-{sl[-1].n}"
        h = fp_hash(sl)
        got = cache.slice_get(conn, ctx.chat_jid, key, h, cfg["model"])
        if got is None:
            first, last = sl[0].n, sl[-1].n
            msgs = [{"role": "system", "content": prompts.system(MAP_TASK.format(task=task), lang)},
                    {"role": "user", "content": f"CHAT PART {i + 1}/{len(slices)} (the user is '{ctx.me}', the other person is '{ctx.other}'):\n"
                                                f"{ctx.transcript(first, last)}"}]
            obj = chat_json(llm, msgs)
            fs, _ = parse_findings(obj if obj is not None else {})
            for f, raw in zip(fs, [x for x in (obj or {}).get("findings", []) if isinstance(x, dict) and x.get("claim")]):
                f.extra["section"] = str(raw.get("section") or "general")
            got = [f.to_dict() for f in fs]
            cache.slice_put(conn, ctx.chat_jid, key, h, got, cfg["model"], len(sl))
            computed += 1
        else:
            cached += 1
        all_f += [_finding_from_dict(d) for d in got]
    merged = merge(all_f)
    kept, withdrawn, stats = verify.verify_findings(ctx, merged, fuzzy_min=cfg["fuzzy_min"], quote_mode=cfg["quote_mode"])
    kept.sort(key=lambda f: min((e.ts or 0) for e in f.evidence))
    # reduce sees verified evidence only, never raw model quotes
    lines = []
    for i, f in enumerate(kept, 1):
        ev = "; ".join(f"{e.msg_id} {e.quote[:120]!r}" for e in f.evidence[:3])
        lines.append(f"F{i} [{f.extra.get('section', 'general')}] ({f.cls}/{f.confidence}) {f.claim} | {ev}")
    sections: dict[str, str] = {}
    if lines:
        obj = chat_json(llm, [{"role": "system", "content": prompts.system(REDUCE_TASK.format(task=task), lang)},
                              {"role": "user", "content": "\n".join(lines)}])
        valid = {f"F{i}" for i in range(1, len(kept) + 1)}
        import re
        for sec, text in ((obj or {}).get("sections") or {}).items() if isinstance(obj, dict) else []:
            keep = [p for p in re.split(r"(?<=\])\s+|(?<=[.!?])\s+(?=[A-ZÄÖÜ])", str(text)) if (c := set(re.findall(r"F\d+", p))) and c <= valid]
            if keep:                                        # a sentence citing a finding that does not exist is dropped
                sections[str(sec)] = " ".join(keep)
    return {"findings": kept, "withdrawn": withdrawn, "sections": sections, "stats": stats, "slices": len(slices), "computed": computed, "cached": cached}


def _finding_from_dict(d: dict) -> Finding:
    from agent.wa_deep.findings import Evidence
    f = Finding(id=d["id"], claim=d["claim"], cls=d["cls"], confidence=d["confidence"], alternative=d["alternative"], flags=list(d.get("flags", [])),
                extra=dict(d.get("extra", {})))
    f.evidence = [Evidence(msg_id=e["msg_id"], model_quote=e.get("model_quote", ""), anchor_from=e.get("anchor_from", ""), anchor_to=e.get("anchor_to", ""))
                  for e in d["evidence"]]
    return f
