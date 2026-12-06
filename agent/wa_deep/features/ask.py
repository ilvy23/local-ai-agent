"""wa ask: grounded Q&A over the WHOLE chat (single pass when it fits). Layout is cache-friendly: system, transcript, question LAST."""
from __future__ import annotations

from agent.wa_deep import cache, enrich, llm_gate, prompts, verify
from agent.wa_deep.findings import chat_json, parse_findings

CONTRACT = (
    "TASK: answer the user's question from the chat. Return JSON only: {\"answer\": \"3-8 sentences\", \"findings\": [{\"id\": \"f1\", "
    "\"claim\": \"...\", \"class\": \"stated|interpretation\", \"confidence\": \"low|medium|high\", \"alternative\": \"other plausible reading "
    "(required for interpretation)\", \"who\": \"me|them|both\", \"evidence\": [{\"msg_id\": \"m412\", \"from\": \"..\", \"to\": \"..\"}]}], "
    "\"not_found\": [\"parts of the question the chat does not answer\"]}. 'stated' = a message literally says it; 'interpretation' = inference."
)


def plan(ctx, cfg: dict) -> dict:
    est = llm_gate.estimate(ctx.tokens())
    return {"messages": len(ctx), "tokens": ctx.tokens(), "fits_whole": ctx.fits_whole(cfg["num_ctx"], reserve=cfg["output_reserve"], margin=cfg["fit_margin"]),
            "minutes": est["minutes"]}


def build_messages(ctx, question: str, sheet: str = "", lang: str = "German") -> list[dict]:
    transcript = f"CHAT (the user is '{ctx.me}', the other person is '{ctx.other}'):\n{ctx.transcript()}"
    if sheet:
        transcript += f"\n\nMEASURED SIGNALS (hints about text, not about the person):\n{sheet}"
    return [{"role": "system", "content": prompts.system(CONTRACT, lang)},
            {"role": "user", "content": transcript},
            {"role": "user", "content": f"QUESTION: {question}"}]            # question last: the transcript prefix stays cacheable


def run(conn, ctx, question: str, llm, cfg: dict, *, sheet: str = "", fast: bool = False, counter_fn=None, lint_fn=None,
        use_cache: bool = True, lang: str = "German") -> dict:
    params = {"q": question, "mode": cfg["quote_mode"]}
    if use_cache:
        state, payload = cache.get(conn, ctx, "ask", params=params, model=cfg["model"])
        if state == "fresh":
            return {**payload, "cached": True}
    est = ctx.tokens()
    msgs = build_messages(ctx, question, sheet, lang)
    obj = chat_json(llm, msgs)
    usage = getattr(llm, "last_usage", {}) or {}
    if llm_gate.overflow(usage, est, cfg["num_ctx"]):
        return {"error": "context overflow: the server read fewer tokens than sent, answer discarded (use --since or map-reduce)", "findings": []}
    if usage.get("prompt_eval_count"):
        cache.save_token_ratio(conn, cfg["model"], est, usage["prompt_eval_count"])
    if not isinstance(obj, dict):
        from pathlib import Path

        from agent.wa_deep import findings as F

        dump = Path.home() / ".cache" / "nightage" / "wa_deep_bad_json.txt"
        dump.parent.mkdir(parents=True, exist_ok=True)
        dump.write_text(F.LAST_RAW or "", encoding="utf-8")
        return {"error": f"model returned no valid JSON (raw answer saved to {dump})", "findings": []}
    findings, problems = parse_findings(obj)
    for f, raw in zip(findings, [x for x in obj.get("findings", []) if isinstance(x, dict) and x.get("claim")]):
        if raw.get("who") in ("me", "them"):
            f.extra["who"] = raw["who"]

    def repair(items):
        r = chat_json(llm, msgs + [{"role": "user", "content": "These citations do not exist in the chat. For each finding give the correct "
                                    "evidence ids (same format) or omit it to withdraw the claim. JSON: [{\"finding\": \"f1\", \"evidence\": [...]}]\n"
                                    + str(items)}])
        return r if isinstance(r, list) else (r or {}).get("fixes", []) if isinstance(r, dict) else []

    kept, withdrawn, stats = verify.verify_findings(ctx, findings, fuzzy_min=cfg["fuzzy_min"], quote_mode=cfg["quote_mode"], repair=repair)
    notes = []
    if counter_fn is not None and not fast:
        kept, changed = counter_fn(ctx, kept)
        withdrawn += [f for f in changed if f not in withdrawn]
    else:
        notes.append("counter-check skipped (--fast)" if fast else "counter-check not run")
    out_findings = []
    for f in kept:
        d = f.to_dict()
        d["claim"] = lint_fn(f.claim) if lint_fn else f.claim
        d["cards"] = [enrich.card(ctx, e, cfg["context_before"], cfg["context_after"]) for e in f.evidence]
        d["evidence"] = [{"msg_id": e.msg_id, "verdict": e.verdict, "ratio": e.ratio} for e in f.evidence]
        d["rejected"] = []
        out_findings.append(d)
    result = {"question": question, "answer": lint_fn(str(obj.get("answer", ""))) if lint_fn else str(obj.get("answer", "")),
              "findings": out_findings, "withdrawn": [{"id": f.id, "claim": f.claim, "flags": f.flags} for f in withdrawn],
              "not_found": [str(x) for x in obj.get("not_found", []) if x], "stats": stats, "problems": problems, "notes": notes,
              "disclaimer": prompts.DISCLAIMER, "fast": fast, "usage": usage, "cached": False}
    if use_cache:
        cache.put(conn, ctx, "ask", result, params=params, model=cfg["model"], think=cfg["think"], tokens_in=usage.get("prompt_eval_count", 0),
                  tokens_out=usage.get("eval_count", 0))
    return result


def render_text(res: dict, dim: bool = True) -> str:
    if res.get("error"):
        return f"ERROR: {res['error']}"
    out = [res["answer"], ""]
    for f in res["findings"]:
        out.append(f"[{f['cls']}/{f['confidence']}] {f['claim']}" + (f"  (alt: {f['alternative']})" if f.get("alternative") else ""))
        for c in f["cards"]:
            for b in c["before"][-2:]:
                out.append(f"    {b['date']} {b['who']}: {b['text']}")
            out.append(f"  > {c['date']} {c['weekday']} {c['time']} {c['who']}: \"{c['quote']}\"  [{c['verdict']}]")
            for a in c["after"][:2]:
                out.append(f"    {a['date']} {a['who']}: {a['text']}")
            st = c.get("state", {})
            out.append("    state then: " + ("unknown (too few messages)" if st.get("state") == "unknown" else
                                             f"{st.get('per_day', 0):.1f} msgs/day, share me {st.get('share_me', 0):.0%}"))
    if res["withdrawn"]:
        out.append(f"\nCould not be verified (not shown as evidence): {len(res['withdrawn'])} claim(s)")
    for n in res["not_found"]:
        out.append(f"Not answered by the chat: {n}")
    out += ["", res["stats"]["line"] + ("; " + "; ".join(res["notes"]) if res["notes"] else ""), res["disclaimer"]]
    return "\n".join(out)
