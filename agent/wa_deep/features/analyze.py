"""wa analyze: structured whole-chat understanding (themes, what matters, expression, arcs, shifts, open threads, entities)
and epoch labels. Single pass when the chat fits, map-reduce otherwise. Everything verified."""
from __future__ import annotations

from agent.wa_deep import cache, enrich, mapreduce, prompts, verify
from agent.wa_deep.findings import chat_json, parse_findings
from agent.wa_deep.signals import aggregate

SECTIONS = ("themes", "what_matters", "expression", "dynamics", "arcs", "shifts", "open_threads", "entities")
TASK = ("Understand this chat deeply. Findings per section: themes (recurring themes), what_matters (what each person returns to unprompted), "
        "expression (how each person expresses things: directness, humour, hedging, affection, annoyance), arcs (emotional turning points), "
        "shifts (concrete before/after contrasts), open_threads (unfinished topics, unanswered questions, open promises), entities "
        "(songs, people, places, events mentioned), dynamics (what happens BETWEEN the two people as observable sequences, named with "
        "established communication-research concepts only where the messages show them: bids for attention or connection and whether the "
        "other turns toward, away or against them; repair attempts after tension and whether they land; pursue-withdraw (one presses, the "
        "other answers less or later); reciprocity of disclosure and effort; how disagreements escalate or settle; who carries the "
        "conversation and when that changes. Always both directions, always over time: say in which period a pattern holds and when "
        "it changes, never a verdict on the relationship). Give 3+ evidence items spread over time for each themes/expression/dynamics finding. "
        "Separate 'stated' from 'interpretation'; every interpretation needs an alternative reading.")
EPOCH_TASK = ("TASK: label the epochs of this chat. For each epoch (metrics given) return JSON {\"epochs\": [{\"epoch\": \"E1\", \"tone\": \"..\", "
              "\"closeness\": \"distant|neutral|warm|very close|unclear\", \"what_changed\": \"..\", \"alternative\": \"..\", "
              "\"evidence\": [{\"msg_id\": \"m1\", \"from\": \"..\", \"to\": \"..\"}]}]}. These are interpretations; use the measured signals as hints only.")


def epoch_labels(ctx, llm, cfg, eps, sheet, lang="German") -> list[dict]:
    if not eps:
        return []
    obj = chat_json(llm, [{"role": "system", "content": prompts.system(EPOCH_TASK, lang)},
                          {"role": "user", "content": f"CHAT:\n{ctx.transcript()}\n\nEPOCH METRICS:\n{sheet}"}]) if ctx.fits_whole() else None
    out = []
    for e in (obj or {}).get("epochs", []) if isinstance(obj, dict) else []:
        fs, _ = parse_findings({"findings": [{"claim": e.get("what_changed") or e.get("tone") or "epoch", "class": "interpretation",
                                              "alternative": e.get("alternative", "other readings possible"), "evidence": e.get("evidence", [])}]})
        if not fs:
            continue
        kept, _, _ = verify.verify_findings(ctx, fs, fuzzy_min=cfg["fuzzy_min"])
        out.append({"epoch": e.get("epoch"), "tone": str(e.get("tone", "")), "closeness": str(e.get("closeness", "unclear")),
                    "what_changed": str(e.get("what_changed", "")), "cards": [enrich.card(ctx, x, 2, 2, False) for k in kept for x in k.evidence]})
    return out


def run(conn, ctx, llm, cfg: dict, *, sig: dict, use_cache: bool = True, lang: str = "German",
        progress=None, counter_fn=None, lint_fn=None) -> dict:
    if use_cache:
        state, payload = cache.get(conn, ctx, "analyze", model=cfg["model"])
        if state == "fresh":
            return {**payload, "cached": True}
    if ctx.fits_whole(cfg["num_ctx"], reserve=cfg["output_reserve"], margin=cfg["fit_margin"]):
        msgs = [{"role": "system", "content": prompts.system(TASK, lang)},
                {"role": "user", "content": f"CHAT (the user is '{ctx.me}', the other person is '{ctx.other}'):\n{ctx.transcript()}\n\n"
                                            f"MEASURED SIGNALS (hints):\n{sig['sheet']}"},
                {"role": "user", "content": "Return JSON {\"findings\": [{\"id\":..., \"section\":..., \"claim\":..., \"class\":..., \"confidence\":..., "
                                            "\"alternative\":..., \"evidence\":[{\"msg_id\":..., \"from\":..., \"to\":...}]}]}"}]
        obj = chat_json(llm, msgs)
        fs, problems = parse_findings(obj if obj is not None else {})
        for f, raw in zip(fs, [x for x in (obj or {}).get("findings", []) if isinstance(x, dict) and x.get("claim")]):
            f.extra["section"] = str(raw.get("section") or "themes")
        kept, withdrawn, stats = verify.verify_findings(ctx, fs, fuzzy_min=cfg["fuzzy_min"], quote_mode=cfg["quote_mode"])
        mr = {"findings": kept, "withdrawn": withdrawn, "sections": {}, "stats": stats, "slices": 1, "computed": 1, "cached": 0}
    else:
        mr = mapreduce.run(conn, ctx, TASK, llm, cfg, max_tokens=cfg["num_ctx"] // 3, lang=lang, progress=progress)
    kept, withdrawn = mr["findings"], mr["withdrawn"]
    if counter_fn:
        kept, changed = counter_fn(ctx, kept)
        withdrawn = withdrawn + [f for f in changed if f not in withdrawn]
    sections: dict[str, list] = {s: [] for s in SECTIONS}
    for f in kept:
        d = f.to_dict()
        d["claim"] = lint_fn(f.claim) if lint_fn else f.claim
        d["cards"] = [enrich.card(ctx, e, cfg["context_before"], cfg["context_after"]) for e in f.evidence]
        d["evidence"] = [{"msg_id": e.msg_id, "verdict": e.verdict} for e in f.evidence]
        sections.setdefault(f.extra.get("section", "themes"), []).append(d)
    result = {"sections": sections, "section_text": mr["sections"], "epochs": epoch_labels(ctx, llm, cfg, sig["epochs"], sig["sheet"], lang),
              "withdrawn": [{"id": f.id, "claim": f.claim, "flags": f.flags} for f in withdrawn], "stats": mr["stats"], "slices": mr["slices"],
              "map_computed": mr["computed"], "map_cached": mr["cached"], "signals_note": sig.get("note", ""),
              "disclaimer": prompts.DISCLAIMER, "cached": False}
    if use_cache:
        cache.put(conn, ctx, "analyze", result, model=cfg["model"], think=cfg["think"])
    return result
