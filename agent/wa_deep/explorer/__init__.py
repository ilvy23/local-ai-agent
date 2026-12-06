"""PRIVATE friendly front door of the chat explorer (the page itself is agent/wa_deep/report/template.html).

    render(contract, out_path) -> out_path      validate_contract(contract) -> contract (raises ContractError)
    to_data(contract) -> dict                   the engine-shaped data blob (report.render.build_data layout)

`contract` is the flat, engine-independent format of contract.md (used by the demo and by tests). Real reports go through
report.render.build_data / render_html directly; both end in the same template."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from agent.wa_deep.report import render as _r

EDGE_KINDS = ("callback", "topic", "song", "reply", "joke")
SENDERS = ("me", "contact")
MAX_ERRORS = 20


class ContractError(ValueError):
    pass


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_contract(c: dict) -> dict:
    errs: list[str] = []

    def bad(msg):
        if len(errs) < MAX_ERRORS:
            errs.append(msg)

    if not isinstance(c, dict):
        raise ContractError("contract must be a dict")
    meta = c.get("meta")
    if not isinstance(meta, dict) or not meta.get("contact_label") or not meta.get("generated_at"):
        bad("meta needs contact_label and generated_at")
    msgs = c.get("messages")
    ids: set[str] = set()
    if not isinstance(msgs, list):
        bad("messages must be a list")
        msgs = []
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            bad(f"messages[{i}] is not an object")
            continue
        if "id" not in m or str(m["id"]) in ids:
            bad(f"messages[{i}] id missing or duplicate")
        ids.add(str(m.get("id")))
        if not _num(m.get("ts")):
            bad(f"messages[{i}].ts must be epoch seconds (number)")
        if m.get("sender") not in SENDERS:
            bad(f"messages[{i}].sender must be 'me' or 'contact'")
        if not isinstance(m.get("text"), str):
            bad(f"messages[{i}].text must be a string")
        mood = m.get("mood")
        if mood is not None and not (isinstance(mood, dict) and (mood.get("score") is None or _num(mood.get("score")))):
            bad(f"messages[{i}].mood must be {{label, score}}")
    tids = set()
    for i, t in enumerate(c.get("topics") or []):
        if not isinstance(t, dict) or "id" not in t or "label" not in t:
            bad(f"topics[{i}] needs id and label")
        else:
            tids.add(str(t["id"]))
    for i, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("topic") is not None and str(m["topic"]) not in tids:
            bad(f"messages[{i}].topic {m['topic']!r} is not in topics")
    for i, e in enumerate(c.get("edges") or []):
        if not isinstance(e, dict) or str(e.get("from")) not in ids or str(e.get("to")) not in ids:
            bad(f"edges[{i}] from/to must be message ids")
        elif e.get("kind") not in EDGE_KINDS:
            bad(f"edges[{i}].kind must be one of {EDGE_KINDS}")

    def check_ev(where, items):
        if not isinstance(items, list):
            bad(f"{where} must be a list")
            return
        for j, ev in enumerate(items):
            if not isinstance(ev, dict) or str(ev.get("msg_id")) not in ids:
                bad(f"{where}[{j}].msg_id is not a message id")

    for i, f in enumerate(c.get("findings") or []):
        if not isinstance(f, dict) or "id" not in f or "title" not in f:
            bad(f"findings[{i}] needs id and title")
            continue
        check_ev(f"findings[{i}].evidence", f.get("evidence") or [])
        check_ev(f"findings[{i}].counter_evidence", f.get("counter_evidence") or [])
    if errs:
        raise ContractError("; ".join(errs))
    return c


def _ev(items, n_of):
    out = []
    for ev in items or []:
        n = n_of[str(ev["msg_id"])]
        out.append({"msg_id": f"m{n}", "phrase": ev.get("phrase", ""), "quote": ev.get("phrase", ""), "start": ev.get("start"), "end": ev.get("end")})
    return out


def to_data(c: dict) -> dict:
    """Contract -> engine data blob. Messages are sorted by time; message number n = position + 1."""
    validate_contract(c)
    msgs = sorted(c["messages"], key=lambda m: m["ts"])
    n_of = {str(m["id"]): i + 1 for i, m in enumerate(msgs)}
    idx = {k: v - 1 for k, v in n_of.items()}
    topics = c.get("topics") or []
    tpos = {str(t["id"]): k for k, t in enumerate(topics)}
    size = [0] * len(topics)
    for m in msgs:
        if m.get("topic") is not None:
            size[tpos[str(m["topic"])]] += 1
    meta = c["meta"]
    fmt = lambda t: datetime.fromtimestamp(t).strftime("%Y-%m-%d")  # noqa: E731
    cols = {"n": [n_of[str(m["id"])] for m in msgs], "ts": [m["ts"] for m in msgs], "me": [int(m["sender"] == "me") for m in msgs],
            "text": [m["text"] for m in msgs], "kind": [0] * len(msgs),
            "mood": [(m.get("mood") or {}).get("score") for m in msgs],
            "topic": [-1 if m.get("topic") is None else tpos[str(m["topic"])] for m in msgs]}
    findings = []
    for f in c.get("findings") or []:
        findings.append({"id": f["id"], "title": f["title"], "claim": f.get("claim", ""), "cls": f.get("cls", "interpretation"), "confidence": f.get("confidence"),
                         "alternative": f.get("alternative", ""), "cards": _ev(f.get("evidence"), n_of), "counter_evidence": _ev(f.get("counter_evidence"), n_of)})
    return {
        "meta": {"id": f"{meta['contact_label']}:{meta['generated_at']}", "title": f"Chat with {meta['contact_label']}", "me": "Me", "other": meta["contact_label"],
                 "generated": str(meta["generated_at"]), "version": _r.EXPLORER_VERSION, "n": len(msgs), "first": fmt(msgs[0]["ts"]) if msgs else "",
                 "last": fmt(msgs[-1]["ts"]) if msgs else "", "warning": "Contains private chat text. Do not share.", "notes": meta.get("notes", []), "stats": meta.get("stats", {})},
        "msgs": cols,
        "topics": [{"id": k, "label": t["label"], "size": size[k], "color": t.get("color", "")} for k, t in enumerate(topics)],
        "edges": [[idx[str(e["from"])], idx[str(e["to"])], e["kind"], e.get("gap_days", abs(round((msgs[idx[str(e["to"])]]["ts"] - msgs[idx[str(e["from"])]]["ts"]) / 86400))), e.get("why", ""), e.get("confidence", "")]
                  for e in c.get("edges") or []],
        "findings": findings, "epochs": c.get("epochs") or [], "series": [],
        **{key: [{"label": x["label"], "msgs": [n_of[str(i)] for i in x.get("msg_ids", []) if str(i) in n_of]} for x in c.get(key) or []] for key in ("taste",)},
        "images": _r.image_rows({str(im["msg_id"]): {"description": im.get("description", ""), "kind": im.get("kind"), "text": im.get("text"), "model": im.get("model"),
                                                    "viewed_at": im.get("viewed_at"), "thumb": im.get("thumb")} for im in c.get("images") or []}, idx),
    }


def render(contract: dict, out_path: str) -> str:
    html = _r.render_html(to_data(contract))
    out = Path(out_path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(html)
    return str(out)
