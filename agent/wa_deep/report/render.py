"""Builds the single-file explorer from verified engine output. Everything the page shows comes from here as JSON; the JS
only ever uses textContent. The data blob is escaped so message text can never break out of the script tag."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

from agent.wa_deep.context import day_of

TEMPLATE = Path(__file__).with_name("template.html")
REPO = Path(__file__).resolve().parents[3]
EXPLORER_VERSION = 1


def _esc(obj) -> str:
    """JSON that is safe inside <script>: '<' and the JS line separators are escaped."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def build_data(ctx, *, title: str = "", scores: dict | None = None, topics: dict | None = None, edges: list[dict] | None = None,
               findings: list[dict] | None = None, epochs: list[dict] | None = None,
               stats: dict | None = None, notes: list[str] | None = None, series: list[dict] | None = None, report_id: str = "",
               taste: list[dict] | None = None, images: dict | None = None) -> dict:
    """Columnar message arrays (small file, fast load) plus topics, typed edges and findings.
    Optional graph-view entities: taste (songs/bands) as [{label, msgs: [message numbers n]}]."""
    scores = scores or {}
    topic_of = (topics or {}).get("topic_of", {})
    idx = {m.n: i for i, m in enumerate(ctx.msgs)}
    fp = ctx.fingerprint()
    rid = report_id or f"{ctx.chat_jid}:{fp[1]}:{fp[4]}"
    data = {
        "meta": {"id": rid, "title": title or f"Chat with {ctx.other}", "me": ctx.me, "other": ctx.other, "generated": datetime.now().isoformat(timespec="minutes"),
                 "version": EXPLORER_VERSION, "n": len(ctx.msgs), "first": day_of(ctx.msgs[0].ts) if ctx.msgs else "", "last": day_of(ctx.msgs[-1].ts) if ctx.msgs else "",
                 "warning": "Contains private chat text. Do not share.", "notes": notes or [], "stats": stats or {}},
        "msgs": {"n": [m.n for m in ctx.msgs], "ts": [m.ts for m in ctx.msgs], "me": [int(m.from_me) for m in ctx.msgs],
                 "text": [m.text for m in ctx.msgs], "kind": [0 if m.is_text else 1 for m in ctx.msgs],
                 "mood": [round(scores[m.n]["polarity"], 3) if m.n in scores else None for m in ctx.msgs],
                 "topic": [topic_of.get(m.n) if topic_of.get(m.n) is not None else -1 for m in ctx.msgs]},
        "topics": [{"id": t["id"], "label": t["label"], "size": t["size"]} for t in (topics or {}).get("topics", [])],
        "edges": [[idx[e["from_n"]], idx[e["to_n"]], e["type"], e["gap_days"], e.get("why", ""), e.get("confidence", "")] for e in (edges or [])
                  if e["from_n"] in idx and e["to_n"] in idx],
        "findings": findings or [],
        "epochs": [{"start": e["start"], "end": e["end"], "label": e.get("label", "")} for e in (epochs or [])],
        "series": [{"start": w["start"], "z": w.get("z")} for w in (series or [])][:600],
    }
    if images:
        data["images"] = image_rows(images, {m.id: i for i, m in enumerate(ctx.msgs)})
    if taste:
        data["taste"] = [{"label": str(e["label"]), "msgs": [int(n) for n in e["msgs"]]} for e in taste if e.get("label") and e.get("msgs")]
    return data


def image_rows(seen: dict, index_of: dict) -> list[dict]:
    """Only images a vision model looked at (msg_id -> {description, kind, text, model, viewed_at, thumb | thumb_path}), each
    tied to its message index. A thumbnail file that is gone drops the picture but keeps what the model saw."""
    import base64

    out = []
    for mid, v in seen.items():
        if mid not in index_of or not v.get("description"):
            continue
        thumb = v.get("thumb")
        if not thumb and v.get("thumb_path"):
            try:
                thumb = "data:image/jpeg;base64," + base64.b64encode(Path(v["thumb_path"]).read_bytes()).decode()
            except OSError:
                thumb = ""
        if not re.match(r"data:image/(jpeg|png|webp|svg\+xml);base64,[A-Za-z0-9+/=]+$", thumb or ""):
            thumb = ""    # embedded pictures only: a URL would make the private page fetch something from the network
        out.append({"i": index_of[mid], "thumb": thumb, "desc": v["description"], "kind": v.get("kind") or "", "text": v.get("text") or "",
                    "model": v.get("model") or "", "seen": str(v.get("viewed_at") or "")[:16]})
    return sorted(out, key=lambda r: r["i"])


def render_html(data: dict, state: dict | None = None) -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--__TITLE__-->", re.sub(r"[<>&]", "", data["meta"]["title"])[:80])
    html = html.replace("/*__DATA__*/", _esc(data))
    html = html.replace("/*__STATE__*/", _esc(state or {}))
    return html


def extract(html: str, which: str = "data"):
    m = re.search(rf'<script type="application/json" id="{which}">(.*?)</script>', html, re.S)
    return json.loads(m.group(1)) if m else None


def slug(s: str) -> str:
    s = s.lower()
    for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss")):
        s = s.replace(a, b)
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")[:40] or "chat"


def write_report(report_dir: str | Path, name: str, kind: str, html: str, state: dict | None = None) -> Path:
    """Directory 0700, file 0600, never inside the repo. A sidecar `<report>.state.json` carries the editable state."""
    d = Path(report_dir).expanduser().resolve()
    if REPO in d.parents or d == REPO:
        raise ValueError("reports contain private chat text and must live outside the repo")
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    d.chmod(0o700)
    p = d / f"{slug(name)}-{datetime.now():%Y%m%d-%H%M}-{kind}.html"
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(html)
    p.chmod(0o600)
    if state is not None:
        sp = p.with_suffix(".state.json")
        sp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        sp.chmod(0o600)
    return p
