"""Music and interest map. Extraction from the chat (model, verified) plus OPTIONAL research notes about the songs/artists with sources.
Only public title/artist strings are ever sent to the web (research_notes.safe_query); the owner opts in with --research."""
from __future__ import annotations

import re

from agent.wa_deep import enrich, prompts, research_notes, verify
from agent.wa_deep.context import day_of
from agent.wa_deep.findings import chat_json, evidence_from

TASK = ("TASK: list songs, artists, albums, games, shows and hobbies mentioned in this chat. JSON: {\"items\": [{\"entity\": \"exact title or artist\", "
        "\"kind\": \"song|artist|album|game|show|hobby\", \"introduced_by\": \"me|them\", \"reaction\": \"one neutral line\", \"evidence\": [{\"msg_id\": \"m1\", \"from\": \"..\", \"to\": \"..\"}]}]}")


def extract(ctx, llm, cfg: dict, *, lang: str = "German") -> list[dict]:
    obj = chat_json(llm, [{"role": "system", "content": prompts.system(TASK, lang)}, {"role": "user", "content": f"CHAT:\n{ctx.transcript()}"}])
    out = []
    for it in (obj or {}).get("items", []) if isinstance(obj, dict) else []:
        ent = str(it.get("entity", "")).strip()
        pat = re.compile(rf"(?i)(?<!\w){re.escape(ent)}(?!\w)") if ent else None
        ms = [m for m in ctx.msgs if m.is_text and pat and pat.search(m.text)]
        if not ms:
            continue                                                       # entity must literally occur in the chat
        ev = []
        for e in it.get("evidence") or []:
            x = evidence_from(e)
            if x and verify.verify_evidence(ctx, x, fuzzy_min=cfg["fuzzy_min"]).verdict != "unverified":
                ev.append(x)
        out.append({"entity": ent, "kind": str(it.get("kind", "song")), "introduced_by": "you" if ms[0].from_me else "other", "first": day_of(ms[0].ts),
                    "mentions": len(ms), "reaction": str(it.get("reaction", "")), "cards": [enrich.card(ctx, x, 2, 2, False) for x in ev[:2]]})
    return sorted(out, key=lambda r: -r["mentions"])


NOTE_TASK = ("TASK: from the web page excerpt, state in one short sentence the tempo/style/genre/year of the named work if the excerpt says so. "
             "JSON: {\"claim\": \"...\"} or {\"claim\": \"\"} if the excerpt says nothing about it. Use only the excerpt.")


def web_fetcher(llm):
    """fetcher(query) -> [{claim, url, excerpt}] using agent/research (netguard, injection scrubbing). Query = the entity string + 'song' only."""
    def fetch(entity: str) -> list[dict]:
        from agent.research import injection
        from agent.research.fetch import fetch_one

        url = "https://en.wikipedia.org/w/index.php?search=" + re.sub(r"\s+", "+", entity)
        page = fetch_one(url, {"User-Agent": "agent-research/1.0"})
        if page.status != "ok":
            return []
        text, _ = injection.scrub(re.sub(r"<[^>]+>", " ", page.html))
        excerpt = re.sub(r"\s+", " ", text)[:1500]
        obj = chat_json(llm, [{"role": "system", "content": NOTE_TASK}, {"role": "user", "content": f"WORK: {entity}\nEXCERPT: {excerpt}"}])
        claim = str((obj or {}).get("claim", "")) if isinstance(obj, dict) else ""
        return [{"claim": claim, "url": page.url, "excerpt": excerpt[:300]}] if claim else []
    return fetch


def run(conn, ctx, llm, cfg: dict, *, research: bool = False, fetcher=None, lang: str = "German") -> dict:
    items = extract(ctx, llm, cfg, lang=lang)
    n = 0
    if research:
        n = research_notes.fetch(conn, [i["entity"] for i in items], fetcher or web_fetcher(llm), enabled=True, max_n=cfg["research"]["max_per_run"])
    for i in items:
        i["notes"] = [{"claim": r["claim"], "source": r["source_url"]} for r in research_notes.get(conn, i["entity"])]
    return {"items": items, "research_notes_added": n, "label": "notes carry their source; no note = unchecked"}
