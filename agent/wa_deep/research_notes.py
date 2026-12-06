"""World-fact notes with sources (songs, bands). The model's memory is not evidence. Off by default; only public
song/artist strings ever leave the machine, never names, numbers or message text."""
from __future__ import annotations

import re
from datetime import date


def safe_query(entity: str) -> bool:
    e = (entity or "").strip()
    return 2 <= len(e) <= 80 and "@" not in e and not re.search(r"\d{6,}", e) and "\n" not in e and "http" not in e.lower()


def get(conn, entity: str) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM wa_deep_research WHERE lower(entity)=lower(?)", (entity,))]


def put(conn, entity: str, kind: str, claim: str, source_url: str, excerpt: str) -> None:
    conn.execute("INSERT OR REPLACE INTO wa_deep_research VALUES(?,?,?,?,?,?)", (entity, kind, claim, source_url, excerpt[:400], date.today().isoformat()))
    conn.commit()


def fetch(conn, entities: list[str], fetcher, enabled: bool = False, max_n: int = 40) -> int:
    """fetcher(query:str) -> list[{claim, url, excerpt}]. Queries are the entity strings only, checked by safe_query."""
    if not enabled:
        return 0
    n = 0
    for e in entities[:max_n]:
        if not safe_query(e) or get(conn, e):
            continue
        for r in fetcher(e) or []:
            put(conn, e, "song", r["claim"], r["url"], r.get("excerpt", ""))
            n += 1
    return n
