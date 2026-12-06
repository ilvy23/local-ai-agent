"""Shared helpers for the WhatsApp one-time actions (summaries, digests, profiles, ...).

The old modules each hard-coded `num_ctx=8192` (the limit of an 8 GB card), looked at a few dozen
messages, wrote UTC dates, called senders "them" and let a model with hidden reasoning ramble. With the
27B on two GPUs (65k context, ~30 tok/s) all of that can be done properly, so the common parts live here:

  * `ask`          one model call: background mode (no hidden thinking), the loaded context size
                   (no reload), a real output budget, low temperature.
  * `transcript`   messages as day headers + `HH:MM name: text` in the machine's local time zone, with
                   real names (also for @lid senders) instead of "them".
  * `chunk_rows`   split a long chat into slices of about N tokens, preferring to cut at silences.
  * `language_hint`, `stray_dates`   answer in the chat's language; catch dates the model invented.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

MAX_LINE_CHARS = 1500            # one pasted wall of text must not eat a whole slice
GAP_SECONDS = 3 * 3600           # a silence of this length is a good place to cut a slice
BIG_GAP_SECONDS = 2 * 86400      # a silence this long ALWAYS ends a slice (once it has some content)
MIN_FILL_BEFORE_BIG_GAP = 0.15

_DE = frozenset("ich du und nicht das ist ja nein kannst bin was wir dass auch mal noch aber wie so dann habe hab "
                "mir mich dir doch wenn schon heute morgen gestern bitte danke wollen können muss".split())
_EN = frozenset("the and you is are i'm what that this not with have just but how so then my your will can "
                "would should please thanks today tomorrow yesterday going".split())

_MEDIA = {
    "image": "[image]", "video": "[video]", "audio": "[voice message]", "ptt": "[voice message]",
    "sticker": "[sticker]", "document": "[file]", "location": "[location]", "contact": "[contact card]",
}


# ----------------------------------------------------------------------------------------- time

def local_dt(ts: float) -> datetime:
    ts = float(ts)
    return datetime.fromtimestamp(ts / 1000 if ts > 1e11 else ts).astimezone()


def day_of(ts: float) -> str:
    return local_dt(ts).strftime("%Y-%m-%d")


def clock_of(ts: float) -> str:
    return local_dt(ts).strftime("%H:%M")


def weekday_of(ts: float) -> str:
    return local_dt(ts).strftime("%a")


# ------------------------------------------------------------------------------------- model

def est_tokens(text: str) -> int:
    """Rough token estimate for mixed German/English chat text (about 3 characters per token)."""
    return max(1, len(text) // 3)


def num_ctx(config: dict[str, Any], model: str) -> int:
    """The context size the model is loaded with (so no reload), else the configured chat window."""
    known = None
    try:
        from agent.llm import _last_num_ctx

        known = _last_num_ctx.get(model)
    except Exception:  # noqa: BLE001 - only an optimisation
        pass
    return int(known or _loaded_ctx(model) or (config.get("models") or {}).get("chat_num_ctx") or 16384)


def _loaded_ctx(model: str) -> int | None:
    """Context the server already has `model` loaded with. Each CLI run is a fresh process (no `_last_num_ctx`), and
    asking a loaded model for a different num_ctx makes Ollama reload it (~20 s for the 30 GB qwen4, cache lost)."""
    try:
        import httpx

        from agent.llm import current_base_url, vulkan_base_url, wants_vulkan

        url = (vulkan_base_url() if wants_vulkan(model) else current_base_url()) + "/api/ps"
        return next((m.get("context_length") for m in httpx.get(url, timeout=2).json().get("models", [])
                     if m.get("name") == model), None)
    except Exception:  # noqa: BLE001 - only an optimisation
        return None


def ask(
    llm: Any, config: dict[str, Any], system: str, user: str, *, model: str | None = None,
    max_tokens: int = 2000, temperature: float = 0.2, think: bool = False, options: dict[str, Any] | None = None,
) -> str:
    """One non-streaming call. Raises whatever the client raises; callers decide how to degrade.

    `think=True` lets the model reason first (slower, ~1-2k hidden tokens): worth it for judgement calls such
    as irony and sarcasm. Reasoning tokens count against `max_tokens`, so give those calls room."""
    from agent.llm import strip_thinking

    model = model or config["models"]["background"]
    out = "".join(llm.chat(
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        model=model, stream=False, num_ctx=num_ctx(config, model), background=not think,
        extra_options={"num_predict": max_tokens, "temperature": temperature, **(options or {})},
    ))
    return strip_thinking(out).strip()


def input_budget(config: dict[str, Any], model: str, reserve_output: int = 2500) -> int:
    """Tokens of input that fit next to the system prompt and the answer."""
    return max(3000, num_ctx(config, model) - reserve_output - 1200)


# ----------------------------------------------------------------------------------- language

def language_hint(texts: list[str]) -> str:
    de = en = 0
    for t in texts[:600]:
        for w in re.findall(r"[A-Za-zÄÖÜäöüß']+", (t or "").lower()):
            de += w in _DE
            en += w in _EN
    if de == en == 0:
        return "the language most of the messages are written in"
    return "German" if de >= en * 1.25 else "English" if en >= de * 1.25 else "the language most of the messages are written in"


# -------------------------------------------------------------------------------------- names

def name_map(store, rows) -> dict[str, str]:
    """sender jid -> display name, including @lid senders resolved through the lid map."""
    jids = {r["sender_jid"] for r in rows if r["sender_jid"]}
    if not jids:
        return {}
    conn = store.conn
    lid_to_pn: dict[str, str] = {}
    try:
        for r in conn.execute("SELECT lid, pn FROM wa_lid_map"):
            lid_to_pn[r["lid"]] = r["pn"]
            lid_to_pn[r["lid"].split("@")[0]] = r["pn"]
    except Exception:  # noqa: BLE001 - the table may not exist yet
        pass
    wanted = set(jids)
    for j in jids:
        pn = lid_to_pn.get(j) or lid_to_pn.get(j.split("@")[0])
        if pn:
            wanted.add(pn if "@" in pn else f"{pn}@s.whatsapp.net")
    q = ",".join("?" * len(wanted))
    by_jid = {r["jid"]: r["name"] for r in conn.execute(
        f"SELECT jid, name FROM wa_contacts WHERE jid IN ({q}) AND name IS NOT NULL AND name != ''", tuple(wanted))}
    out = {}
    for j in jids:
        pn = lid_to_pn.get(j) or lid_to_pn.get(j.split("@")[0])
        pn_jid = (pn if "@" in pn else f"{pn}@s.whatsapp.net") if pn else None
        name = by_jid.get(j) or (by_jid.get(pn_jid) if pn_jid else None)
        if name:
            out[j] = name
    return out


def chat_label(store, chat_jid: str) -> str:
    row = store.conn.execute("SELECT name FROM wa_chats WHERE jid = ?", (chat_jid,)).fetchone()
    if row and row["name"]:
        return row["name"]
    row = store.conn.execute("SELECT name FROM wa_contacts WHERE jid = ?", (chat_jid,)).fetchone()
    return (row["name"] if row and row["name"] else chat_jid.split("@")[0])


# -------------------------------------------------------------------------------- transcript

def _text_of(row) -> str:
    text = (row["text"] or "").strip()
    if not text:
        return _MEDIA.get((row["type"] or "").lower(), f"[{row['type'] or 'message'}]")
    text = re.sub(r"\s*\n\s*", " ⏎ ", text)
    return text if len(text) <= MAX_LINE_CHARS else text[:MAX_LINE_CHARS] + " […]"


def _who(row, names: dict[str, str], other: str, me: str) -> str:
    if row["from_me"]:
        return me
    return names.get(row["sender_jid"]) or other


def transcript(rows, names: dict[str, str], *, other: str = "them", me: str = "me") -> str:
    """`## 2026-05-15 Fri` headers, then `HH:MM name: text` (local time). Consecutive identical lines collapse."""
    out: list[str] = []
    day = None
    prev = None
    for r in rows:
        d = day_of(r["timestamp"])
        if d != day:
            day = d
            out.append(f"## {d} {weekday_of(r['timestamp'])}")
            prev = None
        line = f"{clock_of(r['timestamp'])} {_who(r, names, other, me)}: {_text_of(r)}"
        if line[6:] == prev:
            continue
        prev = line[6:]
        out.append(line)
    return "\n".join(out)


def row_tokens(row) -> int:
    return est_tokens(_text_of(row)) + 8        # + time and name prefix


def chunk_rows(rows: list, max_tokens: int) -> list[list]:
    """Slices of at most ~max_tokens, cut at the longest silence in the last quarter of a full slice
    (else at the limit). Deterministic for a given prefix, so slices of an unchanged past stay identical
    when new messages are appended - which is what makes stored notes reusable."""
    chunks: list[list] = []
    cur: list = []
    used = 0
    for r in rows:
        t = row_tokens(r)
        if cur and used >= max_tokens * MIN_FILL_BEFORE_BIG_GAP \
                and float(r["timestamp"]) - float(cur[-1]["timestamp"]) >= BIG_GAP_SECONDS:
            chunks.append(cur)
            cur, used = [], 0
        if cur and used + t > max_tokens:
            start = max(1, int(len(cur) * 0.75))
            cut = len(cur)
            best_gap = GAP_SECONDS - 1
            for i in range(start, len(cur)):
                gap = float(cur[i]["timestamp"]) - float(cur[i - 1]["timestamp"])
                if gap > best_gap:
                    best_gap, cut = gap, i
            chunks.append(cur[:cut])
            cur = cur[cut:]
            used = sum(row_tokens(x) for x in cur)
        cur.append(r)
        used += t
    if cur:
        chunks.append(cur)
    return chunks


# ------------------------------------------------------------------------------ verification

_ISO = re.compile(r"\b(20\d{2}|19\d{2})-(\d{2})-(\d{2})\b")


def dates_not_in(text: str, allowed: set[str]) -> list[str]:
    """ISO dates in `text` that do not occur in `allowed` (the notes the summary must be built from)."""
    return sorted({m.group(0) for m in _ISO.finditer(text or "")} - allowed)


_DMY = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(20\d{2}|19\d{2})\b")
_DM = re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(?!\d)")


def normalize_dates(text: str, allowed: set[str]) -> str:
    """German dates -> ISO, so every date in a summary is checkable: '21.03.2026' always; '21.03.' only when exactly
    one allowed ISO date has that month and day (otherwise it is left alone rather than guessed)."""
    def full(m):
        try:
            return datetime(int(m.group(3)), int(m.group(2)), int(m.group(1))).strftime("%Y-%m-%d")
        except ValueError:
            return m.group(0)

    def short(m):
        mm, dd = int(m.group(2)), int(m.group(1))
        hits = {d for d in allowed if d[5:7] == f"{mm:02d}" and d[8:10] == f"{dd:02d}"}
        return next(iter(hits)) if len(hits) == 1 else m.group(0)

    return _DM.sub(short, _DMY.sub(full, text or ""))


def iso_dates(text: str) -> set[str]:
    return {m.group(0) for m in _ISO.finditer(text or "")}


def user_label(lang: str) -> str:
    """How the owner appears in transcripts; the notes then call them 'du' / 'you'."""
    return "Ich" if lang == "German" else "Me"


def stray_dates(text: str, lo_ts: float, hi_ts: float, slack_days: int = 1) -> list[str]:
    """ISO dates in `text` outside [lo_ts, hi_ts] (+- slack): the model invented or mangled them."""
    lo = local_dt(lo_ts).date().toordinal() - slack_days
    hi = local_dt(hi_ts).date().toordinal() + slack_days
    bad = []
    for m in _ISO.finditer(text or ""):
        try:
            if not lo <= datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date().toordinal() <= hi:
                bad.append(m.group(0))
        except ValueError:
            bad.append(m.group(0))
    return sorted(set(bad))
