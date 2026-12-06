"""Shared output model (Evidence / Finding) and the tolerant JSON parser for model answers."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

CLASSES = ("stated", "interpretation")
CONFIDENCE = ("low", "medium", "high")


@dataclass
class Evidence:
    msg_id: str                      # "m412"
    quote: str = ""                  # the REAL text from the DB once verified (never the model's string)
    verdict: str = "pending"         # exact exact_fragments fuzzy neighbour relocated paraphrase anchor whole unverified
    ratio: float = 1.0
    n: int | None = None
    ts: int | None = None
    from_me: bool | None = None
    span: tuple[int, int] | None = None   # highlight span inside the DB text of message n
    flags: list[str] = field(default_factory=list)
    # raw model fields, only used for verification
    model_quote: str = ""
    anchor_from: str = ""
    anchor_to: str = ""


@dataclass
class Finding:
    id: str
    claim: str
    cls: str = "interpretation"
    confidence: str = "low"
    alternative: str = ""
    evidence: list[Evidence] = field(default_factory=list)
    rejected: list[Evidence] = field(default_factory=list)       # unverifiable evidence, never shown as evidence
    flags: list[str] = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def extract_json(text: str):
    """First JSON object/array in text; tolerates ```json fences, leading prose and trailing text. None on failure."""
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text)
    repaired = _repair_quotes(t)
    dec = json.JSONDecoder()
    for candidate in (t, repaired, _escape_inner_quotes(repaired)):   # the whole top-level value: as written, then repaired
        m = re.search(r"[\{\[]", candidate)
        if m:
            try:
                return dec.raw_decode(candidate[m.start():])[0]
            except ValueError:
                pass
    return _outermost(repaired)


def _outermost(t: str):
    """The longest JSON value that decodes. An inner object of a broken outer one is only used when nothing larger parses
    (returning the first inner object silently dropped every finding on a real run)."""
    dec = json.JSONDecoder()
    best = None
    for m in re.finditer(r"[\{\[]", t):
        try:
            obj, length = dec.raw_decode(t[m.start():])
        except ValueError:
            continue
        if best is None or length > best[1]:
            best = (obj, length)
    return best[0] if best else None


def _escape_inner_quotes(t: str) -> str:
    """Tolerant pass for model JSON: inside a string, a '"' that is not followed by a JSON delimiter (, : } ]) is an inner quote
    and gets escaped; trailing commas before } or ] are dropped. Only used when strict parsing already failed."""
    out, in_str, i, n = [], False, 0, len(t)
    while i < n:
        ch = t[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                out.append(t[i:i + 2]); i += 2; continue
            if ch == '"':
                j = i + 1
                while j < n and t[j] in " \t\r\n":
                    j += 1
                if j >= n or t[j] in ",:}]":
                    in_str = False; out.append(ch)
                else:
                    out.append('\\"')
                i += 1; continue
            out.append("\\n" if ch == "\n" else ch); i += 1; continue
        if ch == '"':
            in_str = True
        out.append(ch); i += 1
    return re.sub(r",\s*([}\]])", r"\1", "".join(out))


def _repair_quotes(t: str) -> str:
    """German quotes: the model writes „Zitat" and closes with an ASCII quote, which ends the JSON string early.
    Turn the closing ASCII quote of a „…" pair into “ (only inside one line, bounded length)."""
    return re.sub(r'„([^"„“\n]{0,600})"', "„\\1“", t)


def evidence_from(d: dict) -> Evidence | None:
    if not isinstance(d, dict):
        return None
    mid = str(d.get("msg_id") or d.get("id") or "").strip()
    if not mid:
        return None
    return Evidence(msg_id=mid, model_quote=str(d.get("quote") or ""), anchor_from=str(d.get("from") or ""),
                    anchor_to=str(d.get("to") or ""))


def parse_findings(obj, *, require_alternative: bool = True) -> tuple[list[Finding], list[str]]:
    """Findings from the model's JSON ({'findings': [...]} or a bare list). Returns (findings, problems).
    An interpretation without an alternative reading is rejected."""
    items = obj.get("findings") if isinstance(obj, dict) else obj
    out: list[Finding] = []
    problems: list[str] = []
    for i, d in enumerate(items if isinstance(items, list) else []):
        if not isinstance(d, dict) or not d.get("claim"):
            problems.append(f"item {i}: no claim")
            continue
        cls = str(d.get("class") or d.get("cls") or "interpretation").lower()
        cls = cls if cls in CLASSES else "interpretation"
        conf = str(d.get("confidence") or "low").lower()
        f = Finding(id=str(d.get("id") or f"f{i + 1}"), claim=str(d["claim"]), cls=cls,
                    confidence=conf if conf in CONFIDENCE else "low", alternative=str(d.get("alternative") or "").strip())
        if cls == "interpretation" and require_alternative and not f.alternative:
            problems.append(f"{f.id}: interpretation without alternative reading")
            continue
        f.evidence = [e for e in (evidence_from(x) for x in d.get("evidence") or []) if e]
        out.append(f)
    return out, problems


LAST_RAW = ""  # last raw model text seen by chat_json (for a debug dump when nothing parses)
BAD_JSON_LOG = None  # override (tests point it at a temp dir so they never write into the real home)


def chat_json(llm_call, messages: list[dict], retries: int = 1):
    """Call llm_call(messages) -> str, parse JSON, retry once with a nudge. Returns obj or None."""
    global LAST_RAW
    msgs = list(messages)
    for attempt in range(retries + 1):
        LAST_RAW = llm_call(msgs)
        obj = extract_json(LAST_RAW)
        if obj is not None:
            return obj
        msgs = msgs + [{"role": "user", "content": "Your answer was not valid JSON. Answer again with the JSON object only."}]
    try:                                                     # keep the raw answer for diagnosis; never fail the caller over it
        from pathlib import Path

        dump = Path(BAD_JSON_LOG or Path.home() / ".cache" / "nightage" / "wa_deep_bad_json.log")
        dump.parent.mkdir(parents=True, exist_ok=True)
        with dump.open("a", encoding="utf-8") as fh:
            import inspect

            caller = " < ".join(f"{f.function}" for f in inspect.stack()[1:4])
            fh.write(f"\n===== {__import__('datetime').datetime.now():%Y-%m-%d %H:%M:%S} [{caller}] =====\n{LAST_RAW}\n")
    except OSError:
        pass
    return None
