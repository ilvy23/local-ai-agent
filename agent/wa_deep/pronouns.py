"""Neutral-wording linter. Heuristic and documented: it flags gendered third-person pronouns in sentences that refer to the
contact; quoted speech and the formal German 'Sie' are ignored. Leftovers are shown, never hidden."""
from __future__ import annotations

import re

_QUOTED = re.compile(r"„[^“]*“|\"[^\"]*\"|«[^»]*»|“[^”]*”|'[^']{3,}'")
_PRON = re.compile(r"\b(er|ihm|ihn|sein|seine|seiner|seinem|seinen|seines|he|him|his|she|her|hers|herself|himself)\b", re.I)
_PRON_DE_IHR = re.compile(r"\b(ihr|ihre|ihrer|ihrem|ihren)\b", re.I)                   # ambiguous with plural/formal: only with a sing. context
_SIE = re.compile(r"\bsie (ist|hat|war|wird|kann|will|mag|macht|schreibt|sagt|meint|findet|geht|kommt|bleibt|fühlt|scheint|wirkt|fragt|antwortet)\b|"
                  r"^Sie (ist|hat|war|wird|kann|will|mag|macht|schreibt|sagt|meint|findet|geht|kommt|bleibt|fühlt|scheint|wirkt|fragt|antwortet)\b")
NEUTRAL_LABELS = ("die person", "diese person", "das gegenüber", "the person", "the other person", "gegenüber")


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def lint(text: str, name: str) -> list[str]:
    """Sentences (outside quotes) with a gendered pronoun whose subject is the contact (name or neutral label in this or the previous sentence)."""
    hits, prev_refers = [], False
    for s in _sentences(text):
        plain = _QUOTED.sub("", s)
        low = plain.lower()
        refers = (name and name.lower() in low) or any(l in low for l in NEUTRAL_LABELS)
        if (refers or prev_refers) and (_PRON.search(plain) or _SIE.search(plain) or _PRON_DE_IHR.search(plain)):
            hits.append(s)
        prev_refers = bool(refers)
    return hits


def clean(text: str, name: str, rewrite=None) -> tuple[str, list[str]]:
    """-> (text, leftovers). rewrite(list[str]) -> list[str] (same length) is called once for the flagged sentences."""
    hits = lint(text, name)
    if not hits:
        return text, []
    if rewrite:
        new = rewrite(hits) or []
        if len(new) == len(hits):
            for old, n in zip(hits, new):
                if not lint(n, name):
                    text = text.replace(old, n)
    return text, lint(text, name)
