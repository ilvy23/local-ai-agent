"""Own small LIWC-style marker lists (German + English). Deterministic; whole-word, case/umlaut insensitive.
Open lexica (SentiWS, NRC) may be added after a licence check; these hand-written lists are the safe default."""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-zäöüß']+", re.IGNORECASE)

LISTS: dict[str, set[str]] = {
    "i_sing": set("ich mir mich mein meine meiner meinem meinen i me my mine myself".split()),
    "we": set("wir uns unser unsere unserem unseren we us our ours".split()),
    "you": set("du dich dir dein deine deinem deinen you your yours ihr euch".split()),
    "pos": set("gut super toll schön schon geil cool lieb liebe freue freu glücklich danke dankeschön genial perfekt nice great good love happy awesome wonderful amazing".split()),
    "neg": set("schlecht scheiße scheisse blöd doof nervig traurig mies schlimm hässlich hasse bad terrible awful hate sad annoying worst".split()),
    "anger": set("wütend sauer ärger ärgerlich nervt genervt hasse wut angry mad furious annoyed pissed".split()),
    "sadness": set("traurig weinen weine einsam vermisse verletzt enttäuscht sad cry lonely miss hurt disappointed".split()),
    "worry": set("sorge sorgen angst ängstlich besorgt nervös stress gestresst worry worried anxious scared afraid nervous".split()),
    "affection": set("liebe lieb schatz süß süße knuddeln umarmung vermisse mag hab love dear sweet hug miss cute darling".split()),
    "hedge": set("vielleicht eigentlich irgendwie glaub glaube wohl evtl eventuell ungefähr maybe kinda sorta perhaps probably guess".split()),
    "certainty": set("sicher definitiv bestimmt garantiert klar natürlich immer nie absolutely definitely certainly always never sure".split()),
    "negation": set("nicht kein keine keinen nie niemals nichts nö no not never nothing none".split()),
    "intensifier": set("sehr total voll echt mega richtig krass absolut so very really totally super extremely".split()),
    "apology": set("sorry entschuldigung entschuldige tut leid verzeih apologies apologize".split()),
    "thanks": set("danke dankeschön thx thanks thank".split()),
    "future": set("morgen später werde wirst wird nächste nächsten bald tomorrow later soon will next".split()),
    "question_word": set("wer was wann wo warum wieso weshalb wie welche who what when where why how which".split()),
}
_LAUGH = re.compile(r"(?i)\b(ha(ha)+h*|he(he)+|hi(hi)+|lol+|lmao|rofl|xd+|kek|ahaha\w*)\b|[😂🤣😆😹😅]")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
# markers that make a literal reading doubtful: laughter next to hyperbole, "lol", wink, tongue-out, "/s"
_JOKE = re.compile(r"(?i)(\blol\b|\bxd\b|haha|😂|🤣|😜|😝|😉|🙃|/s\b|\bjk\b|\bscherz\b|\bwitz\b)")
_HYPERBOLE = re.compile(r"(?i)\b(sterbe|sterb|tot|umbringen|hasse? dich|kill me|i('| a)m dead|dying|ich bin raus|bring mich um|unendlich|für immer|nie wieder)\b")


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text or "")]


def markers(text: str) -> dict[str, int]:
    toks = tokens(text)
    out = {k: sum(t in v for t in toks) for k, v in LISTS.items()}
    out["laugh"] = len(_LAUGH.findall(text or ""))
    out["emoji"] = len(_EMOJI.findall(text or ""))
    out["question"] = (text or "").count("?")
    out["exclaim"] = (text or "").count("!")
    out["words"] = len(toks)
    return out


def is_jokey(text: str) -> bool:
    """True when laughter/wink markers or hyperbole make a literal reading unsafe."""
    t = text or ""
    return bool(_JOKE.search(t) or _HYPERBOLE.search(t))


def rates(texts: list[str]) -> dict[str, float]:
    """Per-message rates over a list of texts (fraction of messages containing the marker) plus I/we ratios."""
    n = max(len(texts), 1)
    tot: dict[str, int] = {}
    has: dict[str, int] = {}
    for t in texts:
        for k, v in markers(t).items():
            tot[k] = tot.get(k, 0) + v
            has[k] = has.get(k, 0) + (1 if v else 0)
    r = {f"{k}_rate": has[k] / n for k in has if k != "words"}
    r["we_i_ratio"] = tot.get("we", 0) / max(tot.get("i_sing", 0) + tot.get("we", 0), 1)
    r["mean_words"] = tot.get("words", 0) / n
    return r
