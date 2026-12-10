"""Persona engine: a local simulation of how one contact texts, built from your own archive.

This is for private, local use: you chat with a simulation of someone to hear their voice, rehearse a conversation or
draft a reply. Nothing here can send a message (sending is switched off installation-wide) and the CLI says so.

Why this beats "write like Alex" in a prompt - five layers, each doing what it is good at:

  1. FINGERPRINT   (persona_stats, no model) counts length, bursts, casing, punctuation, emojis, laugh tokens, the words
                   he uses far more than everybody else, reply latency. Becomes concrete rules AND a ruler.
  2. CARD          the 27B (both GPUs, layer-split) reads the whole history slice by slice and extracts facts, opinions,
                   reactions, humour, running jokes - every claim with a VERBATIM quote that is checked against what the
                   person really wrote; unproven claims are dropped. A final pass writes the persona card.
  3. RETRIEVAL     for every message you send, the most similar situations from the past are found with the multilingual
                   embedding model (CPU/RAM) and shown as real examples of how he answered them.
  4. N-BEST        several candidate replies are generated, then scored by the fingerprint ruler (AI-isms are penalised
                   hard), by embedding similarity to his real replies, and by a blind judge; the best one wins.
  5. BACKTEST      held-out exchanges that were never shown to layers 2-3 are replayed; the clone's reply is compared with
                   the real one by style distance, embedding similarity and a blind "which one is real?" test, against a
                   plain-prompt control, so the gain (or the lack of it) is measured instead of assumed.
"""

from __future__ import annotations

import json
import logging
import math
import random
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from agent import brand
from whatsapp import llm_util as U
from whatsapp import persona_stats as P

logger = logging.getLogger(__name__)

CARD_VERSION = 1
PERSONAS_DIR = Path.home() / ".config" / "agent" / "personas"
BACKGROUND_LIMIT = 40_000          # other people's messages used as the baseline for "typical words"
K_SIMILAR = 8
K_RECENT = 6
K_FACTS = 14
DEFAULT_N = 6
MIN_THEM_MSGS = 40

_SCHEMA = """
CREATE TABLE IF NOT EXISTS wa_persona_cards (
    contact_jid TEXT PRIMARY KEY, version INTEGER, name TEXT, n_messages INTEGER,
    fingerprint TEXT, card TEXT, facts TEXT, tuned TEXT, eval TEXT, built_at TEXT
)"""

_CARD_MAP = (
    "You analyse one slice of a WhatsApp chat between 'Ich' (the user) and {name} to build a faithful profile of {name}. "
    "Messages are under day headers (## YYYY-MM-DD). Output ONLY one JSON object:\n"
    "{{\"facts\": [{{\"fact\": \"...\", \"quote\": \"verbatim excerpt of what {name} wrote that proves it\", \"date\": \"YYYY-MM-DD\"}}], "
    "\"opinions\": [{{\"topic\": \"...\", \"stance\": \"...\", \"quote\": \"...\"}}], "
    "\"reactions\": [{{\"when\": \"situation\", \"reaction\": \"how {name} typically answers it\", \"quote\": \"...\"}}], "
    "\"habits\": [\"recurring behaviour\"], \"humor\": \"how they joke (irony, teasing, self-irony ...) with 1-2 verbatim examples\", "
    "\"emotional_patterns\": \"how they show stress, joy, annoyance, affection\", \"relationship\": \"how they treat Ich\", "
    "\"running_jokes\": [\"...\"], \"people\": [{{\"name\": \"...\", \"relation\": \"...\"}}]}}\n"
    "Rules: only what {name} said or did; every quote copied EXACTLY (6-80 characters) from a message of {name}; omit "
    "anything you cannot prove; no speculation about feelings you cannot see; 'Ich' lines are context only; dates ISO "
    "from the day header. Write all descriptive text (everything except the quotes) in {lang}. Empty lists are fine. "
    "No markdown, no commentary."
)

_CARD_REDUCE = (
    "You write the persona card of {name} for an actor who must play {name} in a chat with Ich (the user). Use ONLY the "
    "verified material below (JSON from many chat slices; every fact has a checked quote). Write in the language of the chat, "
    "Markdown, at most about 650 words, with these **bold** headings: Who {name} is · Personality & values · Humour & irony · "
    "Feelings & reactions (as 'if ... then ...' rules) · Relationship to the user · Running gags & shared history · "
    "Opinions & sore points · People in their life · Does not know / never invent (what is NOT known: so the actor says "
    "'no idea' in the chat's language instead of inventing). Put dates in ISO form. Later material overrides earlier. Be concrete, no "
    "flattery, no generic personality adjectives without an example. Reply with ONLY the card."
)

_GEN_SYSTEM = (
    "You are {name}, texting on WhatsApp with Ich ({user}). Write {name}'s next message(s) exactly as the real person "
    "would in this real situation - not an assistant's idea of them. Never mention AI, simulation or the rules below, "
    "never explain, never write Ich's lines.\n\n"
    "PERSONA CARD:\n{card}\n\n"
    "SPEECH RULES (measured from {n_msgs} real messages - follow them literally):\n{rules}\n\n"
    "KNOWN FACTS (true; never contradict them, never invent others; if asked something you do not know, answer like "
    "{name} would: 'ka', 'keine ahnung', a deflection):\n{facts}\n\n"
    "{examples}"
    "OUTPUT: only {name}'s next messages, one message per line, no labels, no quotes, no markdown. If {name} would answer "
    "with a single word, an emoji or not at all, do exactly that."
)

_JUDGE = (
    "You are a forensic reader of chat messages. Below are REAL messages by {name} and then several candidate replies to "
    "the same situation. Exactly the style of the real messages decides: length, casing, punctuation, emojis, slang, "
    "attitude. Pick the candidate most likely to have been written by the real {name}. Answer with ONLY the letter."
)

_AB_JUDGE = (
    "Two replies to the same situation, one written by the real person {name}, one by an imitator. Decide which is real "
    "from style, attitude and plausibility in the situation. Answer with ONLY 'A' or 'B'."
)


# ------------------------------------------------------------------------------------------ storage

def ensure_tables(store) -> None:
    store.conn.execute(_SCHEMA)
    store.conn.commit()


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def load_card(store, jid: str) -> dict[str, Any] | None:
    ensure_tables(store)
    row = store.conn.execute("SELECT * FROM wa_persona_cards WHERE contact_jid = ?", (jid,)).fetchone()
    if not row:
        return None
    return {
        "jid": jid, "name": row["name"], "n_messages": row["n_messages"], "built_at": row["built_at"],
        "fingerprint": json.loads(row["fingerprint"] or "{}"), "card": row["card"] or "",
        "facts": json.loads(row["facts"] or "[]"), "tuned": json.loads(row["tuned"] or "{}"),
        "eval": json.loads(row["eval"] or "{}"),
    }


def save_card(store, jid: str, *, name: str, n_messages: int, fingerprint: dict, card: str, facts: list,
              tuned: dict | None = None, eval_: dict | None = None) -> None:
    ensure_tables(store)
    old = load_card(store, jid) or {}
    store.conn.execute(
        "INSERT OR REPLACE INTO wa_persona_cards (contact_jid, version, name, n_messages, fingerprint, card, facts, tuned, eval, "
        "built_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (jid, CARD_VERSION, name, n_messages, json.dumps(fingerprint, ensure_ascii=False), card,
         json.dumps(facts, ensure_ascii=False), json.dumps(tuned if tuned is not None else old.get("tuned", {})),
         json.dumps(eval_ if eval_ is not None else old.get("eval", {}), ensure_ascii=False), _utcnow()))
    store.conn.commit()


# ---------------------------------------------------------------------------------------- corpus

def chat_rows(store, jid: str, before_ts: float | None = None) -> list:
    sql = ("SELECT rowid AS rowid_, sender_jid, from_me, text, type, timestamp FROM wa_messages WHERE chat_jid = ? "
           + ("AND timestamp < ? " if before_ts else "") + "ORDER BY timestamp, rowid")
    return store.conn.execute(sql, (jid, before_ts) if before_ts else (jid,)).fetchall()


def background_texts(store, jid: str) -> list[str]:
    rows = store.conn.execute(
        "SELECT text FROM wa_messages WHERE chat_jid != ? AND from_me = 0 AND text IS NOT NULL AND text != '' "
        "ORDER BY RANDOM() LIMIT ?", (jid, BACKGROUND_LIMIT)).fetchall()
    return [r["text"] for r in rows]


def active_hours(exs: list[P.Exchange]) -> list[int]:
    from collections import Counter

    c = Counter(U.local_dt(e.reply.start).hour for e in exs)
    return [h for h, _ in c.most_common(3)]


def build_fingerprint(store, jid: str, name: str = "", before_ts: float | None = None) -> tuple[dict, list[P.Exchange], list]:
    rows = chat_rows(store, jid, before_ts)
    exs = P.exchanges(rows)
    fp = P.fingerprint(exs, background_texts(store, jid), name=name, hours=active_hours(exs))
    return fp, exs, rows


# ------------------------------------------------------------------------------------------ card

def _extract_json(text: str) -> dict | None:
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        return None
    try:
        data = json.loads(text[a:b + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _verified(items: list, texts_norm: list[str]) -> tuple[list[dict], int]:
    kept, dropped = [], 0
    for it in items or []:
        if isinstance(it, dict) and P.verify_quote(str(it.get("quote", "")), texts_norm):
            kept.append(it)
        else:
            dropped += 1
    return kept, dropped


def build_card(
    store, llm: Any, config: dict[str, Any], jid: str, name: str, *, before_ts: float | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Fingerprint + verified persona card. Returns {'fingerprint', 'card', 'facts', 'stats'}."""
    from whatsapp.summarize import MAP_TOKENS

    model = config["models"]["background"]
    say = on_progress or (lambda m: None)
    say("Stil-Fingerabdruck wird gemessen ...")
    fp, exs, rows = build_fingerprint(store, jid, name, before_ts)
    if fp.get("n_msgs", 0) < MIN_THEM_MSGS:
        raise ValueError(f"nur {fp.get('n_msgs', 0)} Nachrichten von {name} - zu wenig fuer einen Klon (min. {MIN_THEM_MSGS})")
    their_texts = [t for e in exs for t in e.reply.texts]
    texts_norm = P.normalize_texts(their_texts)

    names = U.name_map(store, rows)
    lang = U.language_hint(their_texts[-600:])
    chunks = U.chunk_rows(rows, min(MAP_TOKENS, int(U.num_ctx(config, model) * 0.2)))
    slices: list[dict] = []
    dropped_total = 0
    for i, chunk in enumerate(chunks, 1):
        say(f"Persoenlichkeit lesen: Abschnitt {i}/{len(chunks)} ...")
        transcript = U.transcript(chunk, names, other=name, me="Ich")
        try:
            raw = U.ask(llm, config, _CARD_MAP.format(name=name, lang=lang), transcript, model=model, max_tokens=2500, temperature=0.1)
        except Exception:  # noqa: BLE001
            logger.warning("persona slice %s failed", i, exc_info=True)
            continue
        data = _extract_json(raw)
        if not data:
            continue
        for key in ("facts", "opinions", "reactions"):
            data[key], d = _verified(data.get(key, []), texts_norm)
            dropped_total += d
        slices.append(data)

    facts = _dedupe_facts([f for s in slices for f in s.get("facts", [])])
    merged = {
        "facts": facts[:120],
        "opinions": [o for s in slices for o in s.get("opinions", [])][:40],
        "reactions": [r for s in slices for r in s.get("reactions", [])][:50],
        "habits": _uniq([h for s in slices for h in s.get("habits", [])])[:30],
        "humor": [s.get("humor") for s in slices if s.get("humor")][-6:],
        "emotional_patterns": [s.get("emotional_patterns") for s in slices if s.get("emotional_patterns")][-6:],
        "relationship_over_time": [s.get("relationship") for s in slices if s.get("relationship")][-6:],
        "running_jokes": _uniq([j for s in slices for j in s.get("running_jokes", [])])[:25],
        "people": _uniq_people([p for s in slices for p in s.get("people", []) if isinstance(p, dict)])[:30],
    }
    say("Persoenlichkeitskarte wird geschrieben ...")
    card = U.ask(llm, config, _CARD_REDUCE.format(name=name), json.dumps(merged, ensure_ascii=False)[:60000], model=model,
                 max_tokens=2200, temperature=0.2) if slices else ""
    return {
        "fingerprint": fp, "card": card, "facts": facts,
        "stats": {"slices": len(chunks), "used": len(slices), "facts": len(facts), "dropped_unverified": dropped_total,
                  "lang": lang, "exchanges": len(exs)},
    }


def _uniq(items: list) -> list:
    seen, out = set(), []
    for it in items:
        key = str(it).strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _uniq_people(people: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in people:
        key = str(p.get("name", "")).strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _dedupe_facts(facts: list[dict]) -> list[dict]:
    seen, out = set(), []
    for f in sorted(facts, key=lambda x: str(x.get("date", "")), reverse=True):
        key = re.sub(r"\W+", " ", str(f.get("fact", "")).lower()).strip()
        if key and key not in seen:
            seen.add(key)
            out.append({"fact": str(f["fact"]), "date": str(f.get("date", "")), "quote": str(f.get("quote", ""))})
    return out


# ----------------------------------------------------------------------------------- retrieval

def _words(text: str) -> set[str]:
    return {w for w in P.tokens(text) if w not in P._STOP and len(w) > 2}


def similar_pairs(store, llm: Any, config: dict[str, Any], exs: list[P.Exchange], text: str, k: int = K_SIMILAR) -> list[tuple[str, list[str]]]:
    """(what Ich wrote, how the person answered) for the situations most similar to `text`. Embedding search first
    (multilingual model on CPU/RAM); word overlap as fallback and to fill up."""
    with_stim = [e for e in exs if e.stimulus is not None and e.reply.texts]
    if not with_stim or not text.strip():
        return []
    by_rowid = {e.stimulus.rows[-1]["rowid_"]: e for e in with_stim}
    picked: list[P.Exchange] = []
    try:
        from agent.memory.vectors import VectorIndex

        vectors = VectorIndex(store)
        if vectors.available:
            emb = llm.embed([text], model=config["models"]["embed"])[0]
            for _t, _kind, ref, dist in vectors.search(emb, k=400, kinds=["wa_message"]):
                if dist is not None and dist > 0.95:
                    break
                e = by_rowid.get(ref)
                if e and e not in picked:
                    picked.append(e)
                if len(picked) >= k:
                    break
    except Exception:  # noqa: BLE001
        logger.debug("embedding retrieval unavailable, using word overlap", exc_info=True)
    if len(picked) < k:
        q = _words(text)
        scored = []
        for e in with_stim:
            if e in picked:
                continue
            w = _words(" ".join(e.stimulus.texts))
            if q and w:
                scored.append((len(q & w) / len(q | w), e))
        scored.sort(key=lambda x: -x[0])
        picked += [e for s, e in scored[: k - len(picked)] if s > 0]
    return [(" / ".join(e.stimulus.texts)[:300], e.reply.texts[:6]) for e in picked[:k]]


def recent_pairs(exs: list[P.Exchange], k: int = K_RECENT) -> list[tuple[str, list[str]]]:
    with_stim = [e for e in exs if e.stimulus is not None and e.reply.texts]
    return [(" / ".join(e.stimulus.texts)[:300], e.reply.texts[:6]) for e in with_stim[-k:]]


def pick_facts(facts: list[dict], context: str, k: int = K_FACTS) -> list[dict]:
    """The facts that overlap most with the conversation, newest first among equals."""
    q = _words(context)
    return sorted(facts, key=lambda f: (len(q & _words(f["fact"])), str(f.get("date", ""))), reverse=True)[:k]


# ---------------------------------------------------------------------------------- generation

def _examples_block(name: str, pairs: list[tuple[str, list[str]]], recent: list[tuple[str, list[str]]]) -> str:
    if not pairs and not recent:
        return ""
    def fmt(title, ps):
        return f"{title}\n" + "\n".join(f"Ich: {a}\n{name}: " + "\n".join(b) + "\n" for a, b in ps) if ps else ""
    return fmt(f"REAL EXAMPLES - how {name} answered similar things in the past (copy the voice, not the content):", pairs) + \
        ("\n" if pairs and recent else "") + fmt(f"REAL EXAMPLES - {name}'s most recent replies (current form of the voice):", recent) + "\n"


def _transcript(name: str, history: list[tuple[str, str]]) -> str:
    return "\n".join(f"{'Ich' if who == 'me' else name}: {text}" for who, text in history)


def build_prompt(card: dict[str, Any], name: str, user_text: str, history: list[tuple[str, str]],
                 pairs: list, recent: list, user_label: str = "dem Nutzer") -> tuple[str, str]:
    fp = card["fingerprint"]
    facts = pick_facts(card.get("facts", []), user_text + " " + " ".join(t for _, t in history[-6:]))
    system = _GEN_SYSTEM.format(
        name=name, user=user_label, card=card["card"] or "(no card - rely on the examples)",
        n_msgs=fp.get("n_msgs", 0), rules=P.rules_text(fp) or "-",
        facts="\n".join(f"- {f['fact']} ({f['date']})" for f in facts) or "(none known)",
        examples=_examples_block(name, pairs, recent))
    convo = _transcript(name, history + [("me", user_text)])
    return system, f"{convo}\n{name}:"


def real_samples(exs: list[P.Exchange], k: int = 12, seed: int = 7) -> list[str]:
    msgs = [t for e in exs for t in e.reply.texts if 2 <= len(t) <= 200]
    random.Random(seed).shuffle(msgs)
    return msgs[:k]


def reply_as(
    store, llm: Any, config: dict[str, Any], jid: str, user_text: str, *, history: list[tuple[str, str]] | None = None,
    n: int = DEFAULT_N, judge: bool = True, card: dict | None = None, exs: list[P.Exchange] | None = None,
    before_ts: float | None = None, plain: bool = False, on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The clone's next message(s). `plain=True` is the control: a bare 'write like X' prompt with no engine.
    Returns {'messages': [...], 'candidates': [{'messages', 'style', 'sem', 'ai', 'judge', 'score'}], 'chosen': i}."""
    card = card or load_card(store, jid)
    if not card:
        raise ValueError(f"No clone built yet - run `{brand.CMD} wa persona build` first.")
    name = card["name"] or "Person"
    model = config["models"]["background"]
    say = on_progress or (lambda m: None)
    if exs is None:
        rows = chat_rows(store, jid, before_ts)
        exs = P.exchanges(rows)
    if history is None:
        tail = [("me" if r["from_me"] else "them", (r["text"] or "").strip()) for r in chat_rows(store, jid, before_ts)[-14:] if (r["text"] or "").strip()]
        history = tail
    fp = card["fingerprint"]
    if plain:
        system = f"You are {name}. Write {name}'s next WhatsApp message to Ich in German. Output only the message."
        user = _transcript(name, history + [("me", user_text)]) + f"\n{name}:"
        raw = U.ask(llm, config, system, user, model=model, max_tokens=200, temperature=0.8)
        msgs = P.parse_messages(raw, speakers=(name, "Ich"))
        return {"messages": msgs, "candidates": [{"messages": msgs}], "chosen": 0}

    say("aehnliche Situationen suchen ...")
    pairs = similar_pairs(store, llm, config, exs, user_text)
    recent = recent_pairs(exs)
    system, user = build_prompt(card, name, user_text, history, pairs, recent)
    opts = {"top_p": 0.95, "top_k": 60, "repeat_penalty": 1.05}
    temp = float((card.get("tuned") or {}).get("temperature", 0.95))
    max_msgs = max(2, int(fp.get("burst_p90", 3)) + 1)

    cands: list[dict[str, Any]] = []
    # the trained adapter writes candidates on the CPU while the 27B generates on the GPUs
    adapter_out: list[list[str]] = []
    adapter_thread = None
    try:
        from whatsapp import persona_adapter as AD

        if AD.available(name, jid):
            n_ad = int((config.get("whatsapp") or {}).get("adapter_candidates", 3))
            adapter_thread = threading.Thread(
                target=lambda: adapter_out.extend(AD.candidates(name, history, user_text, n_ad, max_msgs=max(2, int(fp.get("burst_p90", 3)) + 1), jid=jid)),
                daemon=True)
            adapter_thread.start()
    except Exception:  # noqa: BLE001 - the adapter is optional
        logger.warning("adapter not started", exc_info=True)
    for i in range(max(1, n)):
        say(f"Kandidat {i + 1}/{n} ...")
        try:
            raw = U.ask(llm, config, system, user, model=model, max_tokens=220, temperature=temp, options=opts)
        except Exception:  # noqa: BLE001
            logger.warning("candidate generation failed", exc_info=True)
            continue
        msgs = P.parse_messages(raw, max_msgs=max_msgs, speakers=(name, "Ich"))
        if msgs:
            dist, parts = P.style_distance(fp, msgs)
            cands.append({"messages": msgs, "style": dist, "parts": parts, "ai": P.ai_ism_hits(msgs), "src": "27B"})
    if adapter_thread is not None:
        say("Adapter-Kandidaten ...")
        adapter_thread.join(timeout=300)
        for msgs in adapter_out:
            dist, parts = P.style_distance(fp, msgs)
            cands.append({"messages": msgs, "style": dist, "parts": parts, "ai": P.ai_ism_hits(msgs), "src": "adapter"})
    if not cands:
        return {"messages": [], "candidates": [], "chosen": -1}

    # semantic fit to his real replies in similar situations (CPU embedding); silently skipped when unavailable
    real_replies = [" ".join(b) for _a, b in pairs] or [" ".join(b) for _a, b in recent]
    try:
        vecs = llm.embed(real_replies + [" ".join(c["messages"]) for c in cands], model=config["models"]["embed"])
        ref, cv = vecs[:len(real_replies)], vecs[len(real_replies):]
        for c, v in zip(cands, cv):
            sims = sorted((_cos(v, r) for r in ref), reverse=True)[:3]
            c["sem"] = round(sum(sims) / len(sims), 3) if sims else 0.0
    except Exception:  # noqa: BLE001
        for c in cands:
            c["sem"] = 0.0
    for c in cands:
        c["score"] = c["style"] - 1.5 * c["sem"]

    order = sorted(range(len(cands)), key=lambda i: cands[i]["score"])
    if judge and len(order) > 1:
        top = order[:3]
        say("blinder Richter ...")
        letters = "ABC"
        real = "\n".join(f"- {m}" for m in real_samples(exs))
        shown = "\n".join(f"{letters[j]}: " + " | ".join(cands[i]["messages"]) for j, i in enumerate(top))
        try:
            ans = U.ask(llm, config, _JUDGE.format(name=name),
                        f"REAL messages by {name}:\n{real}\n\nSituation:\n{_transcript(name, history + [('me', user_text)])}\n\n"
                        f"Candidates:\n{shown}\n\nWhich letter?", model=model, max_tokens=8, temperature=0.0)
            m = re.search(r"[ABC]", ans.upper())
            if m and letters.index(m.group(0)) < len(top):
                cands[top[letters.index(m.group(0))]]["judge"] = True
                cands[top[letters.index(m.group(0))]]["score"] -= 0.8
        except Exception:  # noqa: BLE001
            pass
    best = min(range(len(cands)), key=lambda i: cands[i]["score"])
    return {"messages": cands[best]["messages"], "candidates": cands, "chosen": best, "pairs": len(pairs)}


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ----------------------------------------------------------------------------------- backtest

def evaluate(
    store, llm: Any, config: dict[str, Any], jid: str, *, k: int = 24, holdout: float = 0.2, n: int = 4,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Replay held-out exchanges the engine never saw (fingerprint, retrieval and examples use only the older part) and
    compare clone and real reply: style distance, embedding similarity and a blind A/B test, with a plain-prompt control.
    The persona CARD is the stored one (built on all data) - it carries facts, so a held-out fact could leak; the style
    numbers are leak-free, the A/B test is a slightly optimistic estimate and is reported as such."""
    card = load_card(store, jid)
    if not card:
        raise ValueError(f"No clone built yet - run `{brand.CMD} wa persona build` first.")
    name = card["name"]
    say = on_progress or (lambda m: None)
    rows_all = chat_rows(store, jid)
    exs_all = P.exchanges(rows_all)
    cand = [e for e in exs_all if e.stimulus is not None and e.reply.texts]
    if len(cand) < 30:
        raise ValueError("zu wenig Austausch fuer einen Rueckwaertstest")
    cut_idx = int(len(cand) * (1 - holdout))
    cutoff = cand[cut_idx].reply.start
    test = cand[cut_idx:]
    random.Random(11).shuffle(test)
    test = test[:k]
    train_fp, train_exs, _rows = build_fingerprint(store, jid, name, before_ts=cutoff)
    train_card = dict(card, fingerprint=train_fp)
    res: dict[str, Any] = {"k": len(test), "cutoff": U.day_of(cutoff), "n_candidates": n, "rows": []}
    agg = {"engine": {"style": [], "sem": [], "fooled": []}, "plain": {"style": [], "sem": [], "fooled": []}, "real": {"style": []}}
    model = config["models"]["background"]
    rng = random.Random(5)
    for i, e in enumerate(test, 1):
        say(f"Test {i}/{len(test)} ...")
        stim = " ".join(e.stimulus.texts)
        history = [("me" if r["from_me"] else "them", (r["text"] or "").strip()) for r in e.context[-12:] if (r["text"] or "").strip()]
        real = e.reply.texts
        eng = reply_as(store, llm, config, jid, stim, history=history, n=n, judge=True, card=train_card, exs=[x for x in train_exs], before_ts=cutoff)
        pln = reply_as(store, llm, config, jid, stim, history=history, card=train_card, plain=True)
        agg["real"]["style"].append(P.style_distance(train_fp, real)[0])
        for label, r in (("engine", eng), ("plain", pln)):
            msgs = r["messages"] or ["?"]
            agg[label]["style"].append(P.style_distance(train_fp, msgs)[0])
            try:
                v = llm.embed([" ".join(real), " ".join(msgs)], model=config["models"]["embed"])
                agg[label]["sem"].append(_cos(v[0], v[1]))
            except Exception:  # noqa: BLE001
                pass
            order = ["clone", "real"]
            rng.shuffle(order)
            a, b = (msgs if order[0] == "clone" else real), (real if order[0] == "clone" else msgs)
            try:
                ans = U.ask(llm, config, _AB_JUDGE.format(name=name),
                            f"Situation:\n{_transcript(name, history + [('me', stim)])}\n\nA: {' | '.join(a)}\nB: {' | '.join(b)}\n\nWhich is real?",
                            model=model, max_tokens=6, temperature=0.0)
                pick = "A" if "A" in ans.upper()[:3] else "B"
                real_letter = "A" if order[0] == "real" else "B"
                agg[label]["fooled"].append(1 if pick != real_letter else 0)
            except Exception:  # noqa: BLE001
                pass
        res["rows"].append({"stimulus": stim[:120], "real": real, "engine": eng["messages"], "plain": pln["messages"]})

    def mean(xs):
        return round(sum(xs) / len(xs), 3) if xs else None

    res["summary"] = {
        label: {"style_distance": mean(a["style"]), **({"embedding_similarity": mean(a["sem"]), "fooled_judge_rate": mean(a["fooled"])} if label != "real" else {})}
        for label, a in agg.items()
    }
    return res


def format_eval(res: dict[str, Any]) -> str:
    s = res["summary"]
    lines = [f"Rueckwaertstest an {res['k']} echten Austauschen nach {res['cutoff']} (Engine kannte nur Aelteres; {res['n_candidates']} Kandidaten):",
             f"  echte Antworten      Stil-Abstand {s['real']['style_distance']}   (so nah kommt selbst die echte Person an ihren Durchschnitt)",
             f"  Engine (dieser Klon) Stil-Abstand {s['engine']['style_distance']}   Aehnlichkeit zur echten Antwort {s['engine']['embedding_similarity']}   Richter getaeuscht {s['engine']['fooled_judge_rate']}",
             f"  Kontrolle (nur Prompt) Stil-Abstand {s['plain']['style_distance']}   Aehnlichkeit {s['plain']['embedding_similarity']}   Richter getaeuscht {s['plain']['fooled_judge_rate']}",
             "  (Stil-Abstand: kleiner ist besser. 'Richter getaeuscht': 0.5 waere nicht unterscheidbar. Die Karte kennt auch die Testzeit,",
             "   der Richter-Wert ist daher eher optimistisch; die Stil-Zahlen sind sauber getrennt.)"]
    return "\n".join(lines)


# -------------------------------------------------------------------------------------- export

def export_sft(store, jid: str, out_dir: Path | None = None, *, window_rows: int = 12, val_share: float = 0.05) -> dict[str, Any]:
    """Training data for a later LoRA fine-tune: ChatML, system = persona card + rules, user = Ich, assistant = the person.
    Split by time (the newest `val_share` is validation). No training happens here."""
    card = load_card(store, jid)
    if not card:
        raise ValueError(f"No clone built yet - run `{brand.CMD} wa persona build` first.")
    name = card["name"]
    rows = chat_rows(store, jid)
    exs = [e for e in P.exchanges(rows) if e.reply.texts and e.stimulus is not None]
    system = (f"Du bist {name} und schreibst auf WhatsApp mit Ich. Schreibe genau wie {name}.\n\n{card['card']}\n\n"
              f"Schreibregeln:\n{P.rules_text(card['fingerprint'])}")
    from whatsapp import persona_adapter as AD

    out_dir = out_dir or AD.persona_dir(name, jid)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps({"jid": jid, "name": name}, ensure_ascii=False), encoding="utf-8")
    samples = []
    for e in exs:
        ctx = e.context[-window_rows:]
        turns = P.segment_turns(ctx)
        msgs = [{"role": "system", "content": system}]
        for t in turns:
            if not t.texts:
                continue
            msgs.append({"role": "assistant" if t.side == "them" else "user", "content": "\n".join(t.texts)})
        while len(msgs) > 1 and msgs[1]["role"] == "assistant":
            del msgs[1]
        if len(msgs) < 2:
            continue
        if msgs[-1]["role"] != "user":
            continue                     # the context must end on the user's turn that the person answers
        msgs.append({"role": "assistant", "content": "\n".join(e.reply.texts)})
        samples.append({"messages": msgs, "ts": e.reply.start})
    samples.sort(key=lambda s: s["ts"])
    cut = max(1, int(len(samples) * (1 - val_share)))
    for fname, part in (("train.jsonl", samples[:cut]), ("val.jsonl", samples[cut:])):
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            for s in part:
                f.write(json.dumps({"messages": s["messages"]}, ensure_ascii=False) + "\n")
    return {"dir": str(out_dir), "train": cut, "val": len(samples) - cut}
