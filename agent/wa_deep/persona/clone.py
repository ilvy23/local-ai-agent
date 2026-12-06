"""Persona clone for short chats: no fine-tuning, a prompt built from the contact's REAL messages (speech rules measured from them,
retrieved example exchanges). Every output is a labelled simulation and cannot be sent anywhere.

INTEGRATION NOTE (for the wiring in agent/wa_private.py, not done here): the existing private plugin persona (persona.py, card +
n-best + backtest, ~/.config/agent/plugins/whatsapp) stays as it is for long chats with enough data. For short chats call
`reply()` / `evaluate()` from here with a ChatContext (context.ChatContext.load), an `llm(messages)->str` (llm_gate) and, optionally,
`embed=embed.OllamaEmbedder(...)` and `card=<stored persona card text>`.
Always print `out.render()` (it carries the label). Nothing in this package imports a bridge or sender."""
from __future__ import annotations

from dataclasses import dataclass, field

from agent.wa_deep import findings, prompts
from agent.wa_deep.embed import cos

from agent.wa_deep.persona import corpus, rag, style

LABEL = "SIMULATION, not the person"
CAN_SEND = False                  # there is no send path in this package; flipping this flag does nothing but fail the assert below
THIN_MSGS = 40                    # below this many real contact messages the prompt switches to "thin data" rules


def assert_cannot_send() -> None:
    assert CAN_SEND is False, "persona clones can never send messages"
    assert not any(hasattr(CloneOutput, a) for a in ("send", "deliver", "post")), "CloneOutput must not grow a send method"


@dataclass(frozen=True)
class CloneOutput:
    messages: list[str]
    label: str = LABEL
    thin_data: bool = False
    style_distance: float | None = None
    candidates: list[dict] = field(default_factory=list)
    examples_used: int = 0
    strategy: str = ""
    own_words: int = 0               # earlier real messages of the contact used as facts/opinions
    judged: bool = False             # the authenticity judge ranked the candidates
    group_msgs: int = 0              # the contact's own group-chat messages used (small-chat booster)
    borrowed: int = 0                # style-reference lines from the closest-writing other contacts (form only)
    habits: int = 0                  # measured spelling habits applied
    sent: bool = False                # always False: a clone output is never delivered anywhere

    def render(self) -> str:
        return f"[{self.label}]\n" + "\n".join(self.messages) + f"\n[{self.label}]"


RECENT_MIN, RECENT_SHARE = 60, 0.3      # the "current era": the contact's last 30 % of messages, at least 60
JUDGE_REAL = 12                          # real recent messages shown to the authenticity judge


def era_features(ctx, before_n: int | None = None) -> dict:
    """Style of the contact's most recent messages. Measured: a chat's last quarter can have ~3x longer messages than
    before; whole-chat averages made the clone sound like the person's older self (clone 96 vs real 245 characters)."""
    bursts = corpus.contact_replies([m for m in ctx.msgs if before_n is None or m.n < before_n])
    total = sum(len(b) for b in bursts)
    keep, cnt = [], 0
    for b in reversed(bursts):
        if cnt >= max(RECENT_MIN, total * RECENT_SHARE):
            break
        keep.append(b)
        cnt += len(b)
    keep.reverse()
    return style.features([t for b in keep for t in b], [len(b) for b in keep])


def own_words(ctx, query: str, *, before_n: int | None = None, vecs: dict | None = None, embed=None, k: int = 8, more: list = ()) -> list:
    """The contact's own earlier messages about this topic (opinions, facts, plans), so the clone answers from what the person really
    said instead of inventing. Lexical overlap plus cached message vectors (embed.ensure) when given."""
    pool = [m for m in ctx.msgs if m.is_text and not m.from_me and len(m.text) >= 12 and (before_n is None or m.n < before_n)]
    pool += [g for g in more if len(g.text) >= 12]                    # group messages (extra.GroupMsg: ts + text, no vector)
    q = corpus.words(query)
    if not pool or not q and not vecs:
        return []
    qv = embed([query])[0] if vecs and embed is not None else None
    scored = []
    for m in pool:
        lex = len(q & corpus.words(m.text)) / (len(q) or 1)
        n = getattr(m, "n", None)
        sem = max(cos(qv, vecs[n]), 0.0) if qv is not None and n in vecs else 0.0
        sc = 0.5 * lex + 0.5 * sem if qv is not None else lex
        if lex > 0 or sem >= 0.55:
            scored.append((sc, m))
    top = sorted(scored, key=lambda x: -x[0])[:k]
    return sorted((m for _, m in top), key=lambda m: m.ts)


def length_target(examples: list[corpus.Exchange], real: dict, recent: list[corpus.Exchange] = ()) -> str:
    """Concrete per-reply length goal from the real replies to similar messages and the most recent replies (fallback: medians)."""
    lens = sorted(len(t) for e in [*examples, *recent] for t in e.reply if t.strip())
    bursts = sorted(len(e.reply) for e in [*examples, *recent] if e.reply)
    per = lens[len(lens) // 2] if lens else real["len_p50"]
    nb = bursts[len(bursts) // 2] if bursts else 1
    return (f"LENGTH: aim for about {per:.0f} characters per message and {nb} message{'s' if nb != 1 else ''} in total, like the real "
            f"replies above; never longer than {max(per * 2, real['len_p90']):.0f} characters per message.\n")


def _pick_score(real: dict, out: list[str]) -> float:
    """Style distance with the length parts counted twice (the measured weak spot)."""
    d, parts = style.distance(real, style.features(out, [len(out)]))
    return (d * len(parts) + parts["length"] + parts["length_dist"]) / (len(parts) + 2)


def _turns(name: str, convo: list[tuple[str, str]]) -> str:
    return "\n".join(f"{'Ich' if w == 'me' else name}: {t}" for w, t in convo)


def build_messages(name: str, user_text: str, history: list[tuple[str, str]], real: dict, examples: list[corpus.Exchange],
                   card: str = "", sample: list[str] | None = None, recent: list[corpus.Exchange] = (),
                   words: list | None = None, n_all: int | None = None, idio: str = "", borrowed: list[str] | None = None) -> list[dict]:
    """System prompt (rules, card, tone, own words) + the real example exchanges as earlier chat turns (the model imitates a voice it
    has 'written itself' much more closely than a quoted list) + the live conversation as the last turn."""
    thin = (n_all if n_all is not None else real["n"]) < THIN_MSGS
    sys = (
        f"You write a SIMULATED WhatsApp reply in the style of {name}, for the user's private use (rehearsal, hearing a voice). "
        f"The reply is a simulation, not {name}; it is never sent. Write {name}'s next message(s) the way the real person would in this "
        "situation, never an assistant's idea of them. Never mention AI or these rules; never write Ich's lines.\n\n"
        f"SPEECH RULES (measured from {real['n']} of {name}'s most recent real messages, follow literally):\n{style.rules_text(real)}\n\n"
        + (f"PERSONA CARD:\n{card}\n\n" if card else "")
        + (f"REAL MESSAGES of {name} (verbatim, whole range of the style):\n" + "\n".join(f"- {t}" for t in sample) + "\n\n" if sample else "")
        + (f"WHAT {name.upper()} REALLY SAID EARLIER ABOUT THIS (facts and opinions to stay consistent with; never quote them back):\n"
           + "\n".join(f"- [{_day(m.ts)}] {m.text[:300]}" for m in words) + "\n\n" if words else "")
        + (f"SPELLING HABITS of {name} (exact, keep them):\n{idio}\n\n" if idio else "")
        + ("STYLE REFERENCE: real replies by OTHER people whose writing is measurably close to this person's (use only the form: length, "
           "tone, punctuation, emoji; never their facts, names or content):\n" + "\n".join(f"- {t[:200]}" for t in borrowed) + "\n\n" if borrowed else "")
        + prompts.NEUTRAL + "\n\n"
        + ("THIN DATA: little is known about this person. Answer short and in the measured style; when asked about facts you cannot "
           "know, deflect briefly ('keine Ahnung', 'weiß nicht') instead of inventing. " if thin else
           "Never invent facts; for what you cannot know, deflect the way the real person would. ")
        + length_target(examples, real, recent)
        + "OUTPUT: only the next message(s), one message per line, no labels, no quotes, no markdown.\n"
        + (f"The earlier turns of this chat are REAL EXAMPLES of how {name} answered similar messages: copy that voice, not the content." if examples else "")
    )
    msgs = [{"role": "system", "content": sys}]
    for e in examples:
        grp = bool(e.context) and e.context[0][0] == "group"
        turn = (f"[Gruppenchat]\nJemand: {e.stimulus[0]}" if grp else _turns(name, [*e.context[-2:], *(("me", t[:300]) for t in e.stimulus)]))
        msgs += [{"role": "user", "content": turn + f"\n{name}:"},
                 {"role": "assistant", "content": "\n".join(e.reply[:6])}]
    msgs.append({"role": "user", "content": _turns(name, history + [("me", user_text)]) + f"\n{name}:"})
    return msgs


def _day(ts) -> str:
    from datetime import datetime

    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts else "?"


def judge_rank(llm, name: str, real_msgs: list[str], convo: str, cands: list[list[str]]) -> list[int] | None:
    """Authenticity judge: which candidate most likely came from the real person? -> candidate indices, best first (None on failure).
    One extra call; the style numbers alone cannot tell a fitting reply from a generic one with the right length."""
    if len(cands) < 2 or not real_msgs:
        return None
    body = (f"REAL messages by {name}:\n" + "\n".join(f"- {t[:200]}" for t in real_msgs) + f"\n\nCONVERSATION:\n{convo}\n\nCANDIDATE replies:\n"
            + "\n".join(f"{i + 1}. " + " / ".join(c) for i, c in enumerate(cands))
            + '\n\nRank the candidates by how likely the REAL person wrote them (voice, wording, length, what they would say here). '
              'Answer JSON only: {"ranking": [best candidate number, ..., worst]}')
    obj = findings.chat_json(llm, [{"role": "user", "content": body}], retries=0)
    rk = obj.get("ranking") if isinstance(obj, dict) else None
    try:
        order = [int(x) - 1 for x in rk if 0 < int(x) <= len(cands)]
    except (TypeError, ValueError):
        return None
    return list(dict.fromkeys(order)) or None


def parse(raw: str, name: str, max_msgs: int = 6) -> list[str]:
    out = []
    for ln in (raw or "").splitlines():
        ln = ln.strip().removeprefix(f"{name}:").strip()
        if ln and not ln.startswith("Ich:"):
            out.append(ln)
    return out[:max_msgs]


def strategy(n_contact_msgs: int) -> str:
    return "few-shot/RAG (thin data)" if n_contact_msgs < THIN_MSGS else "few-shot/RAG (enough data to consider a fine-tune)"


def reply(ctx, user_text: str, llm, *, history: list[tuple[str, str]] | None = None, n: int = 3, k: int = 6, embed=None, card: str = "",
          before_n: int | None = None, vecs: dict | None = None, judge: bool = True, extra=None, boost: bool = True) -> CloneOutput:
    """n candidates; the winner is the one the authenticity judge ranks best, ties broken by closeness to the contact's CURRENT style.
    before_n limits examples, measured style and own words to older messages (evaluate uses it so the real reply never leaks)."""
    assert_cannot_send()
    from agent.wa_deep.persona import extra as X

    older = [m for m in ctx.msgs if before_n is None or m.n < before_n]
    cut = ctx.get(before_n) if before_n is not None else None
    grp = extra.group_before(cut.ts if cut else None) if extra is not None and boost else []
    chat_txt = [t for b in corpus.contact_replies(older) for t in b]
    n_all = len(chat_txt) + len(grp)
    real = era_features(ctx, before_n)
    if grp and len(chat_txt) < 2 * RECENT_MIN:          # small chat: the person's group messages carry the style too
        merged = sorted([(m.ts, m.text) for m in older if m.is_text and not m.from_me] + [(g.ts, g.text) for g in grp])
        real = style.features([t for _, t in merged[-200:]], [len(b) for b in corpus.contact_replies(older)])
    pool = corpus.training_examples(corpus.exchanges(ctx)) + X.group_exchanges(grp)[-200:]
    exs = rag.retrieve(pool, user_text, k, embed=embed, before_n=before_n) or [e for e in pool if before_n is None or e.n < before_n][-3:]
    recent = [e for e in corpus.exchanges(ctx) if before_n is None or e.n < before_n][-4:]
    shown = sorted({e.n: e for e in [*exs, *recent]}.values(), key=lambda e: e.n)        # similar + most recent, oldest first
    era_txt = (chat_txt if len(chat_txt) >= 2 * RECENT_MIN else [t for _, t in sorted(
        [(m.ts, m.text) for m in older if m.is_text and not m.from_me] + [(g.ts, g.text) for g in grp])])[-max(RECENT_MIN, 200):]
    sample = corpus.balanced_sample(era_txt, 20)
    words = own_words(ctx, user_text, before_n=before_n, vecs=vecs, embed=embed, more=grp)
    idio = X.idiolect(chat_txt + [g.text for g in grp], extra.ref) if extra is not None and boost else None
    borrowed = []
    if extra is not None and boost and n_all < 2 * THIN_MSGS:       # very thin: borrow the form of the closest writers
        for nb in X.closest_neighbours(extra, real):
            borrowed += [t for e in rag.retrieve(corpus.training_examples(nb), user_text, 2) or nb[-2:] for t in e.reply[:2]]
    if history is None:
        history = [("me" if m.from_me else "them", m.text) for m in older if m.is_text][-12:]
    msgs = build_messages(ctx.other, user_text, history, real, shown, card, sample, recent, words, n_all,
                          X.idiolect_text(idio) if idio else "", borrowed)
    cands = []
    for _ in range(max(1, n)):
        out = parse(llm(msgs), ctx.other)
        if out and boost:
            out = X.enforce(out, real, idio)
        if out:
            cands.append({"messages": out, "distance": style.distance(real, style.features(out, [len(out)]))[0], "pick": _pick_score(real, out)})
    if not cands:
        return CloneOutput([], thin_data=n_all < THIN_MSGS, examples_used=len(shown))
    order = judge_rank(llm, ctx.other, era_txt[-JUDGE_REAL:], _turns(ctx.other, (history + [("me", user_text)])[-6:]),
                       [c["messages"] for c in cands]) if judge else None
    for i, c in enumerate(cands):
        c["judge_rank"] = order.index(i) if order and i in order else None
        # the judge decides; style distance (0..1) only separates candidates it ranked equally or left out
        c["final"] = (c["judge_rank"] if c["judge_rank"] is not None else len(cands)) + c["pick"]
    best = min(cands, key=lambda c: c["final"])
    return CloneOutput(best["messages"], thin_data=n_all < THIN_MSGS, style_distance=round(best["distance"], 3),
                       candidates=cands, examples_used=len(shown), strategy=strategy(n_all), own_words=len(words), judged=bool(order),
                       group_msgs=len(grp), borrowed=len(borrowed), habits=len((idio or {}).get("subs", {})))


CARD_CHARS = 250_000                     # transcript tail for the card (~80k tokens, fits the 27B's context)


def build_card(ctx, llm, *, before_n: int | None = None) -> str:
    """Persona card of the contact from the whole chat (only messages before `before_n`): what is going on in their life lately,
    tastes in their own words, how they talk to the user, stated opinions. Content knowledge for the clone; v2 measured style at
    0.87 but content similarity only 0.70. Plain text, at most ~14 lines."""
    tx = ctx.transcript(end_n=before_n - 1 if before_n else None, ids=False)[-CARD_CHARS:]
    if not tx.strip():
        return ""
    task = (f"Write a PERSONA CARD of {ctx.other} for a simulation that has to answer like them. Use only what the messages above show. "
            "German, at most 14 short lines:\n- what is going on in their life lately (newest first, with month)\n- interests and tastes, "
            "in their own words where possible\n- how they talk to Ich: tone, nicknames, running jokes\n- opinions they clearly stated\n"
            "- how conversations with them usually go (do they ask back, change topic, send several short messages)\n"
            "No psychological labels, no guesses, no quotes longer than a few words.")
    out = llm([{"role": "system", "content": prompts.NEUTRAL}, {"role": "user", "content": f"CHAT:\n{tx}\n\n{task}"}])
    return (out or "").strip()[:3000]


def reply_tuned(ctx, user_text: str, voice, *, history: list[tuple[str, str]] | None = None, n: int = 3, before_n: int | None = None,
                extra=None) -> CloneOutput:
    """Reply with the fine-tuned WhatsApp-voice model (persona/train_data.py format): compact header measured from the person's past
    messages (chat + groups), up to 3 similar real exchanges, the last turns. Candidates go through the style enforcer; the closest
    to the measured style wins (no judge here: the voice model is not a reasoning model)."""
    from agent.wa_deep.persona import extra as X, train_data as T

    assert_cannot_send()
    older = [m for m in ctx.msgs if before_n is None or m.n < before_n]
    cut = ctx.get(before_n) if before_n is not None else None
    grp = extra.group_before(cut.ts if cut else None) if extra is not None else []
    texts = [t for _, t in sorted([(m.ts, m.text) for m in older if m.is_text and not m.from_me] + [(g.ts, g.text) for g in grp])]
    real = style.features(texts[-200:], [len(b) for b in corpus.contact_replies(older)])
    idio = X.idiolect(texts, extra.ref) if extra is not None else None
    pool = corpus.training_examples([e for e in corpus.exchanges(ctx) if before_n is None or e.n < before_n]) + X.group_exchanges(grp)[-200:]
    shots = rag.retrieve(pool, user_text, 3) or pool[-2:]
    if history is None:
        history = [("me" if m.from_me else "them", m.text) for m in older if m.is_text][-8:]
    convo = "\n".join(f"{'Ich' if w == 'me' else T.NAME}: {t[:400]}" for w, t in (history[-8:] + [("me", user_text)]))
    facts = T.related(texts, user_text)
    msgs = T.compact_messages(T.NAME, real, X.idiolect_text(idio) if idio else "", shots[:3], convo, facts)
    cands = []
    for _ in range(max(1, n)):
        out = parse(voice(msgs), T.NAME)
        out = X.enforce(out, real, idio) if out else out
        if out:
            cands.append({"messages": out, "distance": style.distance(real, style.features(out, [len(out)]))[0], "pick": _pick_score(real, out)})
    if not cands:
        return CloneOutput([], thin_data=len(texts) < THIN_MSGS, examples_used=len(shots))
    best = min(cands, key=lambda c: c["pick"])
    return CloneOutput(best["messages"], thin_data=len(texts) < THIN_MSGS, style_distance=round(best["distance"], 3), candidates=cands,
                       examples_used=len(shots[:3]), strategy="fine-tuned WhatsApp voice", group_msgs=len(grp), own_words=len(facts),
                       habits=len((idio or {}).get("subs", {})))


def _guess_real(llm, name: str, convo: str, real: list[str], clone_msgs: list[str], flip: bool) -> bool | None:
    """Blind test: the judge sees both replies in a fixed pseudo-random order and names the real one. -> True when it was fooled."""
    a, b = (clone_msgs, real) if flip else (real, clone_msgs)
    obj = findings.chat_json(llm, [{"role": "user", "content":
        f"CONVERSATION:\n{convo}\n\nTwo possible next replies by {name}. One is real, one was written by an imitator.\n"
        f"A: {' / '.join(a)}\nB: {' / '.join(b)}\n\nWhich one is real? Answer JSON only: {{\"real\": \"A\" or \"B\"}}"}], retries=0)
    pick = str((obj or {}).get("real", "")).strip().upper()[:1] if isinstance(obj, dict) else ""
    if pick not in ("A", "B"):
        return None
    return (pick == "A") == flip          # picked the clone's slot


def evaluate(ctx, llm, *, k: int = 20, holdout: float = 0.25, embed=None, card: str = "", n: int = 2,
             vecs: dict | None = None, blind: bool = True, extra=None, boost: bool = True, thin: int | None = None, voice=None,
             card_fn=None) -> dict:
    """Replay the newest real exchanges. Each case sees the whole chat up to (not including) its real reply, like real use.
    Reports style distance (real vs clone), the person's own drift (older vs newer real style), content similarity of clone vs real
    reply (embedding, when given) and a blind test. thin=N simulates a small chat: each case only sees the contact's last N messages
    of this chat (plus the boosters, unless boost=False). voice = the fine-tuned model: it writes the replies, `llm` stays the judge;
    all replies are generated first and judged afterwards, so the two models never have to share the GPUs: how often a judge mistakes the clone for the real reply (50 % = indistinguishable)."""
    assert_cannot_send()
    exs = corpus.exchanges(ctx)
    if len(exs) < 4:
        raise ValueError("too few exchanges for an evaluation")
    cut = max(1, int(len(exs) * (1 - holdout)))
    test = exs[cut:][-k:]
    real_old = corpus.real_features(ctx, exs[cut].n)
    if card_fn is not None and not card and voice is None and not thin:
        card = card_fn(exs[cut].n)                       # built only from messages before the first held-out exchange
    clone_txt, clone_b, real_txt, real_b, sims, fooled, pending = [], [], [], [], [], [], []
    for i, e in enumerate(test):
        hist = [("me" if m.from_me else "them", m.text) for m in ctx.msgs if m.is_text and m.n < e.n][-12:]
        hist = hist[:len(hist) - len(e.stimulus)]
        view = ctx
        if thin:
            theirs = [m.n for m in ctx.msgs if m.is_text and not m.from_me and m.n < e.n]
            lo = theirs[-thin] if len(theirs) >= thin else 0
            view = type(ctx)(ctx.chat_jid, [m for m in ctx.msgs if m.n >= lo], other=ctx.other, me=ctx.me)
            hist = [h for h, m in zip(hist, [m for m in ctx.msgs if m.is_text and m.n < e.n][-12:]) if m.n >= lo]
        if voice is not None:
            out = reply_tuned(view, " / ".join(e.stimulus), voice, history=hist, n=max(n, 3), before_n=e.n, extra=extra)
        else:
            out = reply(view, " / ".join(e.stimulus), llm, history=hist, n=n, embed=embed, card=card, before_n=e.n, vecs=vecs,
                        extra=extra, boost=boost)
        real_txt += list(e.reply)
        real_b.append(len(e.reply))
        if not out.messages:
            continue
        clone_txt += out.messages
        clone_b.append(len(out.messages))
        if embed is not None:
            va, vb = embed([" ".join(e.reply), " ".join(out.messages)])
            sims.append(cos(va, vb))
        if blind:
            pending.append((_turns(ctx.other, (hist + [("me", t) for t in e.stimulus])[-6:]), list(e.reply), out.messages, bool(i % 2)))
    if voice is not None and pending and hasattr(voice, "unload"):
        voice.unload()
    for convo, real_r, clone_r, flip in pending:                 # phase 2: the judge model only
        f = _guess_real(llm, ctx.other, convo, real_r, clone_r, flip=flip)
        if f is not None:
            fooled.append(f)
    real_new = style.features(real_txt, real_b)
    clone = style.features(clone_txt, clone_b)
    d_clone, parts = style.distance(real_new, clone)
    d_base, _ = style.distance(real_new, real_old)
    return {"label": LABEL, "tested": len(test), "answered": len(clone_b), "thin": thin, "boost": boost and extra is not None, "voice_model": getattr(voice, "model", None), "card": bool(card), "clone_vs_real": round(d_clone, 3), "parts": {a: round(b, 3) for a, b in parts.items()},
            "real_old_vs_real_new": round(d_base, 3), "fidelity": round(1 - d_clone, 3),
            "content_similarity": round(sum(sims) / len(sims), 3) if sims else None,
            "blind_test": {"judged": len(fooled), "fooled_rate": round(sum(fooled) / len(fooled), 3) if fooled else None},
            "chars_per_message": {w: {"mean": round(f["len_mean"]), "median": round(f["len_p50"])} for w, f in (("real", real_new), ("clone", clone))},
            "messages_per_reply": {"real": round(sum(real_b) / max(len(real_b), 1), 2), "clone": round(sum(clone_b) / max(len(clone_b), 1), 2)},
            "note": "style numbers only (length, emoji, laughter, punctuation, case, vocabulary, burst structure); lower distance is better; "
                    "real_old_vs_real_new is how far the real person drifts from their own earlier style; fooled_rate near 0.5 means the "
                    "judge cannot tell the clone from the real reply, near 0 means it spots the clone every time"}
