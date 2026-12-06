"""`nightage wa <cmd>` definitions of the deep engine. Each command is a thin wrapper over a tested feature module."""
from __future__ import annotations

import json
import sys

import typer
from rich.console import Console

from agent.wa_deep import llm_gate, runtime


def _gpu_call(cfg, console, think: str | None):
    from agent.wa_shared import open_llm

    return llm_gate.OllamaCall(open_llm(), cfg["model"], think=think or cfg["think"], num_ctx=cfg["num_ctx"], temperature=cfg["temperature"],
                               on_progress=(lambda s, p: console.print(f"[dim]{s}[/dim]", end="\r")) if sys.stderr.isatty() else None)


def register(wa_app: typer.Typer) -> None:
    @wa_app.command("ask")
    def wa_ask(
        contact: str = typer.Argument(..., help="Contact name or jid."),
        question: str = typer.Argument(..., help="What do you want to know about this chat?"),
        since: str | None = typer.Option(None, "--since", help="YYYY-MM-DD"),
        until: str | None = typer.Option(None, "--until", help="YYYY-MM-DD"),
        think: str | None = typer.Option(None, "--think", help="low|medium|high"),
        yes: bool = typer.Option(False, "--yes", help="Do not ask before the big-model run."),
        fast: bool = typer.Option(False, "--fast", help="Skip the counter-check pass (labelled in the output)."),
        dry_run: bool = typer.Option(False, "--dry-run", help="Only print the estimate; no model call."),
        as_json: bool = typer.Option(False, "--json", help="Print the verified structure as JSON."),
        no_cache: bool = typer.Option(False, "--no-cache"),
        explorer: bool = typer.Option(False, "--explorer", help="Also write the interactive explorer and print its path."),
    ) -> None:
        """Grounded answer from the WHOLE chat: dated, verified quotes with the messages around them."""
        from agent.wa_deep.features import ask as ask_mod

        console = Console()
        config, cfg, store = runtime.open_all(console)
        with store:
            jid = runtime.resolve(store, contact, console)
            if jid is None:
                raise typer.Exit(code=1)
            ctx = runtime.load_ctx(store, jid, cfg, since, until)
            plan = ask_mod.plan(ctx, cfg)
            console.print(f"{plan['messages']} messages, about {plan['tokens']:,} tokens, ~{plan['minutes']} min; whole chat fits: {plan['fits_whole']}")
            if dry_run:
                return
            if not plan["fits_whole"]:
                console.print("[yellow]This chat does not fit the model window in one pass. Narrow it with --since/--until.[/yellow]")
                raise typer.Exit(code=1)
            sig = runtime.signals_for(store.conn, ctx, cfg)
            if sig["note"]:
                console.print(f"[dim]{sig['note']}[/dim]")
            try:
                with llm_gate.gpu_job("wa ask", est=llm_gate.estimate(plan["tokens"]), config=config, interactive=sys.stdin.isatty(), yes=yes,
                                      lock_path=runtime.lock_path(), confirm_each_run=cfg["confirm_each_run"]):
                    from agent.wa_deep import counter

                    llm = _gpu_call(cfg, console, think)
                    res = ask_mod.run(store.conn, ctx, question, llm, cfg, sheet=sig["sheet"], fast=fast, use_cache=not no_cache,
                                      counter_fn=None if fast else counter.make_counter_fn(llm, cfg, conn=store.conn))
            except llm_gate.GateRefused as e:
                console.print(f"[yellow]{e}[/yellow]")
                raise typer.Exit(code=1)
            if as_json:
                print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
            else:
                console.print(ask_mod.render_text(res), markup=False, highlight=False)
            if explorer and not res.get("error"):
                _explorer(console, cfg, store, ctx, sig, "ask", findings=res.get("findings", []), stats=res.get("stats", {}))


    # ------------------------------------------------------------------ everything below: no big model unless stated
    def _ctx(console, contact, since=None, until=None):
        config, cfg, store = runtime.open_all(console)
        jid = runtime.resolve(store, contact, console)
        if jid is None:
            store.close()
            raise typer.Exit(code=1)
        return config, cfg, store, jid, runtime.load_ctx(store, jid, cfg, since, until)

    def _explorer(console, cfg, store, ctx, sig, kind, **kw):
        from agent.wa_deep import connections, embed
        from agent.wa_deep.report import render
        from agent.wa_deep.signals import topics as T

        topics = T.cluster(ctx)
        edges = runtime.edges_for(store.conn, ctx, cfg, console)
        from agent.wa_deep.context import seen_images

        data = render.build_data(ctx, scores=sig["scores"], topics=topics, edges=edges, series=sig["series"], epochs=sig["epochs"],
                                 notes=[sig["note"]] if sig["note"] else [], images=seen_images(store.conn, ctx.chat_jid), **kw)
        path = render.write_report(runtime.report_dir(cfg), ctx.other, kind, render.render_html(data))
        console.print(f"Explorer written: {path}")
        return path

    @wa_app.command("analyze")
    def wa_analyze(contact: str = typer.Argument(...), since: str | None = typer.Option(None, "--since"), until: str | None = typer.Option(None, "--until"),
                   think: str | None = typer.Option(None, "--think"), yes: bool = typer.Option(False, "--yes"),
                   no_cache: bool = typer.Option(False, "--no-cache")) -> None:
        """Full grounded understanding (themes, expression, arcs, open threads) and the interactive explorer."""
        from agent.wa_deep import counter, pronouns
        from agent.wa_deep.features import analyze as an

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact, since, until)
        with store:
            sig = runtime.signals_for(store.conn, ctx, cfg)
            try:
                with llm_gate.gpu_job("wa analyze", est=llm_gate.estimate(ctx.tokens(), 16000), config=config, interactive=sys.stdin.isatty(), yes=yes,
                                      lock_path=runtime.lock_path(), confirm_each_run=cfg["confirm_each_run"]):
                    llm = _gpu_call(cfg, console, think)
                    res = an.run(store.conn, ctx, llm, cfg, sig=sig, use_cache=not no_cache, counter_fn=counter.make_counter_fn(llm, cfg, conn=store.conn),
                                 lint_fn=lambda t: pronouns.clean(t, ctx.other)[0], progress=lambda s, p: console.print(f"[dim]{s}[/dim]"))
            except llm_gate.GateRefused as e:
                console.print(f"[yellow]{e}[/yellow]")
                raise typer.Exit(code=1)
            findings = [dict(f, section=sec) for sec, fs in res["sections"].items() for f in fs]
            _explorer(console, cfg, store, ctx, sig, "analyze", findings=findings, stats=res["stats"])
            console.print(res["stats"]["line"], markup=False)

    @wa_app.command("report")
    def wa_report(contact: str = typer.Argument(...), kind: str = typer.Option("analyze", "--kind")) -> None:
        """Re-render the explorer from the cached analysis. No model, no GPU."""
        from agent.wa_deep import cache

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            state, res = cache.get(store.conn, ctx, kind, model=cfg["model"])
            if res is None:
                console.print(f"No cached {kind} for this chat. Run `nightage wa {kind}` first.")
                raise typer.Exit(code=1)
            sig = runtime.signals_for(store.conn, ctx, cfg)
            findings = [dict(f, section=sec) for sec, fs in res.get("sections", {}).items() for f in fs] if "sections" in res else res.get("findings", [])
            console.print(f"cache is {state}")
            _explorer(console, cfg, store, ctx, sig, kind, findings=findings, stats=res.get("stats", {}))

    @wa_app.command("explore")
    def wa_explore(contact: str = typer.Argument(...), since: str | None = typer.Option(None, "--since"), until: str | None = typer.Option(None, "--until")) -> None:
        """Interactive explorer of the whole chat from measured signals only (no model, no GPU)."""
        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact, since, until)
        with store:
            _explorer(console, cfg, store, ctx, runtime.signals_for(store.conn, ctx, cfg), "explore")

    @wa_app.command("find")
    def wa_find(query: str = typer.Argument(...), contact: str | None = typer.Option(None, "--contact"), since: str | None = typer.Option(None, "--since"),
                until: str | None = typer.Option(None, "--until"), limit: int = typer.Option(15, "--limit")) -> None:
        """What did we say about X: dated hits with the messages around them and the state then. No model."""
        from agent.wa_deep.features import explore as X

        console = Console()
        config, cfg, store = runtime.open_all(console)
        with store:
            if contact:
                jid = runtime.resolve(store, contact, console)
                if jid is None:
                    raise typer.Exit(code=1)
                jids = [jid]
            else:
                jids = [r["jid"] for r in store.conn.execute("SELECT jid FROM wa_chats WHERE is_group = 0")]
            for h in X.find(store.conn, jids, query, since=runtime.parse_day(since), until=runtime.parse_day(until, True), limit=limit):
                for b in h["before"][-2:]:
                    console.print(f"    {b['date']} {b['who']}: {b['text']}", markup=False, style="dim")
                console.print(f"> {h['other']} {h['date']} {h['weekday']} {h['time']} {h['who']}: {h['quote']}", markup=False)
                for a in h["after"][:2]:
                    console.print(f"    {a['date']} {a['who']}: {a['text']}", markup=False, style="dim")

    @wa_app.command("open")
    def wa_open(contact: str = typer.Argument(...)) -> None:
        """Unanswered questions and unfollowed promises, both directions. No model."""
        from agent.wa_deep.features import explore as X

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            r = X.open_loops(ctx)
            for kind in ("questions", "promises"):
                for it in r[kind]:
                    console.print(f"[{kind[:-1]}/{it['side']}] {it['date']} {it['days_open']} days open: {it['quote']}", markup=False)
            console.print(r["note"], markup=False)

    @wa_app.command("topics")
    def wa_topics(contact: str = typer.Argument(...)) -> None:
        """Topic timelines: start, peak, returns after silence, who raised them. No model."""
        from agent.wa_deep.features import explore as X
        from agent.wa_deep.signals import topics as T

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            for t in X.topic_timeline(ctx, T.cluster(ctx)):
                console.print(f"{t['label']}: {t['size']} msgs, {t['first']}..{t['last']}, peak {t['peak_month']}, started by {t['started_by']}, "
                              f"{t['n_returns']} return(s) " + ", ".join(f"after {r['after_days']}d ({r['raised_by']})" for r in t["returns"][:4]), markup=False)

    @wa_app.command("callbacks")
    def wa_callbacks(contact: str = typer.Argument(...), min_gap: float = typer.Option(3, "--min-gap")) -> None:
        """Callbacks and inside jokes: typed links between messages (embedding/lexical; no model)."""
        from agent.wa_deep import connections, embed

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            for e in runtime.edges_for(store.conn, ctx, cfg, console, min_gap)[:60]:
                a, b = ctx.get(e["from_n"]), ctx.get(e["to_n"])
                console.print(f"{a.mid} -> {b.mid} | {e['type']} | {e['gap_days']} d | {e['confidence']} | {a.text[:50]} => {b.text[:50]}", markup=False)

    @wa_app.command("voice")
    def wa_voice(contact: str = typer.Argument(...)) -> None:
        """How each side writes, per epoch, and register shifts. No model."""
        from agent.wa_deep.features import explore as X

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            v = X.voice(ctx, runtime.signals_for(store.conn, ctx, cfg)["epochs"])
            for r in v["epochs"]:
                console.print(f"{r['epoch']} {r['from']}..{r['to']} me {r['me']} | other {r['other']}", markup=False)
            for s in v["register_shifts"]:
                console.print(f"shift {s}", markup=False)

    @wa_app.command("memories")
    def wa_memories(window: int = typer.Option(1, "--window", help="+/- days around today."), per_chat: int = typer.Option(3, "--per-chat"),
                    links: bool = typer.Option(False, "--links", help="Also show callback links (embeds every chat that has a hit).")) -> None:
        """On this day in earlier years, with the messages around them, the state back then and linked messages. No model."""
        from agent.wa_deep.context import ChatContext
        from agent.wa_deep.features import daily

        console = Console()
        config, cfg, store = runtime.open_all(console)
        with store:
            ctxs = [ChatContext.load(store.conn, r["jid"], persist=False) for r in store.conn.execute("SELECT jid FROM wa_chats WHERE is_group = 0")]
            edges = {c.chat_jid: runtime.edges_for(store.conn, c, cfg, console) for c in ctxs if links and len(c)} if links else None
            for m in daily.memories([c for c in ctxs if len(c)], window_days=window, per_chat=per_chat, edges=edges):
                console.print(f"{m['years_ago']}y ago | {m['chat']} | {m['date']} {m['time']} {m['who']}: {m['quote']}", markup=False)
                for b in m["before"][-2:]:
                    console.print(f"      {b['who']}: {b['text']}", markup=False, style="dim")
                for a in m["after"][:2]:
                    console.print(f"      {a['who']}: {a['text']}", markup=False, style="dim")
                for l in m["links"]:
                    console.print(f"      link: {l['type']} {l['gap_days']} d -> {l['other']}", markup=False)

    @wa_app.command("forget")
    def wa_forget(contact: str = typer.Argument(...)) -> None:
        """Delete every cached deep analysis of this chat (the chat itself stays)."""
        from agent.wa_deep import cache

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            console.print(f"removed {cache.forget(store.conn, jid)} cached entr(ies)")

    @wa_app.command("deep-chats")
    def wa_deep_chats(limit: int = typer.Option(30, "--limit")) -> None:
        """Chats with size, token estimate and whether `wa ask` can read them whole."""
        from agent.wa_deep import cache
        from agent.wa_deep.context import ChatContext, day_of

        console = Console()
        config, cfg, store = runtime.open_all(console)
        with store:
            rows = store.conn.execute("SELECT jid, name FROM wa_chats ORDER BY last_message_at DESC LIMIT ?", (limit,)).fetchall()
            for r in rows:
                c = ChatContext.load(store.conn, r["jid"], persist=False)
                if not len(c):
                    continue
                fresh = cache.get(store.conn, c, "analyze", model=cfg["model"])[0]
                console.print(f"{(r['name'] or r['jid'])[:28]:28} {len(c):6} msgs {day_of(c.msgs[0].ts)}..{day_of(c.msgs[-1].ts)} ~{c.tokens():>7,} tok "
                              f"whole:{'yes' if c.fits_whole() else 'no'} analysis:{fresh}", markup=False)

    def _llm_feature(console, contact, kind, fn, since=None, until=None, think=None, yes=False, tokens_out=9000, render=None):
        from agent.wa_deep import cache, counter  # noqa: F401

        config, cfg, store, jid, ctx = _ctx(console, contact, since, until)
        with store:
            sig = runtime.signals_for(store.conn, ctx, cfg)
            state, cached = cache.get(store.conn, ctx, kind, model=cfg["model"])
            if state == "fresh":
                res = cached
            else:
                try:
                    with llm_gate.gpu_job(f"wa {kind}", est=llm_gate.estimate(ctx.tokens(), tokens_out), config=config, interactive=sys.stdin.isatty(), yes=yes,
                                          lock_path=runtime.lock_path(), confirm_each_run=cfg["confirm_each_run"]):
                        res = fn(store.conn, ctx, _gpu_call(cfg, console, think), cfg, sig)
                except llm_gate.GateRefused as e:
                    console.print(f"[yellow]{e}[/yellow]")
                    raise typer.Exit(code=1)
                cache.put(store.conn, ctx, kind, res, model=cfg["model"], think=cfg["think"])
            console.print(json.dumps(res, ensure_ascii=False, indent=1, default=str), markup=False)

    @wa_app.command("episodes")
    def wa_episodes(contact: str = typer.Argument(...), since: str | None = typer.Option(None, "--since"), until: str | None = typer.Option(None, "--until"),
                    think: str | None = typer.Option(None, "--think"), yes: bool = typer.Option(False, "--yes")) -> None:
        """Friction and repair episodes of this chat (descriptive; about exchanges, not people)."""
        from agent.wa_deep.features import episodes
        _llm_feature(Console(), contact, "episodes", lambda c, x, llm, cfg, sig: episodes.run(x, llm, cfg, sig), since, until, think, yes)

    @wa_app.command("taste")
    def wa_taste(contact: str = typer.Argument(...), research: bool = typer.Option(False, "--research", help="Look up public facts about the songs/artists (title strings only leave the machine)."),
                 think: str | None = typer.Option(None, "--think"), yes: bool = typer.Option(False, "--yes")) -> None:
        """Music and interest map; with --research each song/artist gets a sourced note."""
        from agent.wa_deep.features import taste
        _llm_feature(Console(), contact, "taste" + ("+r" if research else ""), lambda c, x, llm, cfg, sig: taste.run(c, x, llm, cfg, research=research), None, None, think, yes)

    @wa_app.command("jobs")
    def wa_jobs(cancel: str | None = typer.Option(None, "--cancel", help="Job id to cancel.")) -> None:
        """Deep jobs (queued, running, done)."""
        from agent.wa_deep import jobs

        console = Console()
        config, cfg, store = runtime.open_all(console)
        with store:
            if cancel:
                console.print("cancelled" if jobs.cancel(store.conn, cancel) else "no such queued/running job")
                return
            for j in jobs.list_jobs(store.conn):
                console.print(f"{j['id']} {j['kind']:9} {j['status']:9} {j['started_at']} {j['error'] or ''}", markup=False)

    @wa_app.command("unload")
    def wa_unload() -> None:
        """Free the big model from VRAM after a deep job."""
        from agent.wa_shared import open_llm

        console = Console()
        try:
            open_llm().unload_all()
            console.print("unloaded")
        except Exception as e:  # noqa: BLE001
            console.print(f"could not unload: {type(e).__name__}")

    @wa_app.command("deep-queue")
    def wa_deep_queue(action: str = typer.Argument(..., help="add | list | drain"), kind: str | None = typer.Argument(None), contact: str | None = typer.Argument(None)) -> None:
        """Overnight queue for deep jobs. `add <kind> <contact>`, `list`, `drain` (stops at a game or busy GPU, never overrides)."""
        from agent.wa_deep import cache, jobs

        console = Console()
        config, cfg, store = runtime.open_all(console)
        with store:
            if action == "add" and kind and contact:
                jid = runtime.resolve(store, contact, console)
                if jid is None:
                    raise typer.Exit(code=1)
                console.print(f"queued {jobs.enqueue(store.conn, kind, jid)}")
            elif action == "list":
                for j in jobs.list_jobs(store.conn):
                    console.print(f"{j['id']} {j['kind']:9} {j['status']}", markup=False)
            elif action == "drain":
                from agent.wa_deep.features import analyze as an, episodes, taste

                def runner(job):
                    ctx = runtime.load_ctx(store, job["chat_jid"], cfg)
                    sig = runtime.signals_for(store.conn, ctx, cfg)
                    with llm_gate.gpu_job("deep-queue", est=llm_gate.estimate(ctx.tokens()), config=config, interactive=False, yes=True, lock_path=runtime.lock_path()):
                        llm = _gpu_call(cfg, console, None)
                        res = {"analyze": lambda: an.run(store.conn, ctx, llm, cfg, sig=sig), "episodes": lambda: episodes.run(ctx, llm, cfg, sig),
                               "taste": lambda: taste.run(store.conn, ctx, llm, cfg)}[job["kind"]]()
                    cache.put(store.conn, ctx, job["kind"], res, model=cfg["model"], think=cfg["think"])
                console.print(jobs.drain(store.conn, runner, config=config), markup=False)
            else:
                console.print("usage: wa deep-queue add <kind> <contact> | list | drain")
                raise typer.Exit(code=1)

    # optional hooks (the profile/persona code may live in other modules; absent = silently skipped)
    _persona_commands(wa_app, _ctx, lambda *a: _gpu_call(*a))


def _persona_commands(wa_app, _ctx, _gpu_call) -> None:
    """`wa persona reply <contact> "<text>"` and `wa persona sim-eval <contact>`: few-shot/RAG simulation from the contact's real messages
    (agent.wa_deep.persona). Added to the existing `persona` group when it exists (the old `persona eval/chat` keep working). Output is
    always labelled a simulation; nothing here can send."""
    def _vecs(store, ctx, emb):
        """Cached per-message vectors for the clone's own-words recall (embed.ensure only embeds what is missing)."""
        from agent.wa_deep import embed

        return embed.ensure(store.conn, ctx, emb)

    def _voice(model):
        """The fine-tuned WhatsApp-voice model: no reasoning, short context, livelier sampling than the analysis model."""
        if not model:
            return None
        from agent.wa_shared import open_llm

        call = llm_gate.OllamaCall(open_llm(), model, think="off", num_ctx=4096, temperature=0.8)

        def unload() -> None:
            """Free the voice model's VRAM before the big judge model loads (keep_alive 0 on the local Ollama)."""
            import json as _j
            import os
            import urllib.request

            host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
            host = host if host.startswith("http") else f"http://{host}"
            try:
                urllib.request.urlopen(urllib.request.Request(f"{host}/api/generate", data=_j.dumps({"model": model, "keep_alive": 0}).encode(),
                                                              headers={"Content-Type": "application/json"}), timeout=30).read()
            except OSError:
                pass

        call.unload = unload
        return call

    def _card(store, ctx, cfg, llm, before_n=None):
        """Persona card from the cache (also a stale one: only newer messages exist), else built once with the big model."""
        from agent.wa_deep import cache
        from agent.wa_deep.persona import clone

        params = {"before_n": before_n}
        state, res = cache.get(store.conn, ctx, "persona_card", params=params, model=cfg["model"])
        if state in ("fresh", "stale") and res:
            return res
        card = clone.build_card(ctx, llm, before_n=before_n)
        if card:
            cache.put(store.conn, ctx, "persona_card", card, params=params, model=cfg["model"], think=cfg["think"])
        return card

    def _extra(store, jid):
        """Small-chat boosters: the contact's group messages, spelling reference, closest-writing contacts."""
        from agent.wa_deep.persona import extra

        return extra.load(store.conn, jid)

    group = next((g.typer_instance for g in wa_app.registered_groups if g.name == "persona"), None)
    if group is None:
        group = typer.Typer(help="Persona simulation (short chats, few-shot/RAG).")
        wa_app.add_typer(group, name="persona")

    @group.command("reply")
    def persona_reply(contact: str = typer.Argument(...), text: str = typer.Argument(..., help="What you write to them."),
                      think: str | None = typer.Option(None, "--think"), yes: bool = typer.Option(False, "--yes"), n: int = typer.Option(3, "--candidates"),
                      voice: str | None = typer.Option(None, "--voice", help="Fine-tuned voice model (Ollama name) instead of the big model.")) -> None:
        """SIMULATION of how this contact would reply to TEXT, in their own style. Never sent."""
        from agent.wa_deep.persona import clone

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            try:
                with llm_gate.gpu_job("wa persona reply", est=llm_gate.estimate(2500, 400), config=config, interactive=sys.stdin.isatty(), yes=yes,
                                      lock_path=runtime.lock_path(), confirm_each_run=cfg["confirm_each_run"]):
                    emb = runtime.get_embedder(cfg, console)
                    if voice:
                        out = clone.reply_tuned(ctx, text, _voice(voice), n=n, extra=_extra(store, jid))
                    else:
                        big = _gpu_call(cfg, console, think)
                        out = clone.reply(ctx, text, big, n=n, embed=emb, vecs=_vecs(store, ctx, emb), extra=_extra(store, jid),
                                          card=_card(store, ctx, cfg, big))
            except llm_gate.GateRefused as e:
                console.print(f"[yellow]{e}[/yellow]")
                raise typer.Exit(code=1)
            console.print(out.render() if out.messages else f"[{clone.LABEL}] no usable reply", markup=False)
            console.print(f"{out.strategy}; examples used: {out.examples_used}; own earlier words used: {out.own_words}; judged: {out.judged}; "
                          f"thin data: {out.thin_data}; group messages: {out.group_msgs}; spelling habits: {out.habits}; "
                          f"style references borrowed: {out.borrowed}; style distance: {out.style_distance}", markup=False)

    @group.command("rehearse")
    def persona_rehearse(contact: str = typer.Argument(...), think: str | None = typer.Option(None, "--think"), yes: bool = typer.Option(False, "--yes"),
                         n: int = typer.Option(2, "--candidates")) -> None:
        """Multi-turn SIMULATION chat with this contact's style, to rehearse a conversation. Starts after the real chat's last message.
        Nothing is sent or stored. Empty line or Ctrl-D ends it."""
        from agent.wa_deep.persona import clone

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            try:
                with llm_gate.gpu_job("wa persona rehearse", est=llm_gate.estimate(4000 * 10, 400 * 10), config=config, interactive=sys.stdin.isatty(),
                                      yes=yes, lock_path=runtime.lock_path(), confirm_each_run=cfg["confirm_each_run"]):
                    llm, emb = _gpu_call(cfg, console, think), runtime.get_embedder(cfg, console)
                    vecs, ex, card = _vecs(store, ctx, emb), _extra(store, jid), _card(store, ctx, cfg, llm)
                    history = [("me" if m.from_me else "them", m.text) for m in ctx.msgs if m.is_text][-12:]
                    console.print(f"[{clone.LABEL}] rehearsal with {ctx.other}; empty line ends", markup=False)
                    while True:
                        try:
                            text = input("Ich: ").strip()
                        except EOFError:
                            break
                        if not text:
                            break
                        out = clone.reply(ctx, text, llm, history=history, n=n, embed=emb, vecs=vecs, extra=ex, card=card)
                        for t in out.messages or ["…"]:
                            console.print(f"{ctx.other} (sim): {t}", markup=False)
                        history = (history + [("me", text)] + [("them", t) for t in out.messages])[-16:]
            except llm_gate.GateRefused as e:
                console.print(f"[yellow]{e}[/yellow]")
                raise typer.Exit(code=1)

    @group.command("sim-eval")
    def persona_eval(contact: str = typer.Argument(...), k: int = typer.Option(20, "--cases"), think: str | None = typer.Option(None, "--think"),
                     yes: bool = typer.Option(False, "--yes"),
                     thin: int | None = typer.Option(None, "--thin", help="Simulate a small chat: each case sees only the contact's last N messages here."),
                     no_boost: bool = typer.Option(False, "--no-boost", help="Without group voice, spelling habits, style references and enforcer."),
                     voice: str | None = typer.Option(None, "--voice", help="Fine-tuned voice model (Ollama name) writes the replies; the big model judges.")) -> None:
        """Replay the newest real exchanges against the simulation and compare style numbers (length, emoji, laughter, punctuation...)."""
        from agent.wa_deep.persona import clone

        console = Console()
        config, cfg, store, jid, ctx = _ctx(console, contact)
        with store:
            try:
                with llm_gate.gpu_job("wa persona sim-eval", est=llm_gate.estimate(4000 * 4 * k, 400 * 4 * k), config=config, interactive=sys.stdin.isatty(), yes=yes,
                                      lock_path=runtime.lock_path(), confirm_each_run=cfg["confirm_each_run"]):
                    emb = runtime.get_embedder(cfg, console)
                    big = _gpu_call(cfg, console, think)
                    res = clone.evaluate(ctx, big, k=k, embed=emb,
                                         card_fn=lambda n_: _card(store, ctx, cfg, big, before_n=n_),
                                         vecs=_vecs(store, ctx, emb), extra=None if no_boost else _extra(store, jid), boost=not no_boost, thin=thin,
                                         voice=_voice(voice))
            except ValueError as e:
                console.print(str(e))
                raise typer.Exit(code=1)
            except llm_gate.GateRefused as e:
                console.print(f"[yellow]{e}[/yellow]")
                raise typer.Exit(code=1)
            console.print(f"[{res['label']}]\n" + json.dumps(res, ensure_ascii=False, indent=1), markup=False)
