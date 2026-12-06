"""PRIVATE WhatsApp surface: profiles, deep/unrestricted analysis, digests,
persona clone/training/chat — anything that analyses the *content*
of someone's chats beyond what the public auto-reply drafting feature needs.

This module is NEVER part of the public export (see docs/WHATSAPP_SPLIT.md) — it is
expected to be simply absent from an open-source checkout. Everything that wants these
commands must import this module lazily and tolerate ImportError, which is exactly what
`agent/wa.py` does via `register_private(wa_app)` below, and what `agent/ui/launcher.py` does
before showing the menu entries that call them.

It depends on `agent/wa_public.py` (for shared plumbing + a couple of commands it calls
directly, e.g. `wa_clone` re-syncing first) — never the other way around, so the public
surface in wa_public.py keeps working whether or not this file exists.
"""

from __future__ import annotations

from agent import brand

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from agent.wa_shared import (
    agent_db_path,
    load_config,
    open_llm,
    open_store,
    resolve_or_exit,
)


def register_private(wa_app: typer.Typer) -> None:
    """Attach every private command onto the already-built public `wa_app`.

    Decorating onto the passed-in Typer instance (rather than merging a second Typer
    app into it) keeps this a plain function call with an obvious success/failure
    boundary: `agent/wa.py` wraps the *call* to this function in try/except, so a bug
    here can't half-register commands onto the public app."""

    # ---------------------------------------------------------------------------- summaries / digests

    @wa_app.command("summarize")
    def wa_summarize(
        contact: str | None = typer.Argument(None, help="Contact/chat name to summarize."),
        all_chats: bool = typer.Option(False, "--all", help="Summarize every eligible chat."),
        depth: int | None = typer.Option(
            None, "--depth", help="Deep-dive the latest N messages (max 1000; structured at 300+)."
        ),
    ) -> None:
        """Build rolling summaries — one chat, or --all of them."""
        from whatsapp.summarize import summarize_all, summarize_chat
        from whatsapp.tools import resolve_contact

        console = Console()
        config = load_config()
        llm = open_llm()

        with open_store(config) as store:
            if all_chats:
                console.print("Summarizing all chats (background model)…")
                result = summarize_all(store, llm, config)
                console.print(
                    f"Summarized [bold]{result['summarized']}[/bold] chat(s), "
                    f"{result['skipped']} skipped."
                )
                return
            if not contact:
                console.print("Pass a contact name or [bold]--all[/bold].")
                raise typer.Exit(code=1)
            res = resolve_contact(store, contact)
            if res.ambiguous:
                names = ", ".join(name or jid for jid, name in res.matches)
                console.print(f"[yellow]Several chats match '{contact}': {names}.[/yellow]")
                return
            if res.jid is None:
                console.print(f"No chat or contact matching '{contact}'.")
                return
            summary = summarize_chat(store, llm, config, res.jid, depth=depth)
            if not summary:
                console.print(f"Not enough messages with {res.name or res.jid} to summarize yet.")
                return
            console.print(f"[bold]Summary of {res.name or res.jid}:[/bold]\n{summary}")

    @wa_app.command("day-summary")
    def wa_day_summary(
        force: bool = typer.Option(False, "--force", help="Regenerate even if today's exists."),
        if_pc_down: bool = typer.Option(
            False, "--if-pc-down",
            help="Only run if the PC's Ollama (offload tunnel) is unreachable. For the "
                 "laptop's fallback timer, so it covers the day when the PC was off.",
        ),
    ) -> None:
        """Write an end-of-day recap of the day's chats to data/day-summaries/<date>.md."""
        import httpx

        from whatsapp.day_summary import day_summary

        console = Console()
        config = load_config()

        if if_pc_down:
            try:
                httpx.get("http://localhost:11500/api/version", timeout=3)
                console.print("[dim]PC is up — it will make the day summary; skipping.[/dim]")
                return
            except httpx.HTTPError:
                console.print("[yellow]PC unreachable — making the day summary locally.[/yellow]")

        with open_store(config) as store:
            out = day_summary(
                store, open_llm(), config, force=force,
                log=lambda m: console.print(f"[dim]{m}[/dim]"),
            )
        if out:
            console.print(f"[green]Day summary:[/green] {out}")
        else:
            console.print("[dim]Nothing to summarize today.[/dim]")

    @wa_app.command("weekly-summary")
    def wa_weekly_summary(
        force: bool = typer.Option(False, "--force", help="Regenerate even if this week's exists."),
    ) -> None:
        """Roll up the last 7 daily summaries into a week-in-review."""
        from whatsapp.weekly_summary import weekly_summary

        console = Console()
        config = load_config()
        with open_store(config) as store:
            out = weekly_summary(
                store, open_llm(), config, force=force,
                log=lambda m: console.print(f"[dim]{m}[/dim]"),
            )
        console.print(f"[green]Weekly summary:[/green] {out}" if out
                      else "[dim]Not enough daily summaries yet.[/dim]")

    @wa_app.command("day-log")
    def wa_day_log() -> None:
        """Show today's running day-log (events appended as messages arrive)."""
        from datetime import date as _date

        from whatsapp.day_log import _dir

        console = Console()
        config = load_config()
        path = _dir(config) / f"{_date.today().isoformat()}.md"
        if not path.exists():
            console.print("[dim]No day-log yet today.[/dim]")
            return
        from rich.markdown import Markdown

        console.print(Markdown(path.read_text()))

    @wa_app.command("moments")
    def wa_moments() -> None:
        """On this day — messages with people from today's date in earlier years."""
        from rich.panel import Panel

        from whatsapp.moments import on_this_day

        console = Console()
        config = load_config()
        with open_store(config) as store:
            memories = on_this_day(store)
        if not memories:
            console.print("[dim]No messages from this date in earlier years.[/dim]")
            return
        for mem in memories:
            ago = "1 year ago" if mem["years_ago"] == 1 else f"{mem['years_ago']} years ago"
            body = "\n".join(mem["lines"])
            if mem["count"] > len(mem["lines"]):
                body += f"\n[dim]…and {mem['count'] - len(mem['lines'])} more[/dim]"
            console.print(Panel(body, title=f"{mem['label']} · {ago}", title_align="left"))

    @wa_app.command("digest")
    def wa_digest(
        preview: bool = typer.Option(
            False, "--preview", help="Show without advancing the 'since' watermark."
        ),
    ) -> None:
        """What's new across your chats since the last digest (fast model)."""
        from whatsapp.digest import daily_digest

        console = Console()
        config = load_config()
        with open_store(config) as store:
            text = daily_digest(store, open_llm(), config, mark=not preview)
        if text is None:
            console.print("[green]Nothing new since the last digest.[/green]")
        else:
            from rich.markdown import Markdown

            console.print(Markdown(text))

    # ---------------------------------------------------------------------------- deep / unrestricted analysis

    @wa_app.command("vibe")
    def wa_vibe(
        contact: str = typer.Argument(..., help="Chat/contact to read (e.g. mike)."),
        incoming: str = typer.Option(None, "--incoming", "--as-if", help="Read the vibe as if they had just sent THIS."),
    ) -> None:
        """Vibe-Check: what their last message REALLY means (irony, sarcasm), the tone, and how you usually answer."""
        from rich.panel import Panel
        from whatsapp import vibe as V

        console = Console()
        config = load_config()
        llm = open_llm()
        with open_store(config) as store:
            res = resolve_or_exit(store, contact, console)
            if not res:
                return
            console.print(f"[dim]Reading the chat with {res.name or res.jid} (the model thinks first, ~1 minute) …[/dim]")
            vibe = V.read_vibe(store, llm, config, res.jid, incoming)
        if not vibe:
            console.print("[yellow]No vibe read possible (too little history or the model did not answer).[/yellow]")
            return
        console.print(Panel(V.format_vibe(vibe), title=f"Vibe-Check · {res.name or res.jid}", border_style="magenta"))
        b = vibe.get("_baseline") or {}
        if b.get("n"):
            console.print(f"[dim]Basis: {b['n']} Nachrichten von {res.name or 'ihnen'} · Ironie-Hinweise in {int(b['irony_cue_share']*100)} % · "
                          f"Lachen {int(b['laugh_share']*100)} % · Emojis {int(b['emoji_share']*100)} % · "
                          f"{vibe.get('_similar', 0)} ähnliche frühere Nachrichten gefunden[/dim]")

    @wa_app.command("speech-profile")
    def wa_speech_profile(
        contact: str = typer.Argument(..., help="Contact to build a speech profile for."),
    ) -> None:
        """Build/refresh a speech profile (how they talk + how you reply) for a contact."""
        from whatsapp.speech import build_speech_profile

        console = Console()
        config = load_config()
        llm = open_llm()
        with open_store(config) as store:
            res = resolve_or_exit(store, contact, console)
            if not res:
                return
            console.print(f"[dim]Analysing how you and {res.name or res.jid} talk…[/dim]")
            out = build_speech_profile(store, llm, config, res.jid)
        console.print(f"\n{out}\n" if out else "[yellow]Too few messages for a speech profile.[/yellow]")

    # ---------------------------------------------------------------------------- overnight deep-analysis queue

    queue_app = typer.Typer(
        add_completion=False, help="Opt-in overnight deep-analysis queue (unrestricted)."
    )
    wa_app.add_typer(queue_app, name="queue")

    @queue_app.command("add")
    def wa_queue_add(
        contact: str = typer.Argument(..., help="Contact to queue for overnight deep analysis."),
    ) -> None:
        """Queue a contact for an unrestricted deep profile (runs when idle)."""
        from whatsapp.queue import add

        console = Console()
        config = load_config()
        with open_store(config) as store:
            res = resolve_or_exit(store, contact, console)
            if not res:
                return
            if res.jid.endswith("@g.us"):
                console.print(f"[yellow]{res.name or res.jid} is a group — not supported.[/yellow]")
                return
            if add(store, res.jid):
                console.print(f"[green]Queued {res.name or res.jid}.[/green] Drain with: wa queue drain")
            else:
                console.print(f"[dim]{res.name or res.jid} is already queued.[/dim]")

    @queue_app.command("list")
    def wa_queue_list() -> None:
        """Show who's queued for overnight deep analysis."""
        from whatsapp.queue import list_queue

        console = Console()
        config = load_config()
        with open_store(config) as store:
            rows = list_queue(store)
        if not rows:
            console.print("[dim]Queue is empty. Add with: wa queue add <name>[/dim]")
            return
        table = Table("#", "Contact")
        for i, r in enumerate(rows, 1):
            table.add_row(str(i), r["label"][:40])
        console.print(table)

    @queue_app.command("remove")
    def wa_queue_remove(
        contact: str = typer.Argument(..., help="Contact to remove from the queue."),
    ) -> None:
        """Remove a contact from the overnight queue."""
        from whatsapp.queue import remove

        console = Console()
        config = load_config()
        with open_store(config) as store:
            res = resolve_or_exit(store, contact, console)
            if not res:
                return
            msg = "Removed." if remove(store, res.jid) else "Wasn't queued."
            console.print(f"[dim]{msg}[/dim]")

    @queue_app.command("drain")
    def wa_queue_drain(
        effort: str = typer.Option("high", "--effort", help="low/medium/high/max."),
        force: bool = typer.Option(
            False, "--force", help="Run now, skipping the sustained-idle wait."
        ),
    ) -> None:
        """Run the queued deep profiles. Waits for the machine to be idle unless --force."""
        from whatsapp.queue import drain

        console = Console()
        config = load_config()
        llm = open_llm()
        if not force:
            console.print("[dim]Waiting for the machine to be idle (Ctrl-C to stop)…[/dim]")
        with open_store(config) as store:
            counts = drain(
                store, llm, config, effort=effort, force=force,
                log=lambda m: console.print(f"[dim]{m}[/dim]"),
            )
        console.print(
            f"[green]Done:[/green] {counts['done']} profiled, "
            f"{counts['skipped']} skipped, {counts['failed']} failed."
        )

    # ---------------------------------------------------------------------------- profiles

    @wa_app.command("profile")
    def wa_profile(
        contact: str = typer.Argument(..., help="Contact name to profile."),
        depth: int | None = typer.Option(
            None, "--depth", help="Analyse the latest N of the contact's messages (max 1000)."
        ),
        unrestricted: bool = typer.Option(
            False, "--unrestricted", help="⚠️ Deep candid analysis on the big model (slow)."
        ),
        effort: str = typer.Option(
            "medium", "--effort", help="Unrestricted only: low|medium|high|max (deeper multi-pass)."
        ),
    ) -> None:
        """Build and print a personality profile for a contact."""
        from whatsapp.profile import build_profile
        from whatsapp.tools import resolve_contact

        console = Console()
        config = load_config()
        llm = open_llm()

        with open_store(config) as store:
            res = resolve_contact(store, contact)
            if res.ambiguous:
                names = ", ".join(name or jid for jid, name in res.matches)
                console.print(f"[yellow]Several contacts match '{contact}': {names}.[/yellow]")
                return
            if res.jid is None:
                console.print(f"No contact matching '{contact}'.")
                return
            if res.jid.endswith("@g.us"):
                console.print(
                    f"'{res.name or res.jid}' is a group — groups are a collective, not a "
                    "person, so there's no personality profile. Try "
                    f"[bold]wa summarize \"{contact}\"[/bold] instead."
                )
                return
            if unrestricted:
                from whatsapp.unrestricted import (
                    IMPRESSIONS_HEADER,
                    build_unrestricted_profile,
                    recently_profiled,
                )

                if recently_profiled(store, res.jid):
                    console.print(
                        "[yellow]You analysed them very recently. Repeatedly deep-"
                        "profiling one person is rarely worth it — but continuing.[/yellow]"
                    )
                console.print(
                    f"[red]⚠️ Unrestricted deep analysis of {res.name or res.jid} "
                    f"(effort={effort}, big model — this is slow)…[/red]"
                )
                profile = build_unrestricted_profile(
                    store, llm, config, res.jid, depth=depth, effort=effort
                )
                if not profile:
                    console.print(f"Not enough messages with {res.name or res.jid} yet.")
                    return
                console.print(
                    f"[bold red]Unrestricted profile — {res.name or res.jid}:[/bold red]\n\n"
                    + IMPRESSIONS_HEADER + profile
                )
                return
            profile = build_profile(store, llm, config, res.jid, depth=depth)
            if not profile:
                console.print(f"Not enough messages with {res.name or res.jid} to build a profile yet.")
                return
            console.print(f"[bold]About {res.name or res.jid}:[/bold]\n{profile}")

    @wa_app.command("summaries")
    def wa_summaries() -> None:
        """List chats that have a stored summary."""
        console = Console()
        config = load_config()

        with open_store(config) as store:
            rows = store.conn.execute(
                """
                SELECT COALESCE(c.name, s.chat_jid) AS name, s.chat_jid AS jid,
                       s.covered_through AS covered, s.updated_at AS updated
                FROM wa_chat_summaries s
                LEFT JOIN wa_chats c ON c.jid = s.chat_jid
                ORDER BY s.updated_at DESC
                """
            ).fetchall()

        if not rows:
            console.print(f"No summaries yet. Run [bold]{brand.CMD} wa summarize --all[/bold].")
            return

        table = Table("Name", "JID", "Covered through", "Updated")
        for row in rows:
            table.add_row(
                row["name"] or "(unnamed)",
                row["jid"],
                str(row["covered"]) if row["covered"] is not None else "",
                row["updated"] or "",
            )
        console.print(table)

    @wa_app.command("profiles")
    def wa_profiles() -> None:
        """List contacts that have a stored personality profile."""
        console = Console()
        config = load_config()

        with open_store(config) as store:
            rows = store.conn.execute(
                """
                SELECT COALESCE(c.name, p.contact_jid) AS name, p.contact_jid AS jid,
                       p.based_on_count AS n, p.updated_at AS updated
                FROM wa_profiles p
                LEFT JOIN wa_contacts c ON c.jid = p.contact_jid
                ORDER BY p.updated_at DESC
                """
            ).fetchall()

        if not rows:
            console.print(f"No profiles yet. Run [bold]{brand.CMD} wa profile <name>[/bold].")
            return

        table = Table("Name", "JID", "Messages", "Updated")
        for row in rows:
            table.add_row(
                row["name"] or "(unnamed)",
                row["jid"],
                str(row["n"]) if row["n"] is not None else "",
                row["updated"] or "",
            )
        console.print(table)

    @wa_app.command("forget-summary")
    def wa_forget_summary(
        contact: str = typer.Argument(..., help="Contact whose stored summary to delete."),
    ) -> None:
        """Delete a chat's stored summary (it can be regenerated later)."""
        console = Console()
        config = load_config()
        with open_store(config) as store:
            res = resolve_or_exit(store, contact, console)
            if not res:
                return
            cur = store.conn.execute(
                "DELETE FROM wa_chat_summaries WHERE chat_jid = ?", (res.jid,)
            ).rowcount
            store.conn.execute(
                "DELETE FROM wa_sync_state WHERE k = ?", (f"summ_cursor:{res.jid}",)
            )
            store.conn.commit()
        console.print(
            f"[green]Deleted summary for {res.name or res.jid}.[/green]" if cur
            else f"[dim]{res.name or res.jid} had no stored summary.[/dim]"
        )

    @wa_app.command("forget-profile")
    def wa_forget_profile(
        contact: str = typer.Argument(..., help="Contact whose stored profile to delete."),
        unrestricted: bool = typer.Option(
            False, "--unrestricted", help="Also delete the deep (big-model) profile."
        ),
    ) -> None:
        """Delete a contact's stored personality profile (regenerable)."""
        console = Console()
        config = load_config()
        with open_store(config) as store:
            res = resolve_or_exit(store, contact, console)
            if not res:
                return
            n = store.conn.execute(
                "DELETE FROM wa_profiles WHERE contact_jid = ?", (res.jid,)
            ).rowcount
            if unrestricted:
                n += store.conn.execute(
                    "DELETE FROM wa_unrestricted_profiles WHERE contact_jid = ?", (res.jid,)
                ).rowcount
            store.conn.commit()
        console.print(
            f"[green]Deleted {n} stored profile(s) for {res.name or res.jid}.[/green]" if n
            else f"[dim]{res.name or res.jid} had no stored profile.[/dim]"
        )

    # ---------------------------------------------------------------------------- background watcher (keeps summaries fresh)

    @wa_app.command("refresh")
    def wa_refresh() -> None:
        """One background pass: sync new WhatsApp messages + refresh summaries."""
        from whatsapp.watch import refresh_once

        console = Console()
        refresh_once(load_config(), log=lambda m: console.print(f"[dim]{m}[/dim]"))

    @wa_app.command("watch")
    def wa_watch(
        interval: int = typer.Option(30, "--interval", help="Minutes between passes."),
    ) -> None:
        """Keep summaries fresh in the background (governor-paused while you game)."""
        from whatsapp.watch import watch as run_watch

        console = Console()
        run_watch(load_config(), interval * 60, log=lambda m: console.print(f"[dim]{m}[/dim]"))

    # ---------------------------------------------------------------------------- persona clone (prompted retrieval version)

    persona_app = typer.Typer(
        add_completion=False,
        help="Clone how a contact texts (local simulation: fingerprint, verified persona card, retrieval, N-best). Never sends.",
    )
    wa_app.add_typer(persona_app, name="persona")

    _SIM_BANNER = "[magenta]Simulation[/magenta] [dim]- lokal, nichts wird gesendet, die Person erfaehrt nichts davon.[/dim]"

    def _persona_ctx(contact: str):
        """(console, config, llm, store, res) for a persona command, or None if the contact can't be resolved."""
        console = Console()
        config = load_config()
        llm = open_llm()
        store = open_store(config).__enter__()
        res = resolve_or_exit(store, contact, console)
        return (console, config, llm, store, res) if res else None

    def _show_reply(console, name: str, r: dict, explain: bool = False) -> None:
        from rich.panel import Panel

        if not r["messages"]:
            console.print("[yellow]Kein brauchbarer Kandidat - nochmal versuchen.[/yellow]")
            return
        console.print(Panel("\n".join(r["messages"]), title=f"{name} (Simulation)", border_style="magenta"))
        if explain:
            for i, c in enumerate(r["candidates"]):
                mark = "[green]>[/green]" if i == r["chosen"] else " "
                console.print(f"{mark} [{'magenta' if c.get('src') == 'adapter' else 'cyan'}]{c.get('src', '27B'):<7}[/] Stil {c['style']:<5} sem {c.get('sem', 0):<5} {'Richter ' if c.get('judge') else ''}"
                              f"{'AI-ISMS: ' + ', '.join(c['ai']) if c.get('ai') else ''} [dim]{' | '.join(c['messages'])[:110]}[/dim]")

    @persona_app.command("build")
    def persona_build(contact: str = typer.Argument(..., help="Whose texting style to clone (name or number).")) -> None:
        """Measure the style, read the whole history, write a persona card whose every fact is backed by a verified quote."""
        from whatsapp import persona as PE

        ctx = _persona_ctx(contact)
        if not ctx:
            return
        console, config, llm, store, res = ctx
        name = res.name or contact
        PE.ensure_tables(store)
        console.print(f"[bold]Baue Klon von {name}[/bold] [dim](das 27B liest die ganze Historie auf beiden GPUs; dauert einige Minuten)[/dim]")
        try:
            built = PE.build_card(store, llm, config, res.jid, name, on_progress=lambda m: console.print(f"[dim]{m}[/dim]"))
        except ValueError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            return
        PE.save_card(store, res.jid, name=name, n_messages=built["fingerprint"]["n_msgs"], fingerprint=built["fingerprint"],
                     card=built["card"], facts=built["facts"])
        fp, st = built["fingerprint"], built["stats"]
        t = Table("Merkmal", "Wert", title=f"Stil-Fingerabdruck von {name}")
        for k_, v in (("Nachrichten / Antwort-Salven", f"{fp['n_msgs']} / {fp['n_turns']}"),
                      ("Laenge (Median, 10-90 %)", f"{int(fp['len_p50'])} Zeichen ({int(fp['len_p10'])}-{int(fp['len_p90'])})"),
                      ("Nachrichten am Stueck", f"{fp['burst_mean']} (max {fp['burst_max']})"),
                      ("klein geschrieben (Anfang)", f"{int(fp['lower_start'] * 100)} %"), ("Punkt am Ende", f"{int(fp['ends_period'] * 100)} %"),
                      ("Emojis", f"{int(fp['emoji_share'] * 100)} %  " + " ".join(e for e, _ in fp['top_emojis'][:5])),
                      ("Lachen", f"{int(fp['laugh_share'] * 100)} %"), ("typische Woerter", ", ".join(w for w, _, _ in fp['lexicon'][:12])),
                      ("Antwortzeit (25/50/75 %)", f"{fp['latency_p25']} / {fp['latency_p50']} / {fp['latency_p75']} s")):
            t.add_row(k_, v)
        console.print(t)
        console.print(f"\n[bold]Persoenlichkeitskarte[/bold] [dim]({st['facts']} belegte Fakten, {st['dropped_unverified']} unbelegte verworfen, "
                      f"{st['used']}/{st['slices']} Abschnitte)[/dim]\n{built['card']}\n")
        console.print(f"[dim]Weiter: `{brand.CMD} wa persona say <name> \"text\"`, `chat`, `eval` (misst, wie gut der Klon ist).[/dim]")

    @persona_app.command("say")
    def persona_say(
        contact: str = typer.Argument(...), text: str = typer.Argument(..., help="What YOU write to them."),
        n: int = typer.Option(6, "--n", help="Candidates to generate and rank."),
        explain: bool = typer.Option(False, "--explain", help="Show every candidate with its scores."),
    ) -> None:
        """One simulated reply of the clone to a message of yours (in the context of the real recent chat)."""
        from whatsapp import persona as PE

        ctx = _persona_ctx(contact)
        if not ctx:
            return
        console, config, llm, store, res = ctx
        console.print(_SIM_BANNER)
        try:
            r = PE.reply_as(store, llm, config, res.jid, text, n=n, on_progress=lambda m: console.print(f"[dim]{m}[/dim]"))
        except ValueError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            return
        _show_reply(console, (PE.load_card(store, res.jid) or {}).get("name", contact), r, explain)

    @persona_app.command("chat")
    def persona_chat(contact: str = typer.Argument(...), n: int = typer.Option(4, "--n", help="Candidates per reply (more = better, slower).")) -> None:
        """Talk to the clone. /quit ends, /explain toggles the candidate scores, /reset forgets the session."""
        from whatsapp import persona as PE

        ctx = _persona_ctx(contact)
        if not ctx:
            return
        console, config, llm, store, res = ctx
        card = PE.load_card(store, res.jid)
        if not card:
            console.print(f"[yellow]Noch kein Klon - erst `{brand.CMD} wa persona build`.[/yellow]")
            return
        name = card["name"]
        exs = PE.P.exchanges(PE.chat_rows(store, res.jid))
        history: list[tuple[str, str]] = []
        explain = False
        console.print(_SIM_BANNER + f"\n[dim]Du schreibst mit dem Klon von {name}. /quit, /explain, /reset[/dim]")
        while True:
            try:
                line = console.input("[bold green]du>[/bold green] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/explain":
                explain = not explain
                console.print(f"[dim]explain {'an' if explain else 'aus'}[/dim]")
                continue
            if line == "/reset":
                history = []
                console.print("[dim]neu angefangen[/dim]")
                continue
            r = PE.reply_as(store, llm, config, res.jid, line, history=history, n=n, card=card, exs=exs, judge=n > 2)
            _show_reply(console, name, r, explain)
            history += [("me", line)] + [("them", m) for m in r["messages"]]
            history = history[-40:]

    @persona_app.command("eval")
    def persona_eval(contact: str = typer.Argument(...), k: int = typer.Option(24, "--k", help="Held-out exchanges to replay."),
                     n: int = typer.Option(4, "--n", help="Candidates per reply.")) -> None:
        """Measure the clone: replay real, held-out exchanges and compare with the real replies (and a plain-prompt control)."""
        from whatsapp import persona as PE

        ctx = _persona_ctx(contact)
        if not ctx:
            return
        console, config, llm, store, res = ctx
        try:
            result = PE.evaluate(store, llm, config, res.jid, k=k, n=n, on_progress=lambda m: console.print(f"[dim]{m}[/dim]"))
        except ValueError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            return
        card = PE.load_card(store, res.jid)
        PE.save_card(store, res.jid, name=card["name"], n_messages=card["n_messages"], fingerprint=card["fingerprint"], card=card["card"],
                     facts=card["facts"], eval_={"summary": result["summary"], "k": result["k"], "cutoff": result["cutoff"]})
        console.print(PE.format_eval(result))

    @persona_app.command("show")
    def persona_show(contact: str = typer.Argument(...)) -> None:
        """The stored persona card, fingerprint rules and the last evaluation."""
        from whatsapp import persona as PE

        ctx = _persona_ctx(contact)
        if not ctx:
            return
        console, config, llm, store, res = ctx
        card = PE.load_card(store, res.jid)
        if not card:
            console.print("[yellow]Noch kein Klon.[/yellow]")
            return
        console.print(f"[bold]{card['name']}[/bold] [dim]gebaut {card['built_at'][:16]}, {card['n_messages']} Nachrichten, {len(card['facts'])} belegte Fakten[/dim]\n")
        console.print(card["card"])
        console.print("\n[bold]Schreibregeln (gemessen)[/bold]\n" + PE.P.rules_text(card["fingerprint"]))
        if card["eval"]:
            console.print("\n[bold]Letzter Test[/bold] " + json.dumps(card["eval"].get("summary"), ensure_ascii=False))

    @persona_app.command("export")
    def persona_export(contact: str = typer.Argument(...), out: str = typer.Option(None, "--out", help="Target folder.")) -> None:
        """Write training data (ChatML jsonl) for a later LoRA fine-tune. Nothing is trained here."""
        from pathlib import Path as _P
        from whatsapp import persona as PE

        ctx = _persona_ctx(contact)
        if not ctx:
            return
        console, config, llm, store, res = ctx
        try:
            info = PE.export_sft(store, res.jid, _P(out) if out else None)
        except ValueError as exc:
            console.print(f"[yellow]{exc}[/yellow]")
            return
        console.print(f"[green]Trainingsdaten:[/green] {info['train']} Beispiele + {info['val']} zur Kontrolle in {info['dir']}")

    @persona_app.command("list")
    def persona_list() -> None:
        """Which clones exist."""
        from whatsapp import persona as PE

        console = Console()
        config = load_config()
        with open_store(config) as store:
            PE.ensure_tables(store)
            rows = store.conn.execute("SELECT name, n_messages, built_at, eval FROM wa_persona_cards ORDER BY built_at DESC").fetchall()
        t = Table("Name", "Nachrichten", "gebaut", "getestet")
        for r in rows:
            t.add_row(r["name"] or "?", str(r["n_messages"]), (r["built_at"] or "")[:16], "ja" if r["eval"] and r["eval"] != "{}" else "-")
        console.print(t if rows else "[dim]Noch keine Klone.[/dim]")

    # ---------------------------------------------------------------------------- persona clone (LoRA fine-tune version)

    @wa_app.command("clone")
    def wa_clone(
        contact: str | None = typer.Argument(None, help="Contact name or number to clone. Omit to pick from a list."),
        epochs: int = typer.Option(2, "--epochs", help="Training epochs (more = closer fit, longer to train; small chats overfit)."),
    ) -> None:
        """Fine-tune a local model to text like one contact - refresh, pick, train, try it. Needs `wa clone-setup` once."""
        from whatsapp import persona_clone
        from whatsapp.tools import resolve_contact
        from rich.progress import Progress

        from agent.wa_public import wa_sync_cmd

        console = Console()
        config = load_config()
        problem = persona_clone.env_problem()
        if problem:
            console.print(f"[red]Cannot train here:[/red] {problem}")
            raise typer.Exit(code=1)

        if typer.confirm("Refresh from the WhatsApp bridge first?", default=True):
            try:
                wa_sync_cmd(days=None)
            except typer.Exit:
                console.print("[yellow]Continuing with already-synced data.[/yellow]")

        with open_store(config) as store:
            if contact:
                res = resolve_contact(store, contact)
                if res.ambiguous:
                    names = ", ".join(n or j for j, n in res.matches)
                    console.print(f"[yellow]Several chats match '{contact}': {names}.[/yellow]")
                    raise typer.Exit(code=1)
                if res.jid is None:
                    console.print(f"No chat matching '{contact}'.")
                    raise typer.Exit(code=1)
                jid, existing_name = res.jid, res.name
            else:
                candidates = persona_clone.list_candidate_contacts(store)
                if not candidates:
                    console.print(f"No 1:1 chats with enough messages yet. Run [bold]{brand.CMD} wa sync[/bold] first.")
                    raise typer.Exit(code=1)
                table = Table("#", "Name", "JID", "Messages")
                for i, c in enumerate(candidates[:20], start=1):
                    table.add_row(str(i), c["name"] or "(unnamed)", c["jid"], str(c["message_count"]))
                console.print(table)
                choice = typer.prompt("Pick a number, or type a name/number directly")
                try:
                    chosen = candidates[int(choice) - 1]
                    jid, existing_name = chosen["jid"], chosen["name"]
                except (ValueError, IndexError):
                    res = resolve_contact(store, choice)
                    if res.jid is None or res.ambiguous:
                        console.print(f"Couldn't resolve '{choice}'.")
                        raise typer.Exit(code=1) from None
                    jid, existing_name = res.jid, res.name

        display_name = typer.prompt("Display name for this persona", default=existing_name or jid.split("@")[0])
        # Consent is never assumed (no --yes for this): a clone imitates a real person.
        if not typer.confirm(f"Does {display_name} know about and agree to being cloned? "
                             "A clone imitates a real person; only clone people who agreed.", default=False):
            console.print("Not training. Ask them first.")
            raise typer.Exit(code=0)

        console.print(f"\nTraining a clone of [bold]{display_name}[/bold] - this takes a while, grab a drink.\n")
        with Progress() as progress:
            task = progress.add_task("Starting…", total=100)

            def on_progress(stage_label, pct):
                progress.update(task, description=stage_label, completed=pct)

            try:
                model_path = persona_clone.run_pipeline_with_progress(
                    agent_db_path(config), jid, display_name, on_progress, epochs=epochs
                )
            except RuntimeError as exc:
                console.print(f"[red]Training failed: {exc}[/red]")
                raise typer.Exit(code=1) from None

        with open_store(config) as store:
            persona_clone.save_clone(store, display_name, jid, model_path)
        console.print(f"\n[green]Saved.[/green] Find it later with [bold]{brand.CMD} wa clones[/bold].")

        if typer.confirm(f"Try chatting with {display_name} now?", default=True):
            persona_clone.start_chat(model_path, display_name)

    @wa_app.command("clone-setup")
    def wa_clone_setup(yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask.")) -> None:
        """Create the separate Python environment for training clones (Unsloth + PyTorch, a few GB download, once)."""
        from whatsapp import persona_clone

        console = Console()
        console.print(f"Creates {persona_clone.CLONE_ENV} with Unsloth and PyTorch for clone training (a few GB download, once).")
        if not yes and not typer.confirm("Continue?", default=True):
            raise typer.Exit(code=1)
        try:
            persona_clone.setup_env(console.print)
        except RuntimeError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None
        problem = persona_clone.env_problem()
        console.print(f"[yellow]{problem}[/yellow]" if problem else "[green]Ready:[/green] a GPU for training was found.")

    @wa_app.command("clones")
    def wa_clones() -> None:
        """List saved persona clones."""
        from whatsapp import persona_clone

        console = Console()
        config = load_config()
        with open_store(config) as store:
            clones = persona_clone.list_clones(store)
        if not clones:
            console.print(f"No saved clones yet. Run [bold]{brand.CMD} wa clone[/bold] to make one.")
            return
        table = Table("Name", "Contact", "Created")
        for c in clones:
            table.add_row(c["name"], c["contact_jid"], c["created_at"])
        console.print(table)
        console.print(f"\nStart one with [bold]{brand.CMD} wa clone-start <name>[/bold].")

    @wa_app.command("clone-start")
    def wa_clone_start(
        name: str = typer.Argument(..., help="Saved persona name."),
        rename: str | None = typer.Option(None, "--rename", help="Rename this persona before starting."),
    ) -> None:
        """Chat with a saved persona clone (Ctrl+C or 'quit' to exit and free VRAM instantly)."""
        from whatsapp import persona_clone

        console = Console()
        config = load_config()
        with open_store(config) as store:
            clone = persona_clone.get_clone(store, name)
            if not clone:
                console.print(f"No saved clone named '{name}'. See [bold]{brand.CMD} wa clones[/bold].")
                raise typer.Exit(code=1)
            if rename:
                persona_clone.rename_clone(store, name, rename)
                console.print(f"Renamed to [bold]{rename}[/bold].")
                name = rename

        persona_clone.start_chat(clone["model_path"], name)

    @wa_app.command("clone-rename")
    def wa_clone_rename(
        name: str = typer.Argument(..., help="Current persona name."),
        new_name: str = typer.Argument(..., help="New name."),
    ) -> None:
        """Rename a saved persona clone."""
        from whatsapp import persona_clone

        console = Console()
        config = load_config()
        with open_store(config) as store:
            if not persona_clone.rename_clone(store, name, new_name):
                console.print(f"No saved clone named '{name}'.")
                raise typer.Exit(code=1)
        console.print(f"Renamed [bold]{name}[/bold] to [bold]{new_name}[/bold].")

    # The deep engine is optional on top of this module: a broken or absent agent/wa_deep never breaks the commands above.
    try:
        from agent.wa_deep.cli import register_deep

        register_deep(wa_app)
    except Exception:  # noqa: BLE001
        pass
