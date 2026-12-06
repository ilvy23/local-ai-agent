"""Single entry point: register_deep(wa_app), called (guarded) from agent/wa_private.register_private."""
from __future__ import annotations

import typer


def register_deep(wa_app: typer.Typer) -> None:
    from agent.wa_deep import cli_commands

    cli_commands.register(wa_app)
    from agent.wa_deep import deprecations

    deprecations.apply(wa_app)
