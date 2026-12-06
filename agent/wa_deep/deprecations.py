"""Old private commands: dropped ones print where to go and exit non-zero; merged ones keep working for one release with a stderr notice."""
from __future__ import annotations

import functools

import typer

DROPPED = {
    "speech-profile": "now part of `wa voice` and `wa analyze`.",
}
MERGED = {
    "profile": "use `wa analyze` (grounded, with evidence).",
    "profiles": "use `wa analyze`.",
    "forget-summary": "use `wa forget`.",
    "forget-profile": "use `wa forget`.",
    "summaries": "use `wa deep-chats`.",
    "day-summary": "use `wa digest`.",
    "weekly-summary": "use `wa digest`.",
    "moments": "`wa memories` adds the messages around each moment, the state then and linked messages.",
}


def apply(wa_app: typer.Typer) -> list[str]:
    changed = []
    for info in wa_app.registered_commands:
        name = info.name or (info.callback.__name__.replace("_", "-") if info.callback else "")
        orig = info.callback
        if orig is None:
            continue
        if name in DROPPED:
            @functools.wraps(orig)
            def dropped(*a, __n=name, **k):
                typer.echo(f"`wa {__n}` was removed: {DROPPED[__n]}", err=True)
                raise typer.Exit(code=1)
            info.callback, info.hidden = dropped, True
            changed.append(name)
        elif name in MERGED:
            @functools.wraps(orig)
            def merged(*a, __n=name, __o=orig, **k):
                typer.echo(f"note: `wa {__n}` is deprecated and will be removed next release: {MERGED[__n]}", err=True)
                return __o(*a, **k)
            info.callback = merged
            changed.append(name)
    return changed
