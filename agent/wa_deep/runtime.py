"""Glue shared by the CLI commands: open store, resolve a contact, load a context with calibration, build the signal sheet.
Thin on purpose; every piece it calls is tested on its own."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from agent.wa_deep import cache, config as cfgmod, metrics, schema
from agent.wa_deep.context import ChatContext
from agent.wa_deep.signals import aggregate, emotion


def parse_day(s: str | None, end: bool = False) -> int | None:
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            d = datetime.strptime(s, fmt)
        except ValueError:
            continue
        if not end:
            return int(d.timestamp())
        if fmt == "%Y-%m-%d":
            return int(d.timestamp()) + 86399
        nxt = d.replace(year=d.year + 1) if fmt == "%Y" else (d.replace(year=d.year + 1, month=1) if d.month == 12 else d.replace(month=d.month + 1))
        return int(nxt.timestamp()) - 1          # a month or year as the end of a range means its last second
    import typer

    raise typer.BadParameter(f"'{s}' is not a date; use YYYY-MM-DD, YYYY-MM or YYYY")


def open_all(console):
    """-> (config, deep cfg, store). The caller closes the store."""
    from agent.wa_shared import load_config, open_store

    config = load_config()
    store = open_store(config)
    schema.ensure(store.conn)
    return config, cfgmod.load(config), store


def resolve(store, contact: str, console) -> str | None:
    if "@" in contact:
        return contact
    from agent.wa_shared import resolve_or_exit

    res = resolve_or_exit(store, contact, console)
    return res.jid if res else None


def load_ctx(store, jid: str, cfg: dict, since: str | None = None, until: str | None = None, other: str | None = None) -> ChatContext:
    ctx = ChatContext.load(store.conn, jid, since=parse_day(since), until=parse_day(until, True), other=other)
    ratio = cache.token_ratio(store.conn, cfg["model"])
    if ratio:
        ctx.calibrate(ratio)
    return ctx


def signals_for(conn, ctx, cfg: dict) -> dict:
    """Measure stage with whatever backend is installed (lexicon fallback). -> {scores, sheet, epochs, series, note}"""
    backend, note = emotion.get_backend(cfg["signals"]["emotion_model"])
    scores = emotion.score_chat(conn, ctx, backend)
    ser = metrics.series(ctx, cfg["signals"]["window_days"])
    eps = aggregate.epochs(ctx, ser)
    return {"scores": scores, "series": ser, "epochs": eps, "sheet": aggregate.signal_sheet(ctx, scores, eps), "note": note,
            "backend": backend.name}


def report_dir(cfg: dict) -> Path:
    d = Path(cfg["report_dir"]).expanduser()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    d.chmod(0o700)
    return d


def lock_path() -> Path:
    from agent.wa_shared import PROJECT_ROOT

    return Path(PROJECT_ROOT) / "data" / "wa_deep" / "gpu.lock"


def get_embedder(cfg: dict, console=None):
    """bge-m3 through Ollama (CPU) when reachable, else the offline hash embedder. Rows are stored per embedder name, so switching is safe."""
    from agent.wa_deep import embed

    try:
        from agent.wa_shared import open_llm

        emb = embed.OllamaEmbedder(open_llm(), cfg["embed_model"])
        emb(["probe"])
        return emb
    except Exception:  # noqa: BLE001 - server down, model missing, no client
        if console is not None:
            console.print("[dim]embedding model not reachable: using the offline hash embedder[/dim]")
        return embed.HashEmbedder()


def edges_for(conn, ctx, cfg: dict, console=None, min_gap_days: float = 3) -> list[dict]:
    from agent.wa_deep import connections, embed

    emb = get_embedder(cfg, console)
    return connections.build(ctx, embed.ensure(conn, ctx, emb), min_gap_days=min_gap_days, min_cos=0.3 if emb.name == "hash256" else 0.6)
