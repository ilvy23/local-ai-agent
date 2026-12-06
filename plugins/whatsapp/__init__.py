"""WhatsApp plugin — PRIVATE. Local to this machine only.

This lives in ~/.config/agent/plugins, outside the agent repo, on purpose: it
reads real conversations with real people. It must never end up in a public
checkout, so it isn't in one.

It brings its own storage (schema.py) and its own config defaults, because the
agent core knows nothing about WhatsApp.

Needs the Node bridge running and paired — see BRIDGE.md.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# The agent's config has no `whatsapp` section — the plugin owns these.
_DEFAULTS = {
    "bridge_url": "http://127.0.0.1:8765",
    "token_file": "~/.config/agent/plugins/whatsapp/bridge/bridge-token.txt",
    "summarize_batch": 200,
    "min_messages": 5,
    "profile_max_messages": 400,
}


def register(ctx) -> None:
    """Create the WhatsApp tables, fill in config, and add the query tools."""
    from whatsapp.schema import ensure_schema
    from whatsapp.tools import register_wa_tools

    ensure_schema(ctx.store.conn)

    wa = ctx.config.setdefault("whatsapp", {})
    for key, value in _DEFAULTS.items():
        wa.setdefault(key, value)
    # The deep-analysis model is optional; fall back to the everyday one rather
    # than exploding on a key the core config no longer has.
    models = ctx.config.setdefault("models", {})
    models.setdefault("unrestricted", models.get("chat", "qwen2.5:7b"))

    register_wa_tools(ctx.registry, ctx.store, ctx.vectors, ctx.llm, ctx.config)
