"""Daily digest — "what's new across your chats since last time".

Feature #13 from the plan. Finds chats with new *incoming* messages since a
stored watermark, gives each a one-line gist on the fast background model, and
advances the watermark so the next run only covers what's newer. Governor-aware
(yields while gaming). Read-only over WhatsApp — it never sends anything.

The watermark lives in `wa_sync_state` under `digest_cursor` (a unix ts), so no
schema migration is needed. `mark=False` previews without advancing it.
"""

from __future__ import annotations

from whatsapp import llm_util as _U

import logging
import time
from datetime import UTC, datetime
from typing import Any

logger = logging.getLogger(__name__)

_CURSOR_KEY = "digest_cursor"
_DEFAULT_LOOKBACK_S = 24 * 3600
# Cap the number of chats we spend a model call on per digest, busiest first —
# a digest is a glance, not a full re-summarize of everything.
_MAX_CHATS = 20
# Messages of context per chat fed to the one-line gist call.
_GIST_CAP = 120

_GIST_SYSTEM = (
    "You write ONE short line (max ~20 words) saying what's new or being asked "
    "in this WhatsApp chat, from the most recent messages. Plain, factual, no "
    "preamble, no quotes. If they're waiting on a reply from the user, say so. "
    "Output only the single line."
)


def _get_cursor(store) -> int:
    row = store.conn.execute(
        "SELECT v FROM wa_sync_state WHERE k = ?", (_CURSOR_KEY,)
    ).fetchone()
    if row and row["v"]:
        try:
            return int(row["v"])
        except ValueError:
            pass
    return int(time.time()) - _DEFAULT_LOOKBACK_S


def _save_cursor(store, ts: int) -> None:
    store.conn.execute(
        "INSERT INTO wa_sync_state (k, v) VALUES (?, ?) "
        "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        (_CURSOR_KEY, str(ts)),
    )
    store.conn.commit()


def _active_chats(store, since: int):
    """Chats with new INCOMING messages since `since`, busiest first.

    Incoming only (`from_me = 0`): a digest is about what other people said,
    not an echo of what the user sent. Newsletters/broadcasts are excluded."""
    return store.conn.execute(
        """
        SELECT m.chat_jid AS jid,
               COALESCE(c.name, m.chat_jid) AS label,
               COUNT(*) AS n,
               MAX(m.timestamp) AS last_ts
        FROM wa_messages m
        LEFT JOIN wa_chats c ON c.jid = m.chat_jid
        WHERE m.timestamp > ? AND m.from_me = 0
          AND m.chat_jid NOT LIKE '%@newsletter'
          AND m.chat_jid NOT LIKE '%@broadcast'
        GROUP BY m.chat_jid
        ORDER BY n DESC, last_ts DESC
        """,
        (since,),
    ).fetchall()


def _recent_lines(store, chat_jid: str, since: int, cap: int) -> str:
    rows = store.conn.execute(
        "SELECT from_me, text, type, timestamp FROM wa_messages "
        "WHERE chat_jid = ? AND timestamp > ? ORDER BY timestamp DESC, rowid DESC LIMIT ?",
        (chat_jid, since, cap),
    ).fetchall()
    out = []
    for r in reversed(rows):
        who = "me" if r["from_me"] else "them"
        out.append(f"{who}: {r['text'] or '[' + str(r['type']) + ']'}")
    return "\n".join(out)


def daily_digest(
    store, llm: Any, config: dict[str, Any], since: int | None = None, mark: bool = True,
    on_item=None,
) -> str | None:
    """Markdown digest of chats with new incoming messages. None if nothing new.

    `since` overrides the stored watermark (unix ts). When `mark` is True the
    watermark advances to now, so the next call only covers newer messages;
    pass `mark=False` to preview without consuming.
    """
    from agent.governor import wait_until_clear

    now = int(time.time())
    since = _get_cursor(store) if since is None else since
    chats = _active_chats(store, since)
    if not chats:
        if mark:
            _save_cursor(store, now)
        return None

    model = config["models"]["background"]
    total_new = sum(r["n"] for r in chats)
    since_str = _U.local_dt(since).strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Digest — {len(chats)} chat(s), {total_new} new message(s)",
        f"_since {since_str} UTC_\n",
    ]

    shown = chats[:_MAX_CHATS]
    failures = 0
    for row in shown:
        wait_until_clear(config, on_wait=lambda r: logger.info("Digest paused: %s", r))
        if on_item is not None:
            on_item(row["label"])
        transcript = _recent_lines(store, row["jid"], since, _GIST_CAP)
        try:
            reply = "".join(
                llm.chat(
                    messages=[
                        {"role": "system", "content": _GIST_SYSTEM},
                        {"role": "user", "content": transcript},
                    ],
                    model=model,
                    stream=False,
                    num_ctx=_U.num_ctx(config, model), background=True,
                )
            ).strip()
            # An empty reply is a soft failure, not an exception — label it, but
            # still count it so a dead model doesn't burn the watermark.
            gist = (reply.splitlines() or [""])[0] or "_(no summary)_"
            if not reply:
                failures += 1
        except Exception:  # noqa: BLE001 - one bad chat must not sink the digest
            logger.warning("Digest gist for %s failed; skipping.", row["jid"])
            gist = "_(couldn't summarize)_"
            failures += 1
        # Chat names can contain markdown that mangles the bullet — neutralize it.
        label = _sanitize(row["label"])[:40]
        lines.append(f"- **{label}** ({row['n']}) — {gist}")

    if len(chats) > _MAX_CHATS:
        lines.append(f"\n_…and {len(chats) - _MAX_CHATS} more quieter chat(s)._")

    # Only advance the watermark if we actually produced something. If every
    # gist failed (e.g. Ollama down), leave it so these messages resurface next
    # run instead of being silently lost.
    if mark and failures < len(shown):
        _save_cursor(store, now)
    return "\n".join(lines)


def _sanitize(text: str) -> str:
    """Strip markdown control chars from a chat label so it can't break a bullet."""
    import re

    return re.sub(r"[*_`\[\]]", "", text)
