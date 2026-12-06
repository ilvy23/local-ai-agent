"""Overnight deep-analysis queue — opt-in, idle-gated unrestricted profiles.

The unrestricted 27B profile is slow and heavy, so instead of babysitting it you
queue the *specific* people you want (never a blanket sweep of everyone) and let
it drain when the machine is genuinely idle — i.e. overnight, while you're not
gaming. The same age-aware, evidence-gated prompts and guardrails as the manual
`wa profile --unrestricted` apply; this only changes *when* it runs, not *what*.

Design notes:
- The queue is a JSON list of contact JIDs in `wa_sync_state` (key
  `unrestricted_queue`) — no schema migration for a handful of pending items.
- Draining waits for *sustained* clear (the governor reporting no game / low GPU
  continuously for a window), not a momentary gap, so a 27B run never kicks off
  during a brief pause between game loads. `--force` skips that wait.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from whatsapp.unrestricted import build_unrestricted_profile, recently_profiled

logger = logging.getLogger(__name__)

_KEY = "unrestricted_queue"
# The machine must be clear this long, continuously, before a heavy run starts.
_SUSTAINED_CLEAR_S = 10 * 60
_POLL_S = 30.0


def _load(store) -> list[str]:
    row = store.conn.execute(
        "SELECT v FROM wa_sync_state WHERE k = ?", (_KEY,)
    ).fetchone()
    if not row or not row["v"]:
        return []
    try:
        data = json.loads(row["v"])
        return [str(x) for x in data] if isinstance(data, list) else []
    except ValueError:
        return []


def _save(store, jids: list[str]) -> None:
    store.conn.execute(
        "INSERT INTO wa_sync_state (k, v) VALUES (?, ?) "
        "ON CONFLICT(k) DO UPDATE SET v = excluded.v",
        (_KEY, json.dumps(jids)),
    )
    store.conn.commit()


def add(store, contact_jid: str) -> bool:
    """Queue a contact for overnight deep analysis. False if already queued or
    if it's a group (unrestricted profiles are 1:1 only)."""
    if contact_jid.endswith("@g.us"):
        return False
    jids = _load(store)
    if contact_jid in jids:
        return False
    jids.append(contact_jid)
    _save(store, jids)
    return True


def remove(store, contact_jid: str) -> bool:
    jids = _load(store)
    if contact_jid not in jids:
        return False
    _save(store, [j for j in jids if j != contact_jid])
    return True


def list_queue(store) -> list[dict[str, str]]:
    """Pending items with display names, in queued order."""
    jids = _load(store)
    out = []
    for jid in jids:
        row = store.conn.execute(
            "SELECT name FROM wa_chats WHERE jid = ?", (jid,)
        ).fetchone()
        out.append({"jid": jid, "label": (row["name"] if row and row["name"] else jid)})
    return out


def clear(store) -> int:
    n = len(_load(store))
    _save(store, [])
    return n


def _wait_sustained_clear(
    config: dict, log: Callable[[str], None], sustained_s: float = _SUSTAINED_CLEAR_S
) -> None:
    """Block until the machine has been governor-clear continuously for
    `sustained_s`. A single game/GPU spike restarts the window."""
    from agent.governor import pause_reason, wait_until_clear

    while True:
        # ignore_foreground: this drain itself marks foreground (it uses the big
        # model), so it must not pause on its own lock — but still yields to games.
        wait_until_clear(config, on_wait=lambda r: log(f"paused: {r}"), ignore_foreground=True)
        start = time.monotonic()
        while time.monotonic() - start < sustained_s:
            time.sleep(_POLL_S)
            reason = pause_reason(config, ignore_foreground=True)
            if reason is not None:
                log(f"idle window interrupted ({reason}); waiting again")
                break
        else:
            return


def drain(
    store,
    llm: Any,
    config: dict[str, Any],
    effort: str = "high",
    force: bool = False,
    log: Callable[[str], None] = lambda _m: None,
) -> dict[str, int]:
    """Run queued deep profiles when the machine is idle. Returns counts.

    For each queued contact: (unless `force`) wait for a sustained idle window,
    skip it if it was profiled in the last 24h, otherwise build+store the deep
    profile, then remove it from the queue (so a crash resumes cleanly). One bad
    contact never aborts the batch.
    """
    done = skipped = failed = 0
    while True:
        jids = _load(store)
        if not jids:
            break
        jid = jids[0]
        if not force:
            _wait_sustained_clear(config, log)

        if recently_profiled(store, jid, within_hours=24):
            log(f"skip {jid}: profiled within 24h")
            remove(store, jid)
            skipped += 1
            continue
        try:
            log(f"deep-profiling {jid} (effort={effort})…")
            result = build_unrestricted_profile(store, llm, config, jid, effort=effort)
            if result is None:
                log(f"skip {jid}: group or too few messages")
                skipped += 1
            else:
                done += 1
                log(f"done {jid}")
        except Exception as exc:  # noqa: BLE001 - one bad contact must not sink the queue
            logger.warning("Overnight profile for %s failed: %s", jid, exc)
            failed += 1
        remove(store, jid)

    return {"done": done, "skipped": skipped, "failed": failed}
