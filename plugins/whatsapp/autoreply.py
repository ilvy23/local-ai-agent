"""Autonomous auto-reply for allowlisted contacts.

Safety-first. Modes (config whatsapp.auto_reply.mode):
  off   — do nothing.
  draft — draft a reply, confidence-gate it, and HOLD it for you to see. Never
          sends. (The safe default.)
  shadow— like auto, but NOTHING is ever sent (a test day): rows queue as
          'shadow', flush_due simulates them ('shadow_sent', bridge never
          touched), and shadow_rows() pairs the drafts with your real replies
          for the evening comparison.
  auto  — additionally send scheduled drafts once their random 10-15 min delay
          elapses, past the confidence gate and daily cap.

Every decision is logged to wa_autoreply (see `audit()` for the full history,
not just what's still pending). Guardrails that always apply, even in auto:
only allowlisted contacts (capped at MAX_ALLOWLIST - see `check_allowlist_size`,
enforced by the CLI's `wa auto allow add`, not here, since this module only
ever reads the list); a hard kill switch file (`halted()`/HALT_FILE - `touch`
it and the very next cycle, in any mode, does nothing; remove it to resume);
a confidence gate holds anything serious/uncertain; if YOU have replied to the
contact since their message, the pending reply is cancelled; a hard daily
send cap; and the drafting itself is on the big model for quality.
`handle_inbound` queues; `flush_due` sends (auto only).

At-most-once sending: a row is marked 'sending' and COMMITTED before the bridge
is called, so a crash mid-send can never double-send; a send that fails goes
back to 'scheduled' with an attempt counter and becomes 'failed' after
MAX_SEND_ATTEMPTS. Scheduled rows older than stale_after_s are expired, not
sent (the daily cap hit yesterday / the machine was off / the mode was switched
later). A ping-pong guard (`_rate_limited`) holds contacts answered too often.
The first ever run initialises the cursor to the newest message and answers
nothing, and inbound messages older than max_age_s are never answered - coming
back from a pause must not resurrect a backlog.

MAX_ALLOWLIST and the kill switch exist specifically because of a past incident
where a buggy version of this autonomously messaged every past contact at
once, in an AI-sounding way, with no cap and no fast way to stop it. The
allowlist itself is still the primary defense (nothing outside it is ever
touched) - these are the backstop for when that defense has already failed.
"""

from __future__ import annotations

import contextlib
import os
import random
import re
import time
from datetime import UTC, datetime
from typing import Any

_CURSOR = "autoreply_cursor"

# --------------------------------------------------------------------------------- kill switch

HALT_FILE = os.path.join(os.path.dirname(__file__), "AUTOREPLY_HALT")
MAX_ALLOWLIST = 5  # hard ceiling on auto_reply_contacts - "everyone I've ever texted" must be impossible by construction

# Loop/ping-pong guard (see `_rate_limited`): a contact answered 4+ times in any
# rolling hour, or 3+ auto messages in a row with nothing from them since, gets
# held instead of answered.
MAX_PER_CONTACT_PER_HOUR = 4
MAX_UNANSWERED_IN_A_ROW = 3
MAX_SEND_ATTEMPTS = 3  # a row still failing after this many bridge attempts is 'failed', never retried again


def halted() -> bool:
    """True if the file-based kill switch is present. Checked first, every cycle, in both
    handle_inbound and flush_due - no mode, confidence gate, or cap matters if this is set.
    `touch`/`rm` it directly; no CLI round-trip needed when something looks wrong."""
    return os.path.exists(HALT_FILE)


def halt(reason: str = "") -> None:
    """Write the kill switch file. Idempotent - halting twice is a no-op."""
    with open(HALT_FILE, "w") as f:
        f.write(reason or "halted")


def resume() -> bool:
    """Remove the kill switch file. Returns True if it was actually set."""
    was_set = halted()
    with contextlib.suppress(FileNotFoundError):
        os.remove(HALT_FILE)
    return was_set


def check_allowlist_size(contacts: list) -> None:
    """Raise if `contacts` would exceed MAX_ALLOWLIST. Called by the CLI's `wa auto allow
    add` before it writes - not by handle_inbound/flush_due, which only ever read the list
    as it already is; this is about never letting it GROW past the ceiling, not about
    re-punishing a list a human already (somehow) set larger by hand."""
    if len(contacts) > MAX_ALLOWLIST:
        raise ValueError(
            f"That would allow {len(contacts)} contacts; the hard ceiling is {MAX_ALLOWLIST}. "
            "This auto-reply feature is for a small number of close contacts, not a mailing list - "
            "raise MAX_ALLOWLIST yourself in autoreply.py if you've truly thought this through."
        )

# The gate holds three things: money, credentials, private details. All three are
# keyword-shaped, so this is a regex, not an LLM call. An 8B asked to classify
# these held 'treffen' and passed 'gib mir die adresse von tim' — a coin-flip
# dressed up as a safety rail. Deterministic, testable, and free.
# ponytail: keywords, deliberately over-inclusive (a false hold costs one manual
# reply; a false pass leaks a password). Reach for a model only if this misses.
_SENSITIVE = re.compile(
    # credentials
    r"passwor[dt]|passwd|log[ -]?in|zugangsdaten|\bpin\b|\btan\b|\bcode\b|\bcodes\b|"
    r"2fa|verifizierung|bestätigungscode|credentials"
    # money — only a REQUEST for it. A bare price ("38.08€") is normal chat.
    r"|leih|geliehen|schulde|überweis|iban|kontonummer|paypal|kreditkarte|\bcvv\b"
    r"|(gib|schick|brauch|hast|kannst)[^\n]{0,25}(geld|euro|€|cash)"
    # private details
    r"|adresse|anschrift|wo wohnt|handynummer|telefonnummer|nummer von"
    r"|address|phone number",
    re.IGNORECASE,
)


def _is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(text or ""))


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def _cfg(config: dict) -> dict:
    return config["whatsapp"].get("auto_reply", {}) or {}


def _mode(config: dict) -> str:
    return _cfg(config).get("mode", "off")


def _is_group_jid(jid: str) -> bool:
    """Groups, broadcasts, newsletters and status are never auto-answered, even if a
    hand-edited config somehow lists one - a group has no single 'you' and a
    broadcast would be answered into the void for everyone to see."""
    return jid.endswith(("@g.us", "@broadcast", "@newsletter"))


def _allow_jids(store, config: dict) -> list[str]:
    from whatsapp.tools import resolve_contact

    out = []
    for name in config["whatsapp"].get("auto_reply_contacts") or []:
        jid = resolve_contact(store, name).jid
        if jid and not _is_group_jid(jid):
            out.append(jid)
    return out


def _get_cursor(store) -> int:
    row = store.conn.execute("SELECT v FROM wa_sync_state WHERE k=?", (_CURSOR,)).fetchone()
    try:
        return int(row["v"]) if row and row["v"] else 0
    except (ValueError, TypeError):
        return 0


def _set_cursor(store, rowid: int) -> None:
    store.conn.execute(
        "INSERT INTO wa_sync_state (k,v) VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v",
        (_CURSOR, str(rowid)),
    )


_URGENT_SYSTEM = (
    "Reply with ONLY one word: 'now' or 'wait'. Given the current time and the "
    "recent chat, say 'now' if this message needs a QUICK reply because something "
    "is happening soon — a meetup/plan in the next ~30 min, they're on their way "
    "or waiting, or words like 'gleich', 'jetzt', 'komm', 'wo bist du', 'treffen', "
    "'bin da', or a time that's basically now. Say 'wait' if it's casual and a "
    "reply in 10-15 min is totally fine."
)


def _is_urgent(llm, config: dict, context: str, incoming: str) -> bool:
    """True if the reply should go out near-immediately (imminent plan/waiting)."""
    from datetime import datetime

    from whatsapp import llm_util as U  # same model + loaded context as the draft: no second model, no reload

    now = datetime.now().astimezone().strftime("%H:%M")
    try:
        v = "".join(
            llm.chat(
                messages=[{"role": "system", "content": _URGENT_SYSTEM},
                          {"role": "user",
                           "content": f"Current time: {now}\n\nRecent chat:\n{context}\n\n"
                                      f"Their message: {incoming}"}],
                model=config["models"].get("responder", config["models"]["background"]), stream=False,
                num_ctx=U.num_ctx(config, config["models"].get("responder", config["models"]["background"])), background=True,
            )
        ).strip().lower()
    except Exception:  # noqa: BLE001 - if unsure, treat as not urgent (normal delay)
        return False
    return v.startswith("now")


def _confidence_ok(llm, config: dict, incoming: str) -> bool:
    """True if it's safe to auto-answer. Only money/credentials/private-detail
    requests are held back — everything else is normal chat. `llm`/`config` are
    unused now that the gate is deterministic; kept so callers don't change."""
    return not _is_sensitive(incoming)


def _user_replied_since(store, jid: str, ts: int) -> bool:
    row = store.conn.execute(
        "SELECT 1 FROM wa_messages WHERE chat_jid=? AND from_me=1 AND timestamp>=? LIMIT 1",
        (jid, ts),
    ).fetchone()
    return row is not None


def _sent_today(store, config: dict | None = None) -> int:
    """Sends that happened today. In shadow mode a 'shadow_sent' row is what the
    real mode would have sent, so it counts like 'sent' - the simulation must hit
    the same daily cap the real mode would. Real mode counts real sends only."""
    start = int(datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    status = "'shadow_sent'" if config is not None and _mode(config) == "shadow" else "'sent','sending'"
    return store.conn.execute(
        f"SELECT COUNT(*) FROM wa_autoreply WHERE status IN ({status}) AND send_at>=?", (start,)
    ).fetchone()[0]


def _should_nudge(
    now: int, last_msg_ts: int, quiet_after_s: int, nudges_since_reply: int,
    max_nudges: int, hour: int, quiet_hours: tuple[int, int],
) -> bool:
    """Pure decision: may we send an unprompted message to revive the chat?

    Nudging is bounded on purpose. A bot that re-pings forever isn't keeping a
    conversation alive, it's pestering someone. After `max_nudges` unanswered
    nudges the loop gives up and waits for them.
    """
    if now - last_msg_ts < quiet_after_s:
        return False  # they're still talking (or just did)
    if nudges_since_reply >= max_nudges:
        return False  # they've gone quiet and we've already tried; let it go
    start, end = quiet_hours
    # (23, 8) wraps midnight: 23:00-07:59 is off-limits; (13, 15) is 13:00-14:59; equal = no quiet hours.
    if (start <= hour or hour < end) if start > end else start <= hour < end:
        return False
    return True


def _nudges_since_last_inbound(store, jid: str, config: dict | None = None) -> int:
    last_in = store.conn.execute(
        "SELECT MAX(timestamp) FROM wa_messages WHERE chat_jid=? AND from_me=0", (jid,)
    ).fetchone()[0] or 0
    status = "'shadow_sent'" if config is not None and _mode(config) == "shadow" else "'sent'"
    return store.conn.execute(
        f"SELECT COUNT(*) FROM wa_autoreply WHERE contact_jid=? AND status={status} "
        "AND reason IN ('nudge','opener') AND send_at>=?", (jid, last_in),
    ).fetchone()[0]


def _last_message_ts(store, jid: str) -> int:
    return store.conn.execute(
        "SELECT MAX(timestamp) FROM wa_messages WHERE chat_jid=?", (jid,)
    ).fetchone()[0] or 0


def _sent_statuses(config: dict | None) -> tuple[str, ...]:
    """Which wa_autoreply statuses count as "an auto message went out" for this
    config. Real sends only, except in shadow mode, where a 'shadow_sent' row is
    what the real mode would have sent - the limits must bind the same way there."""
    return ("sent", "sending", "shadow_sent") if config is not None and _mode(config) == "shadow" \
        else ("sent", "sending")


def _auto_sent_since(store, jid: str, ts: int, config: dict | None = None) -> int:
    """Auto messages sent to this contact at/after `ts`. 'sent' rows are the ones that
    actually went out; 'sending' rows were marked sent-or-not but not yet confirmed,
    so count them too rather than racing a second message past the guard."""
    statuses = _sent_statuses(config)
    return store.conn.execute(
        f"SELECT COUNT(*) FROM wa_autoreply WHERE contact_jid=? AND status IN ({','.join('?' * len(statuses))}) "
        "AND COALESCE(send_at, 0)>=?",
        (jid, *statuses, ts),
    ).fetchone()[0]


def _auto_unanswered_run(store, jid: str, config: dict | None = None) -> int:
    """How many auto messages went to this contact since their last inbound message -
    the ping-pong guard's 'consecutive' measure. 0 if anything from them came after."""
    last_in = store.conn.execute(
        "SELECT MAX(timestamp) FROM wa_messages WHERE chat_jid=? AND from_me=0", (jid,)
    ).fetchone()[0] or 0
    return _auto_sent_since(store, jid, last_in, config)


def _rate_limited(store, jid: str, config: dict) -> bool:
    """True if this contact must not get another auto message right now (ping-pong guard).
    Bounded on both axes: a rolling-hour send cap, and consecutive unanswered replies
    after which we wait for THEM to break the silence."""
    ac = _cfg(config)
    now = int(time.time())
    max_hour = ac.get("max_per_contact_per_hour", MAX_PER_CONTACT_PER_HOUR)
    max_run = ac.get("max_unanswered_in_row", MAX_UNANSWERED_IN_A_ROW)
    if max_hour and _auto_sent_since(store, jid, now - 3600, config) >= max_hour:
        return True
    return bool(max_run) and _auto_unanswered_run(store, jid, config) >= max_run


def _mark_sending(store, row_id: int) -> None:
    """Claim a row for sending BEFORE bridge.send and commit it: if we die mid-send the
    row stays 'sending' and is never resent (at-most-once)."""
    store.conn.execute("UPDATE wa_autoreply SET status='sending' WHERE id=?", (row_id,))
    store.conn.commit()


def _send_failure(store, row_id: int, max_attempts: int = MAX_SEND_ATTEMPTS) -> None:
    """One more failed attempt: back to 'scheduled' for a retry, or 'failed' for good.
    Only touches rows still in 'sending' - a claim from a crashed run that we don't
    own must not have its counter bumped."""
    store.conn.execute(
        "UPDATE wa_autoreply SET attempts=attempts+1, "
        "status=CASE WHEN attempts+1>=? THEN 'failed' ELSE 'scheduled' END, "
        "reason=CASE WHEN attempts+1>=? THEN 'send failed ' || (attempts+1) || ' times' ELSE reason END "
        "WHERE id=? AND status='sending'",
        (max_attempts, max_attempts, row_id),
    )
    store.conn.commit()


def _maybe_delivered(exc: Exception) -> bool:
    """True unless the error proves the bridge never got the request (it was not
    reachable, or refused our token). A read timeout or a dropped connection can
    come AFTER the bridge sent the message, so such a row must never be retried."""
    import httpx

    from whatsapp.bridge_client import BridgeError

    cause = exc.__cause__
    if isinstance(exc, BridgeError) and cause is None:
        return False  # token rejected before any send
    return not isinstance(cause, (httpx.ConnectError, httpx.ConnectTimeout))


def _outcome_unknown(store, row_id: int) -> None:
    """Leave the row 'sending' (it counts as sent for every limit) and say why."""
    store.conn.execute(
        "UPDATE wa_autoreply SET reason='send outcome unknown' WHERE id=? AND status='sending'", (row_id,))
    store.conn.commit()


def nudge_if_quiet(store, llm, config: dict, bridge, log=lambda _m: None) -> int:
    """Loop mode: if an allowlisted contact has gone quiet, send one opener to
    revive the chat. Bounded by max_nudges, quiet hours, the same sensitive gate
    as replies, and the same group guard. Auto and shadow modes; in shadow the
    opener is only recorded as 'shadow_sent', the bridge is never called."""
    lc = _cfg(config).get("loop", {}) or {}
    mode = _mode(config)
    if mode not in ("auto", "shadow") or not lc.get("enabled"):
        return 0
    shadow = mode == "shadow"
    from whatsapp.responder import draft_reply

    now = int(time.time())
    hour = datetime.now().astimezone().hour
    quiet_hours = tuple(lc.get("quiet_hours", [23, 8]))
    cap = _cfg(config).get("daily_cap", 8)
    sent = 0
    for jid in _allow_jids(store, config):
        if _is_group_jid(jid):
            continue
        if cap and _sent_today(store, config) >= cap:
            log("nudge skipped: daily cap reached")
            break
        if not _should_nudge(
            now, _last_message_ts(store, jid), lc.get("quiet_after_s", 900),
            _nudges_since_last_inbound(store, jid, config), lc.get("max_nudges", 2),
            hour, quiet_hours,
        ):
            continue
        if _rate_limited(store, jid, config):
            log(f"nudge held for rate limit: {jid}")
            continue
        msg = draft_reply(store, llm, config, jid, high_quality=True, opener=True)
        if not msg:
            continue
        if _is_sensitive(msg):
            # Same gate as replies: an opener that asks about money/credentials/
            # private details is never sent autonomously.
            store.conn.execute(
                "INSERT INTO wa_autoreply (contact_jid, incoming_id, incoming_text, draft, "
                "status, reason, send_at, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (jid, None, None, msg, "held", "confidence gate", None, _utcnow()),
            )
            log(f"nudge held (sensitive opener) for {jid}")
            continue
        if shadow:
            # Shadow mode: record the opener as "would have been sent now" and
            # never touch the bridge. Counts toward the limits like a real send.
            store.conn.execute(
                "INSERT INTO wa_autoreply (contact_jid, incoming_id, incoming_text, draft, "
                "status, reason, send_at, created_at, sent_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (jid, None, None, msg, "shadow_sent", "nudge", now, _utcnow(), _utcnow()),
            )
            sent += 1
            log(f"nudge shadow-recorded for {jid}: {msg[:40]!r}")
            continue
        # At-most-once like flush_due: claim the row before the bridge call.
        cur = store.conn.execute(
            "INSERT INTO wa_autoreply (contact_jid, incoming_id, incoming_text, draft, "
            "status, reason, send_at, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (jid, None, None, msg, "sending", "nudge", now, _utcnow()),
        )
        row_id = cur.lastrowid
        store.conn.commit()
        try:
            result = bridge.send(jid, msg)
        except Exception as exc:  # noqa: BLE001 - a failed nudge is not fatal and is never resent
            if _maybe_delivered(exc):
                _outcome_unknown(store, row_id)
            else:
                store.conn.execute(
                    "UPDATE wa_autoreply SET status='failed', reason='send failed' WHERE id=? AND status='sending'",
                    (row_id,))
            log(f"nudge send failed: {exc}")
            continue
        if not (result or {}).get("ok"):
            store.conn.execute(
                "UPDATE wa_autoreply SET status='failed', reason='send failed' WHERE id=? AND status='sending'",
                (row_id,))
            log(f"nudge rejected: {(result or {}).get('error')}")
            continue
        store.conn.execute(
            "UPDATE wa_autoreply SET status='sent', sent_at=? WHERE id=? AND status='sending'",
            (_utcnow(), row_id),
        )
        sent += 1
        log(f"nudge SENT to {jid}: {msg[:40]!r}")
    store.conn.commit()
    return sent


@contextlib.contextmanager
def _as_of(store, ts: int | None):
    """Shadow mode drafts as if it were the moment the message came in: a TEMP view named wa_messages shadows the
    real table (SQLite resolves unqualified names in temp first), so your real reply, sent later, is invisible to
    every query the drafting does (recent chat, vibe, speech profile) - the draft cannot copy it."""
    if ts is None:
        yield
        return
    store.conn.execute(f"CREATE TEMP VIEW wa_messages AS SELECT rowid AS rowid, * FROM main.wa_messages WHERE timestamp <= {int(ts)}")
    try:
        yield
    finally:
        store.conn.execute("DROP VIEW IF EXISTS temp.wa_messages")


def _ensure_speech_profile(store, llm, config: dict, jid: str, log) -> None:
    """The first time a contact writes, profile how the user writes in that chat before drafting.
    Built on the responder model (the background model may not be installed). Best-effort."""
    from whatsapp.speech import build_speech_profile, get_speech_profile

    if get_speech_profile(store, jid):
        return
    try:
        models = config["models"]
        cfg = {**config, "models": {**models, "background": models.get("responder", models["background"])}}
        build_speech_profile(store, llm, cfg, jid)
    except Exception as exc:  # noqa: BLE001 - the draft still works without a profile
        log(f"speech profile failed: {type(exc).__name__}")


def handle_inbound(store, llm, config: dict, log=lambda _m: None) -> int:
    """Draft + queue replies for new inbound messages from allowlisted contacts.
    Returns the number queued. No sending happens here."""
    if halted():
        log(f"auto-reply halted ({HALT_FILE} exists) - doing nothing")
        return 0
    if _mode(config) == "off":
        return 0
    from whatsapp.responder import draft_reply

    # Shadow never sends, so it drafts for every 1:1 chat (groups are skipped below);
    # auto stays limited to the allowlist.
    shadow_all = _mode(config) == "shadow"
    jids = set() if shadow_all else set(_allow_jids(store, config))
    if not jids and not shadow_all:
        return 0
    cursor = _get_cursor(store)
    if not cursor:
        # First ever run: initialise the cursor at the newest message and answer
        # nothing. A backlog of unanswered old messages must NEVER be auto-answered
        # on activation day - that is the "buggy version messaged everyone at once"
        # incident, and the allowlist alone does not protect against it.
        newest = store.conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM wa_messages").fetchone()[0]
        _set_cursor(store, newest)
        store.conn.commit()
        log(f"auto-reply first run - cursor initialised at rowid {newest}, nothing queued")
        return 0
    q = ",".join("?" * len(jids))
    rows = store.conn.execute(
        f"SELECT rowid AS rid, id, chat_jid, text, timestamp, type FROM wa_messages "
        f"WHERE rowid > ? AND from_me=0 {'' if shadow_all else f'AND chat_jid IN ({q})'} ORDER BY rowid",
        (cursor, *jids),
    ).fetchall()
    if not rows:
        return 0

    # The cursor still has to move past EVERY row (image, sticker, ...), text or not -
    # otherwise the next call keeps re-seeing a skipped media message forever. Only
    # "text" rows are eligible to be the one replied to: a media row's `text` is a
    # placeholder like "[image]" (see bridge/normalize.js) - drafting a reply to that
    # literal string is exactly the "answers things it can't actually see" failure
    # this guards against. Reply once to the LATEST TEXT message per contact (don't
    # spam a burst), but still track the true max rowid across all of them.
    latest: dict[str, Any] = {}
    max_rid = cursor
    for r in rows:
        max_rid = max(max_rid, r["rid"])
        if r["type"] == "text" and not _is_group_jid(r["chat_jid"]):
            latest[r["chat_jid"]] = r

    ac = _cfg(config)
    lo, hi = ac.get("delay_min_s", 600), ac.get("delay_max_s", 900)
    max_age = ac.get("max_age_s", 10800)  # 3 h: after a pause, never answer stale messages
    now_ts = int(time.time())
    queued = 0
    for jid, r in latest.items():
        if _mode(config) != "shadow" and _user_replied_since(store, jid, r["timestamp"]):
            continue  # you already handled it (shadow drafts anyway: your real reply is what it is compared with)
        if now_ts - r["timestamp"] > max_age:
            log(f"auto-reply skipped stale message from {jid} ({now_ts - r['timestamp']}s old)")
            continue
        # Supersede any still-pending reply to this contact (drafts included: they
        # must not linger next to the replacement as if still awaiting review).
        # In shadow mode older 'shadow' rows are superseded the same way: the real
        # mode would also only answer the latest message.
        supersede = ("held", "scheduled", "draft")
        if _mode(config) == "shadow":
            supersede = ("held", "scheduled", "draft", "shadow")
        store.conn.execute(
            f"UPDATE wa_autoreply SET status='cancelled', reason='superseded' "
            f"WHERE contact_jid=? AND status IN ({','.join('?' * len(supersede))})",
            (jid, *supersede))
        text = r["text"] or ""
        with _as_of(store, r["timestamp"] if _mode(config) == "shadow" else None):
            _ensure_speech_profile(store, llm, config, jid, log)  # auto and shadow: never draft without the style profile
            draft = draft_reply(store, llm, config, jid, incoming=text, high_quality=True)
        if not draft:
            continue
        if _mode(config) == "draft":
            # Draft mode must never queue a send: hold the row for review instead.
            status, reason, send_at = "draft", "draft mode", None
        elif _rate_limited(store, jid, config):
            status, reason, send_at = "held", "rate limit", None
        elif _confidence_ok(llm, config, text):
            # In shadow mode a "scheduled" row is a 'shadow' row: flush_due never
            # sends it, it only simulates the send time.
            sched = "shadow" if _mode(config) == "shadow" else "scheduled"
            from whatsapp.responder import _recent

            if ac.get("speed") == "instant":
                # Instant mode: send on this very cycle — no delay, no urgency call.
                status, reason, send_at = sched, "instant", int(time.time())
            elif _is_urgent(llm, config, _recent(store, jid), text):
                # Imminent plan/waiting — reply near-immediately (a few seconds,
                # not robotic-instant), overriding the 10-15 min delay.
                status, reason, send_at = sched, "urgent", int(time.time()) + random.randint(5, 30)
            else:
                status, reason, send_at = sched, None, int(time.time()) + random.randint(lo, hi)
        else:
            status, reason, send_at = "held", "confidence gate", None
        store.conn.execute(
            "INSERT INTO wa_autoreply (contact_jid, incoming_id, incoming_text, draft, "
            "status, reason, send_at, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (jid, r["id"], text, draft, status, reason, send_at, _utcnow()),
        )
        queued += 1
        log(f"auto-reply {status} for {jid}: {draft[:40]!r}")
    _set_cursor(store, max_rid)
    store.conn.commit()
    return queued


def flush_due(store, config: dict, bridge, log=lambda _m: None) -> int:
    """Send scheduled replies whose delay has elapsed ('auto' mode). In 'shadow'
    mode the same rows are only simulated: 'shadow' rows are marked 'shadow_sent'
    at their send time, the bridge is never called (works with bridge=None), and
    "you replied in the meantime" does NOT cancel - the user replying is exactly
    what shadow_rows() compares against. Re-checks every guardrail. Returns the
    number (really: would have been) sent."""
    if halted():
        log(f"auto-reply halted ({HALT_FILE} exists) - no sends this cycle")
        return 0
    mode = _mode(config)
    if mode not in ("auto", "shadow"):
        return 0
    shadow = mode == "shadow"
    cap = _cfg(config).get("daily_cap", 8)
    stale_after = _cfg(config).get("stale_after_s", 1800)
    now = int(time.time())
    due = store.conn.execute(
        "SELECT * FROM wa_autoreply WHERE status=? AND send_at<=? ORDER BY send_at",
        ("shadow" if shadow else "scheduled", now),
    ).fetchall()
    sent = 0
    for row in due:
        # Stale schedule: due for longer than stale_after_s means something went
        # wrong (cap hit yesterday, machine off, mode switched later) - the context
        # is gone, so expire it rather than send an out-of-date reply.
        if stale_after is not None and now - row["send_at"] > stale_after:
            store.conn.execute(
                "UPDATE wa_autoreply SET status='expired', reason='stale schedule' WHERE id=?",
                (row["id"],),
            )
            log(f"auto-reply expired stale scheduled row #{row['id']}")
            continue
        if _is_group_jid(row["contact_jid"]):
            # Hand-edited config listed a group/broadcast: never send there.
            store.conn.execute(
                "UPDATE wa_autoreply SET status='cancelled', reason='group/broadcast' WHERE id=?",
                (row["id"],),
            )
            continue
        if not shadow:
            # Cancel if you replied in the meantime. NOT in shadow mode: the user
            # replying is expected there and is what the evening report compares.
            inc = store.conn.execute(
                "SELECT timestamp FROM wa_messages WHERE id=?", (row["incoming_id"],)
            ).fetchone()
            if inc and _user_replied_since(store, row["contact_jid"], inc["timestamp"]):
                store.conn.execute("UPDATE wa_autoreply SET status='cancelled', reason='you replied' WHERE id=?", (row["id"],))
                continue
        if cap and _sent_today(store, config) >= cap:
            log(f"auto-reply daily cap reached; the rest waits, and expires once older than {stale_after}s")
            break
        if _rate_limited(store, row["contact_jid"], config):
            store.conn.execute(
                "UPDATE wa_autoreply SET status='held', reason='rate limit' WHERE id=?",
                (row["id"],),
            )
            log(f"auto-reply held for rate limit: {row['contact_jid']}")
            continue
        if shadow:
            # "Would have been sent at this time" - no bridge, no attempts, nothing
            # leaves the machine. Counts toward the limits like a real send.
            store.conn.execute(
                "UPDATE wa_autoreply SET status='shadow_sent', sent_at=? WHERE id=?",
                (_utcnow(), row["id"]),
            )
            sent += 1
            log(f"auto-reply shadow-sent (simulated) for {row['contact_jid']}: {row['draft'][:40]!r}")
            continue
        # At-most-once: claim the row ('sending') and COMMIT before the bridge is
        # called. A crash between claim and result leaves it 'sending', and the
        # due-query only picks up 'scheduled' - so it is never resent.
        _mark_sending(store, row["id"])
        try:
            result = bridge.send(row["contact_jid"], row["draft"])
        except Exception as exc:  # noqa: BLE001 - retried only if it surely did not go out
            if _maybe_delivered(exc):
                _outcome_unknown(store, row["id"])
            else:
                _send_failure(store, row["id"])
            log(f"auto-reply send failed: {exc}")
            continue
        if not (result or {}).get("ok"):
            _send_failure(store, row["id"])
            log(f"auto-reply send rejected: {(result or {}).get('error')}")
            continue
        store.conn.execute(
            "UPDATE wa_autoreply SET status='sent', send_at=?, sent_at=? WHERE id=?",
            (now, _utcnow(), row["id"]),
        )
        sent += 1
        log(f"auto-reply SENT to {row['contact_jid']}: {row['draft'][:40]!r}")
    store.conn.commit()
    return sent


def pending(store, limit: int = 20) -> list[dict]:
    """Held + scheduled + draft + shadow rows, newest first (for review)."""
    return [dict(r) for r in store.conn.execute(
        "SELECT * FROM wa_autoreply WHERE status IN ('held','scheduled','draft','shadow') "
        "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()]


def shadow_rows(store, since_ts: int) -> list[dict]:
    """The evening report for a shadow day. One entry per shadow decision (rows in
    'shadow', 'shadow_sent' or 'held' created at/after `since_ts`, oldest first):
    what was drafted, why a row is held, when it would have gone out - and, as
    `user_reply`, the first message YOU actually sent in that chat afterwards (text
    + timestamp, or None) so the draft can be compared against your real answer.
    Cancelled/superseded/expired rows are not decisions about this day, so they
    are not listed."""
    rows = store.conn.execute(
        "SELECT id, contact_jid, incoming_id, incoming_text, draft, status, reason, send_at, created_at "
        "FROM wa_autoreply WHERE status IN ('shadow','shadow_sent','held') ORDER BY id"
    ).fetchall()
    out = []
    for r in rows:
        created = datetime.fromisoformat(r["created_at"])
        if created.timestamp() < since_ts:
            continue  # not a decision about this day
        # The incoming message's own timestamp: a shadow nudge/opener has no
        # incoming_id, so there is nothing to pair a user reply against.
        inc_ts = None
        if r["incoming_id"]:
            inc = store.conn.execute(
                "SELECT timestamp FROM wa_messages WHERE id=?", (r["incoming_id"],)
            ).fetchone()
            inc_ts = inc["timestamp"] if inc else None
        user_reply = None
        if inc_ts is not None:
            rep = store.conn.execute(
                "SELECT text, timestamp FROM wa_messages WHERE chat_jid=? AND from_me=1 AND timestamp>=? "
                "ORDER BY timestamp, rowid LIMIT 1",
                (r["contact_jid"], inc_ts),
            ).fetchone()
            if rep:
                user_reply = {
                    "text": rep["text"],
                    "timestamp": rep["timestamp"],
                    "at": datetime.fromtimestamp(rep["timestamp"], UTC).isoformat(),
                }
        out.append({
            "id": r["id"],
            "contact_jid": r["contact_jid"],
            "incoming_id": r["incoming_id"],
            "incoming_text": r["incoming_text"],
            "incoming_ts": inc_ts,
            "draft": r["draft"],
            "status": r["status"],
            "reason": r["reason"],
            "send_at": r["send_at"],
            "created_at": r["created_at"],
            "user_reply": user_reply,
        })
    return out


def audit(store, limit: int = 100, contact_jid: str | None = None) -> list[dict]:
    """EVERY auto-reply decision ever logged - held, scheduled, cancelled, sent - newest
    first, not just what's still pending. The full accountability trail: if something was
    ever decided for a contact, it is here, whether or not it went anywhere."""
    if contact_jid:
        rows = store.conn.execute(
            "SELECT * FROM wa_autoreply WHERE contact_jid = ? ORDER BY id DESC LIMIT ?",
            (contact_jid, limit),
        ).fetchall()
    else:
        rows = store.conn.execute(
            "SELECT * FROM wa_autoreply ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
