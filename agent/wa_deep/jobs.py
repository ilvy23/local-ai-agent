"""Deep job records (wa_deep_jobs) and a governor-gated queue. Drain never overrides a pause (game, GPU busy)."""
from __future__ import annotations

import json
import uuid
from datetime import datetime

KINDS = ("analyze", "episodes", "taste")


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def enqueue(conn, kind: str, chat_jid: str, params: dict | None = None) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind!r}; choose one of {', '.join(KINDS)}")
    jid = uuid.uuid4().hex[:8]
    conn.execute("INSERT INTO wa_deep_jobs(id, kind, chat_jid, status, progress, started_at, error, report_path) VALUES(?,?,?,?,?,?,?,?)",
                 (jid, kind, chat_jid, "queued", 0.0, _now(), "", json.dumps(params or {})))
    conn.commit()
    return jid


def list_jobs(conn, limit: int = 30) -> list[dict]:
    return [dict(r) for r in conn.execute("SELECT * FROM wa_deep_jobs ORDER BY started_at DESC, rowid DESC LIMIT ?", (limit,))]


def set_status(conn, job_id: str, status: str, progress: float | None = None, error: str = "") -> None:
    conn.execute("UPDATE wa_deep_jobs SET status=?, progress=COALESCE(?, progress), error=?, ended_at=? WHERE id=?",
                 (status, progress, error[:300], _now() if status in ("done", "failed", "cancelled") else None, job_id))
    conn.commit()


def cancel(conn, job_id: str) -> bool:
    cur = conn.execute("UPDATE wa_deep_jobs SET status='cancelled', ended_at=? WHERE id=? AND status IN ('queued','running')", (_now(), job_id))
    conn.commit()
    return cur.rowcount > 0


def drain(conn, runner, pause_fn=None, config: dict | None = None) -> dict:
    """Run queued jobs one by one. `pause_fn(config) -> reason|None` (default: governor.pause_reason, which covers games and a busy GPU).
    A pause stops the drain; it is never overridden here."""
    if pause_fn is None:
        def pause_fn(cfg):
            from agent.governor import pause_reason
            return pause_reason(cfg or {})
    done = failed = 0
    for row in conn.execute("SELECT id, kind, chat_jid, report_path FROM wa_deep_jobs WHERE status='queued' ORDER BY rowid").fetchall():
        reason = pause_fn(config)
        if reason:
            return {"done": done, "failed": failed, "paused": reason}
        job = {"id": row["id"], "kind": row["kind"], "chat_jid": row["chat_jid"], "params": json.loads(row["report_path"] or "{}")}
        if conn.execute("SELECT status FROM wa_deep_jobs WHERE id=?", (job["id"],)).fetchone()["status"] != "queued":
            continue                                                  # cancelled while waiting
        set_status(conn, job["id"], "running", 0.0)
        try:
            runner(job)
            set_status(conn, job["id"], "done", 1.0)
            done += 1
        except Exception as e:  # noqa: BLE001
            set_status(conn, job["id"], "failed", error=f"{type(e).__name__}: {str(e)[:150]}")      # never message text: type and short reason only
            failed += 1
    return {"done": done, "failed": failed, "paused": None}
