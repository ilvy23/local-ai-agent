"""Weekly summary — roll up the last 7 daily summaries.

Runs weekly (Sunday night). Reads the recent day-summary files and asks the
model for a week-in-review: the main threads, who mattered, what changed, and
what's still open. Written to data/weekly-summaries/<monday>.md, idempotent per
ISO week. Uses the background model by default (reliable); pass a bigger model
via config if you want deeper analysis.
"""

from __future__ import annotations

from whatsapp import llm_util as _U

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

_SYSTEM = (
    "You write a warm weekly recap of someone's messaging life from their daily "
    "summaries. Markdown sections: ## The week in a nutshell (3-4 sentences); "
    "## Main threads (bullet the recurring people/topics); ## Shifts (anything "
    "that changed — warmer, cooler, new people, went quiet); ## Still open "
    "(unresolved plans or replies owed). Kind, specific, no preamble."
)


def _base_dir(config: dict) -> Path:
    from agent.config import PROJECT_ROOT

    db = Path(config["data"]["db_path"])
    if not db.is_absolute():
        db = PROJECT_ROOT / db
    return db.parent


def _week_monday(day: date) -> date:
    return day - timedelta(days=day.weekday())


def weekly_summary(
    store, llm: Any, config: dict[str, Any], day: date | None = None,
    force: bool = False, log=lambda _m: None,
) -> Path | None:
    """Write the weekly recap for the ISO week containing `day` (default: today).

    None if there aren't enough daily summaries yet. Idempotent per week."""
    day = day or datetime.now().astimezone().date()
    monday = _week_monday(day)
    out_dir = _base_dir(config) / "weekly-summaries"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{monday.isoformat()}.md"
    if out.exists() and not force:
        log(f"week of {monday} already summarized")
        return out

    day_dir = _base_dir(config) / "day-summaries"
    dailies = []
    for i in range(7):
        p = day_dir / f"{(monday + timedelta(days=i)).isoformat()}.md"
        if p.exists():
            dailies.append(p.read_text())
    if len(dailies) < 2:
        log("not enough daily summaries for a weekly recap yet")
        return None

    joined = "\n\n---\n\n".join(dailies)
    model = config["models"].get("weekly") or config["models"]["background"]
    try:
        text = "".join(llm.chat(
            messages=[{"role": "system", "content": _SYSTEM},
                      {"role": "user", "content": f"Daily summaries this week:\n\n{joined}"}],
            model=model, stream=False, num_ctx=_U.num_ctx(config, model), background=True,
        )).strip()
    except Exception as exc:  # noqa: BLE001
        log(f"weekly summary failed: {exc}")
        return None

    out.write_text(
        f"# Weekly summary — week of {monday.isoformat()}\n"
        f"_from {len(dailies)} daily summaries_\n\n{text}\n"
    )
    log(f"wrote {out}")
    return out
