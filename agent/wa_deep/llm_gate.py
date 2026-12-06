"""GPU etiquette for the big model: pre-flight (games, confirmation), one job at a time, think-capable streaming call,
overflow detection. All environment access is injectable so tests never touch a GPU, a lock outside tmp or Ollama."""
from __future__ import annotations

import contextlib
import os
import threading
import time
from pathlib import Path


class GateRefused(RuntimeError):
    pass


def estimate(tokens_in: int, tokens_out: int = 9000) -> dict:
    """Hardware facts of the owner's setup: prefill ~650 tok/s, decode ~40 tok/s."""
    return {"tokens_in": tokens_in, "minutes": round(tokens_in / 650 / 60 + tokens_out / 40 / 60, 1)}


@contextlib.contextmanager
def gpu_job(name: str, *, est: dict, config: dict | None = None, interactive: bool = True, yes: bool = False,
            confirm=None, pause_fn=None, lock_path: str | Path = "data/wa_deep/gpu.lock", say=print, confirm_each_run: bool = True):
    """Pre-flight then an exclusive lock. `pause_fn(config) -> reason|None` defaults to governor.pause_reason (games, GPU busy).
    Non-interactive runs never override a pause. Interactive runs ask (default No); a clear run still asks once unless yes."""
    if pause_fn is None:
        def pause_fn(cfg):                                        # noqa: E306 - late import keeps the module light
            from agent.governor import pause_reason
            return pause_reason(cfg, ignore_foreground=True)
    reason = pause_fn(config or {})
    ask = confirm or (lambda q: input(q + " [y/N] ").strip().lower() in ("y", "yes", "j", "ja"))
    if reason:
        if not interactive:
            raise GateRefused(f"{name}: paused ({reason}); not overriding in a non-interactive run")
        say(f"Paused: {reason}.")
        if not ask("Run anyway?"):
            raise GateRefused(f"{name}: not started ({reason})")
    elif confirm_each_run and not yes:
        if not interactive:
            raise GateRefused(f"{name}: needs confirmation; pass --yes")
        if not ask(f"{name}: about {est['tokens_in']:,} tokens in, roughly {est['minutes']} min on the big model. Start?"):
            raise GateRefused(f"{name}: cancelled")
    try:
        import fcntl
    except ImportError:                                  # Windows: no cross-process lock available, run unlocked
        yield
        return
    lock = Path(lock_path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise GateRefused("another deep job is running (lock held)") from e
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()} {int(time.time())} {name}\n".encode())
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def overflow(usage: dict, est_tokens: int, num_ctx: int) -> bool:
    """True when the server probably truncated the prompt: it read clearly fewer tokens than we sent, or filled the window."""
    got = usage.get("prompt_eval_count") or 0
    if not got:
        return False
    return got < est_tokens * 0.6 or got >= num_ctx * 0.985


def think_arg(level: str) -> tuple[bool | str, str]:
    """Spike result (qwen3.8 27B through chat_with_tools_stream, 2026-11-27): think=True, "low", "medium" and "high" are all accepted.
    So the configured level is passed through as is; there is no on/off fallback and no prompt hint."""
    if level in ("", "off", "none", "false"):
        return False, ""
    return (True, "") if level == "true" else (level, "")


class OllamaCall:
    """llm(messages) -> str over chat_with_tools_stream; `.last_usage` carries prompt_eval_count / eval_count."""

    def __init__(self, client, model: str, *, think: str = "medium", num_ctx: int = 131072, temperature: float = 0.2,
                 cancel: threading.Event | None = None, on_progress=None) -> None:
        self.client, self.model, self.think, self.num_ctx, self.temperature = client, model, think, num_ctx, temperature
        self.cancel, self.on_progress = cancel, on_progress
        self.last_usage: dict = {}
        self.total = {"prompt_eval_count": 0, "eval_count": 0}

    def __call__(self, messages: list[dict]) -> str:
        think, hint = think_arg(self.think)
        msgs = list(messages)
        if hint:
            msgs = msgs + [{"role": "user", "content": hint}]
        t0, seen, thought = time.time(), [0], []

        def on_think(piece):
            seen[0] += len(piece)
            thought.append(piece)
            if self.on_progress:
                self.on_progress(f"thinking {seen[0] // 3} tokens", None)

        r = self.client.chat_with_tools_stream(msgs, self.model, [], num_ctx=self.num_ctx, think=think, on_thinking=on_think,
                                               extra_options={"temperature": self.temperature}, cancel=self.cancel)
        if r.get("_aborted"):
            raise GateRefused("cancelled")
        self.last_usage = {"prompt_eval_count": r.get("_prompt_eval_count", 0), "eval_count": r.get("_eval_count", 0),
                           "seconds": round(time.time() - t0, 1)}
        for k in self.total:
            self.total[k] += self.last_usage[k] or 0
        content = r.get("content") or ""
        if content.strip():
            return content
        reasoning = "".join(thought)
        if "{" in reasoning and "}" in reasoning:
            # the 27B sometimes puts the whole JSON answer into its reasoning; the caller's JSON extraction finds it there
            self.last_usage["answer_from_thinking"] = True
            return reasoning
        if think is False:
            return ""
        # Real run 2026-11-27: on large structured tasks (7 dimensions x 2 sides) the reasoning budget of think=medium ran out
        # mid-sentence and the answer stayed empty. Answer once more without reasoning; the chat prefix is cached, so this is cheap.
        r = self.client.chat_with_tools_stream(msgs, self.model, [], num_ctx=self.num_ctx, think=False,
                                               extra_options={"temperature": self.temperature}, cancel=self.cancel)
        if r.get("_aborted"):
            raise GateRefused("cancelled")
        self.last_usage["retried_without_thinking"] = True
        for k in self.total:
            self.total[k] += {"prompt_eval_count": r.get("_prompt_eval_count", 0), "eval_count": r.get("_eval_count", 0)}[k] or 0
        return r.get("content") or ""
