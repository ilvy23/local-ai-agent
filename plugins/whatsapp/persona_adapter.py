"""The trained LoRA adapter as one more source of candidate replies for the persona engine.

The adapter (a small base model + LoRA, trained by clone_scripts/train.py) learned the person's tone from their own
replies. It runs in a persistent worker process in the clone environment (GPU if free, else CPU), is started on first use and is
closed when the program ends. Everything here degrades to "no extra candidates": a missing adapter, a missing torch
environment or a slow start never breaks a reply. Switch off with AGENT_PERSONA_ADAPTER=0.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

from whatsapp.persona_clone import PERSONAS_DIR, SCRIPTS, clone_env_vars, env_python  # noqa: E402

WORKER = SCRIPTS / "run.py"
START_TIMEOUT = 240.0
MAX_TURNS = 12

_workers: dict[str, "_Worker"] = {}
_lock = threading.Lock()


def slug(name: str, jid: str = "") -> str:
    s = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")
    return s or ("persona-" + re.sub(r"\D", "", jid)[-6:] if jid else "persona")     # names made only of symbols


def persona_dir(name: str, jid: str = "") -> Path:
    """The folder of a persona's training data and adapter: found by the jid in meta.json, else by the name."""
    if jid and PERSONAS_DIR.exists():
        for meta in PERSONAS_DIR.glob("*/meta.json"):
            try:
                if json.loads(meta.read_text()).get("jid") == jid:
                    return meta.parent
            except Exception:  # noqa: BLE001
                continue
    return PERSONAS_DIR / slug(name, jid)


def available(name: str, jid: str = "") -> bool:
    return os.environ.get("AGENT_PERSONA_ADAPTER") != "0" and env_python().exists() and WORKER.exists() \
        and (persona_dir(name, jid) / "lora-adapter" / "adapter_model.safetensors").exists()


class _Worker:
    def __init__(self, directory: Path) -> None:
        self.lock = threading.Lock()
        self.proc = subprocess.Popen(
            [str(env_python()), "-I", str(WORKER), str(directory)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=str(directory),
            env={**clone_env_vars(), "HF_HUB_DISABLE_XET": "1", "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": ""})
        ready = threading.Event()

        def wait():
            for line in self.proc.stdout:
                if line.strip() == "READY":
                    ready.set()
                    return
        threading.Thread(target=wait, daemon=True).start()
        if not ready.wait(START_TIMEOUT) or self.proc.poll() is not None:
            self.close()
            raise RuntimeError("adapter worker did not start")
        atexit.register(self.close)

    def ask(self, messages: list[dict], n: int) -> list[list[str]]:
        with self.lock:
            self.proc.stdin.write(json.dumps({"messages": messages, "n": n}, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            reply = json.loads(self.proc.stdout.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["replies"]

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.terminate()
        except Exception:  # noqa: BLE001
            pass


def _worker(name: str, jid: str = "") -> _Worker:
    d = persona_dir(name, jid)
    with _lock:
        w = _workers.get(str(d))
        if w is None or w.proc.poll() is not None:
            w = _workers[str(d)] = _Worker(d)
        return w


def build_messages(name: str, history: list[tuple[str, str]], user_text: str) -> list[dict]:
    """Chat turns in the shape the adapter was trained on: short system line, 'me' = user, the person = assistant."""
    turns: list[list] = []
    for who, text in list(history) + [("me", user_text)]:
        role = "user" if who == "me" else "assistant"
        if not (text or "").strip():
            continue
        if turns and turns[-1][0] == role:
            turns[-1][1].append(text.strip())
        else:
            turns.append([role, [text.strip()]])
    turns = turns[-MAX_TURNS:]
    while turns and turns[0][0] == "assistant":
        turns.pop(0)
    system = f"Du bist {name} und schreibst auf WhatsApp mit Ich. Schreibe genau wie {name}."
    return [{"role": "system", "content": system}] + [{"role": r, "content": "\n".join(t)} for r, t in turns]


def candidates(name: str, history: list[tuple[str, str]], user_text: str, n: int = 3, max_msgs: int = 4,
               jid: str = "") -> list[list[str]]:
    """Up to n candidate replies (each a list of messages). [] whenever anything is unavailable."""
    if n <= 0 or not available(name, jid):
        return []
    try:
        out = _worker(name, jid).ask(build_messages(name, history, user_text), n)
    except Exception:  # noqa: BLE001
        logger.warning("adapter candidates unavailable", exc_info=True)
        return []
    seen, res = set(), []
    for msgs in out:
        msgs = [m for m in msgs if m][:max_msgs]
        key = tuple(msgs)
        if msgs and key not in seen:
            seen.add(key)
            res.append(msgs)
    return res
