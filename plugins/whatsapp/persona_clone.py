"""Persona clone: fine-tune a small local model (LoRA) to text like one specific contact.

The ML stack (torch, Unsloth, transformers, peft) does not live in nightage's own environment: it is installed once into
a separate Python environment (`nightage wa clone-setup`, ~4-5 GB) and the scripts in clone_scripts/ run there as
subprocesses, the same way the WhatsApp bridge runs in Node. Training needs a GPU that torch can use (NVIDIA CUDA, or
AMD ROCm where Unsloth supports it); using a trained clone also works on the CPU. Everything a clone writes is a
SIMULATION. Only clone someone who agreed to it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent import osport

CLONE_ENV = Path(os.environ.get("NIGHTAGE_CLONE_ENV") or osport.data_home() / "nightage" / "clone-env")
SCRIPTS = Path(__file__).with_name("clone_scripts")
BASE_MODEL = os.environ.get("NIGHTAGE_CLONE_BASE", "unsloth/Qwen3-1.7B")
PERSONAS_DIR = Path(os.environ.get("NIGHTAGE_PERSONAS_DIR") or osport.config_home() / "agent" / "personas")


def clone_env_vars() -> dict[str, str]:
    """Environment for the clone subprocesses. NixOS keeps the GPU driver libraries outside the usual paths."""
    env = dict(os.environ)
    if Path("/run/opengl-driver/lib").is_dir():
        env["LD_LIBRARY_PATH"] = os.pathsep.join(p for p in ("/run/opengl-driver/lib", env.get("LD_LIBRARY_PATH")) if p)
        env.setdefault("TRITON_LIBCUDA_PATH", "/run/opengl-driver/lib")   # triton would ask /sbin/ldconfig, which NixOS lacks
    return env


def env_python() -> Path:
    return CLONE_ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def setup_env(on_line=print) -> None:
    """Create the separate clone environment with uv and install Unsloth into it (a few GB, once)."""
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("needs uv (https://docs.astral.sh/uv/) to create the clone environment")
    for cmd in ([uv, "venv", "--python", "3.12", str(CLONE_ENV)], [uv, "pip", "install", "--python", str(env_python()), "unsloth"]):
        on_line("$ " + " ".join(cmd))
        if subprocess.run(cmd).returncode != 0:
            raise RuntimeError(f"failed: {' '.join(cmd)}")


def env_problem(need_gpu: bool = True) -> str | None:
    """Why training/chat cannot run here, or None."""
    if not env_python().exists():
        return "the clone environment is not set up yet: run `nightage wa clone-setup` once (downloads a few GB)"
    if need_gpu:
        r = subprocess.run([str(env_python()), "-I", "-c", "import torch; print(torch.cuda.is_available())"],
                           capture_output=True, text=True, env=clone_env_vars())
        if r.stdout.strip() != "True":
            return "training needs a GPU that PyTorch can use (NVIDIA CUDA, or AMD ROCm); none was found"
    return None


def _utcnow() -> str:
    return datetime.now(UTC).isoformat()


def list_candidate_contacts(store, min_messages: int = 20) -> list[dict]:
    """1:1 chats with enough of the contact's own messages to be worth cloning."""
    rows = store.conn.execute(
        """
        SELECT c.jid AS jid, c.name AS name, COUNT(m.id) AS n
        FROM wa_chats c JOIN wa_messages m ON m.chat_jid = c.jid AND m.from_me = 0
        WHERE COALESCE(c.is_group, 0) = 0
        GROUP BY c.jid
        HAVING n >= ?
        ORDER BY n DESC
        """,
        (min_messages,),
    ).fetchall()
    return [{"jid": r["jid"], "name": r["name"], "message_count": r["n"]} for r in rows]


def run_pipeline_with_progress(agent_db_path: str, jid: str, name: str, progress_callback, epochs: int = 2) -> str:
    """Persona card (built if missing) -> training data -> Unsloth LoRA fine-tune. Calls progress_callback(label, 0..100).
    Returns the persona folder (holds lora-adapter/), or raises RuntimeError. agent_db_path is kept for callers."""
    problem = env_problem()
    if problem:
        raise RuntimeError(problem)
    from agent.wa_shared import load_config, open_llm, open_store
    from whatsapp import persona

    config = load_config()
    with open_store(config) as store:
        if not persona.load_card(store, jid):
            progress_callback("Reading the chat (persona card)", 0.0)
            persona.build_card(store, open_llm(), config, jid, name)
        progress_callback("Exporting training data", 5.0)
        out_dir = persona.export_sft(store, jid)["dir"]
    proc = subprocess.Popen([str(env_python()), "-I", str(SCRIPTS / "train.py"), str(out_dir), "--model", BASE_MODEL,
                             "--epochs", str(epochs)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=clone_env_vars(), cwd=str(out_dir))   # unsloth writes its compile cache into the cwd
    tail: list[str] = []
    for line in proc.stdout:
        line = line.strip()
        if line.startswith("PROGRESS:"):
            progress_callback("Training", 10.0 + 90.0 * float(line.split(":", 1)[1]))
        elif line:
            tail = (tail + [line])[-5:]
    if proc.wait() != 0 or not (Path(out_dir) / "lora-adapter").exists():
        raise RuntimeError("training failed: " + " | ".join(tail))
    return str(out_dir)


def start_chat(model_path: str, name: str) -> None:
    """Talk to the clone in this terminal until /quit (GPU if free, else CPU)."""
    problem = env_problem(need_gpu=False)
    if problem:
        raise RuntimeError(problem)
    subprocess.run([str(env_python()), "-I", str(SCRIPTS / "run.py"), model_path, "--chat"], env=clone_env_vars())


def save_clone(store, name: str, jid: str, model_path: str) -> None:
    store.conn.execute(
        "INSERT INTO wa_persona_clones (name, contact_jid, model_path, created_at) VALUES (?, ?, ?, ?) "
        "ON CONFLICT(name) DO UPDATE SET contact_jid = excluded.contact_jid, "
        "model_path = excluded.model_path, created_at = excluded.created_at",
        (name, jid, model_path, _utcnow()),
    )
    store.conn.commit()


def list_clones(store) -> list[dict]:
    rows = store.conn.execute(
        "SELECT name, contact_jid, model_path, created_at FROM wa_persona_clones ORDER BY created_at DESC"
    ).fetchall()
    return [dict(r) for r in rows]


def get_clone(store, name: str) -> dict[str, Any] | None:
    row = store.conn.execute(
        "SELECT name, contact_jid, model_path, created_at FROM wa_persona_clones WHERE name = ?", (name,)
    ).fetchone()
    return dict(row) if row else None


def rename_clone(store, old_name: str, new_name: str) -> bool:
    cur = store.conn.execute(
        "UPDATE wa_persona_clones SET name = ? WHERE name = ?", (new_name, old_name)
    )
    store.conn.commit()
    return cur.rowcount > 0
