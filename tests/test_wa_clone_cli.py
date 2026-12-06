"""`wa clone-setup` and the consent check of `wa clone`. Fakes only: no environment is created, nothing is synced,
no model is trained, no real data is opened."""
from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

PLUGIN = Path.home() / ".config" / "agent" / "plugins" / "whatsapp" / "persona_clone.py"
pytestmark = pytest.mark.skipif(not PLUGIN.exists(), reason="WhatsApp plugin not installed")
if PLUGIN.exists():
    sys.path.insert(0, str(PLUGIN.parent.parent))


@pytest.fixture
def wa(monkeypatch):
    import agent.wa_private as private
    from agent import wa
    from whatsapp import persona_clone as pc

    calls: dict[str, list] = {"setup": [], "train": [], "sync": [], "save": []}
    monkeypatch.setattr(pc, "setup_env", lambda on_line: calls["setup"].append(1))
    monkeypatch.setattr(pc, "env_problem", lambda need_gpu=True: None)
    monkeypatch.setattr(pc, "run_pipeline_with_progress", lambda *a, **k: calls["train"].append(k) or "/tmp/x")
    monkeypatch.setattr(pc, "save_clone", lambda *a: calls["save"].append(a))
    monkeypatch.setattr(pc, "start_chat", lambda *a: None)
    import agent.wa_public as public
    monkeypatch.setattr(public, "wa_sync_cmd", lambda days=None: calls["sync"].append(1))
    monkeypatch.setattr(private, "load_config", lambda: {})
    monkeypatch.setattr(private, "open_store", lambda config: contextlib.nullcontext(SimpleNamespace()))
    monkeypatch.setattr(private, "agent_db_path", lambda config: "/nonexistent.db", raising=False)
    import whatsapp.tools as tools
    monkeypatch.setattr(tools, "resolve_contact", lambda store, c: SimpleNamespace(jid="x@s.whatsapp.net", name="Kim", ambiguous=False, matches=[]))
    return wa.wa_app, pc, calls


def test_clone_setup_creates_the_environment_and_reports_ready(wa):
    app, _pc, calls = wa
    r = CliRunner().invoke(app, ["clone-setup", "--yes"])
    assert r.exit_code == 0 and calls["setup"] == [1] and "Ready" in r.output


def test_clone_setup_failure_exits_1(wa, monkeypatch):
    app, pc, _calls = wa

    def fail(on_line):
        raise RuntimeError("needs uv")

    monkeypatch.setattr(pc, "setup_env", fail)
    r = CliRunner().invoke(app, ["clone-setup", "--yes"])
    assert r.exit_code == 1 and "needs uv" in r.output


def test_clone_stops_before_anything_when_the_environment_is_missing(wa, monkeypatch):
    app, pc, calls = wa
    monkeypatch.setattr(pc, "env_problem", lambda need_gpu=True: "run `nightage wa clone-setup` once")
    r = CliRunner().invoke(app, ["clone", "Kim"])
    assert r.exit_code == 1 and "clone-setup" in r.output and calls["sync"] == [] and calls["train"] == []


def test_no_consent_no_training(wa):
    app, _pc, calls = wa
    r = CliRunner().invoke(app, ["clone", "Kim"], input="n\n\nn\n")      # no refresh, default name, consent: no
    assert r.exit_code == 0 and calls["train"] == [] and "Ask them first" in r.output


def test_consent_trains_with_two_epochs_by_default(wa):
    app, _pc, calls = wa
    r = CliRunner().invoke(app, ["clone", "Kim"], input="n\n\ny\nn\n")   # consent: yes; do not chat afterwards
    assert r.exit_code == 0, r.output
    assert calls["train"] == [{"epochs": 2}] and calls["save"]
