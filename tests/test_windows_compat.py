"""Windows fixes that can be checked without Windows (sys.platform monkeypatched; the real thing stays UNVERIFIED, see docs/PORTABILITY.md)."""
from __future__ import annotations

import ctypes
import os
import signal
import subprocess
import sys

import pytest

from agent import osport

# ── pid_alive ────────────────────────────────────────────────────────────────

def test_pid_alive_on_posix(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert osport.pid_alive(os.getpid())
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()                                             # exited and reaped: the pid is free
    assert not osport.pid_alive(p.pid)
    assert not osport.pid_alive(0) and not osport.pid_alive(-1)


def test_pid_alive_counts_a_foreign_process_as_alive(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")

    def denied(pid, sig):
        raise PermissionError
    monkeypatch.setattr(os, "kill", denied)
    assert osport.pid_alive(1234)


class _Kernel32:
    def __init__(self, handle, code):
        self.handle, self.code, self.closed = handle, code, False

    def OpenProcess(self, access, inherit, pid):
        assert access == 0x1000
        return self.handle

    def GetExitCodeProcess(self, handle, ref):
        ref._obj.value = self.code
        return 1

    def CloseHandle(self, handle):
        self.closed = True


@pytest.mark.parametrize("handle, code, alive", [(0, 0, False), (7, 259, True), (7, 0, False)])
def test_pid_alive_on_windows_never_signals(monkeypatch, handle, code, alive):
    monkeypatch.setattr(sys, "platform", "win32")
    k = _Kernel32(handle, code)
    monkeypatch.setattr(ctypes, "windll", type("W", (), {"kernel32": k}), raising=False)

    def no_kill(*a):
        raise AssertionError("os.kill on Windows terminates the process")
    monkeypatch.setattr(os, "kill", no_kill)
    assert osport.pid_alive(4321) is alive
    assert k.closed == bool(handle)


def test_night_lock_uses_pid_alive(monkeypatch, tmp_path):
    from agent.night import lock

    (tmp_path / ".night").mkdir()
    (tmp_path / ".night" / "LOCK").write_text("4321")
    monkeypatch.setattr(osport, "pid_alive", lambda pid: pid == 4321)
    assert lock.owner(tmp_path) == 4321
    monkeypatch.setattr(osport, "pid_alive", lambda pid: False)
    assert lock.owner(tmp_path) is None


# ── signals / sessions / process groups ──────────────────────────────────────

def test_night_stop_signals_skip_sighup_where_it_does_not_exist(monkeypatch):
    from agent.night import cli

    seen = []
    monkeypatch.delattr(signal, "SIGHUP", raising=False)
    monkeypatch.setattr(signal, "signal", lambda sig, h: seen.append(sig))
    cli._on_stop_signals(lambda *a: None)
    assert seen == [signal.SIGTERM]


def test_real_session_is_false_on_windows(monkeypatch):
    from agent.night import runner

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(os, "getsid", raising=False)
    assert runner.real_session(os.getpid()) is False
    assert runner._reap(os.getpid(), lambda s: None) == []


def test_night_stop_uses_taskkill_on_windows(monkeypatch):
    from agent.night import runner

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(signal, "SIGKILL", raising=False)
    monkeypatch.delattr(os, "killpg", raising=False)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **k: calls.append(argv) or subprocess.CompletedProcess(argv, 0))

    class Proc:
        pid = 555

        def poll(self):
            return 0 if calls else None
    runner._stop(Proc(), lambda s: None)
    assert calls == [["taskkill", "/T", "/F", "/PID", "555"]]


def test_install_unit_refuses_on_windows(monkeypatch):
    from typer.testing import CliRunner

    from agent.night.cli import night_app

    monkeypatch.setattr(sys, "platform", "win32")
    res = CliRunner().invoke(night_app, ["install-unit", "do it"])
    assert res.exit_code == 1 and "systemd" in res.output


def test_doctor_offers_no_chmod_fix_on_windows(monkeypatch, tmp_path):
    from agent.doctor import fixes

    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(fixes.FixRefused):
        fixes.chmod_path("600", tmp_path / "f", home=tmp_path)


# ── commands for the user's project ──────────────────────────────────────────

@pytest.mark.parametrize("platform, found, want", [("linux", None, "python3"), ("win32", None, "python"),
                                                    ("win32", r"C:\py\python3.exe", "python3")])
def test_profile_picks_the_python_command(monkeypatch, platform, found, want):
    from agent.codeagent import profile

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(profile.shutil, "which", lambda name: found)
    profile.system_python.cache_clear()
    try:
        assert profile.system_python() == want
    finally:
        profile.system_python.cache_clear()


def test_ruff_command_finds_the_windows_venv(tmp_path):
    from agent.codeagent import profile

    exe = tmp_path / ".venv" / "Scripts" / "ruff.exe"
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    assert profile.ruff_command(tmp_path) == os.path.join(".venv", "Scripts", "ruff.exe")


def test_custom_syntax_quotes_for_cmd_exe_on_windows(monkeypatch, tmp_path):
    import tempfile

    from agent.codeagent import edits

    (tmp_path / "with space").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "with space"))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(edits.shutil, "which", lambda name: "/bin/true")
    seen = []
    monkeypatch.setattr(edits.subprocess, "run", lambda cmd, **k: seen.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""))
    edits._custom_syntax("a.py", "x = 1\n", ".py", "true {file}")
    assert seen and "'" not in seen[0] and '"' in seen[0]  # cmd.exe does not understand POSIX single quotes
