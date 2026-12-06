from __future__ import annotations

import agent.governor as gov

CONFIG = {"background": {"pause_on_game": True, "max_gpu_percent": 40}}


def test_pause_reason_game_wins(monkeypatch):
    monkeypatch.setattr(gov, "game_running", lambda: "proton")
    monkeypatch.setattr(gov, "gpu_utilization", lambda: 5)
    assert "game" in gov.pause_reason(CONFIG)


def test_pause_reason_gpu_over_cap(monkeypatch):
    monkeypatch.setattr(gov, "game_running", lambda: None)
    monkeypatch.setattr(gov, "gpu_utilization", lambda: 80)
    assert "GPU" in gov.pause_reason(CONFIG)


def test_pause_reason_clear(monkeypatch):
    monkeypatch.setattr(gov, "game_running", lambda: None)
    monkeypatch.setattr(gov, "gpu_utilization", lambda: 10)
    assert gov.pause_reason(CONFIG) is None


def test_pause_on_game_disabled(monkeypatch):
    monkeypatch.setattr(gov, "game_running", lambda: "proton")
    monkeypatch.setattr(gov, "gpu_utilization", lambda: 10)
    cfg = {"background": {"pause_on_game": False, "max_gpu_percent": 40}}
    assert gov.pause_reason(cfg) is None


def test_wait_until_clear_returns_when_clear(monkeypatch):
    monkeypatch.setattr(gov, "pause_reason", lambda config, **kw: None)
    gov.wait_until_clear(CONFIG)  # must return immediately, no sleep


def test_gpu_utilization_none_when_no_gpu_reports(monkeypatch, tmp_path):
    monkeypatch.setattr(gov.shutil, "which", lambda _: None)
    assert gov.gpu_utilization(drm=str(tmp_path)) is None


def test_gpu_utilization_reads_amd_sysfs_and_takes_the_busiest_gpu(monkeypatch, tmp_path):
    monkeypatch.setattr(gov.shutil, "which", lambda _: None)        # no NVIDIA
    for card, pct in (("card0", "3"), ("card1", "87\n")):
        d = tmp_path / card / "device"
        d.mkdir(parents=True)
        (d / "gpu_busy_percent").write_text(pct)
    (tmp_path / "card2" / "device").mkdir(parents=True)              # a card without the file is skipped
    assert gov.gpu_utilization(drm=str(tmp_path)) == 87


def test_game_marker_looks_at_the_program_not_at_arguments():
    from agent.governor import _game_marker

    assert _game_marker(["python3", "/opt/proton-ge/proton", "waitforexitandrun", "game.exe"]) == "proton"
    assert _game_marker(["Z:\\home\\u\\.steam\\steamapps\\common\\Hades\\Hades.exe"]) == "steamapps/common/"
    assert _game_marker(["/usr/bin/wine64-preloader", "C:\\game.exe"]) == "wine64-preloader"
    assert _game_marker(["gamescope", "-W", "1920", "--", "game"]) == "gamescope"
    assert _game_marker(["nvim", "proton-notes.md"]) is None                       # a word in an argument
    assert _game_marker(["bash", "-c", "pgrep heroic proton"]) is None
    assert _game_marker(["/app/bin/heroic", "--type=renderer"]) is None             # launcher window, no game
    assert _game_marker(["/usr/bin/lutris"]) is None
    assert _game_marker([]) is None
