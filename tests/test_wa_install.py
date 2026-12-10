"""`wa install` unpacks only plugins/whatsapp from the project archive and never touches the bridge's login or data."""
from __future__ import annotations

import io
import tarfile

import pytest

from agent.wa_public import install_plugin


def _archive(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name); info.size = len(data); tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


ARCHIVE = _archive({"local-ai-agent-main/plugins/whatsapp/__init__.py": b"x = 1", "local-ai-agent-main/plugins/whatsapp/bridge/index.js": b"js",
                    "local-ai-agent-main/plugins/whatsapp/tests/test_x.py": b"t", "local-ai-agent-main/agent/main.py": b"core"})


def test_fresh_install_writes_only_the_plugin(tmp_path):
    dest = tmp_path / "whatsapp"
    assert install_plugin(dest, ARCHIVE) == 2
    assert (dest / "__init__.py").read_bytes() == b"x = 1" and (dest / "bridge" / "index.js").exists()
    assert not (dest / "tests").exists() and not (tmp_path / "agent").exists()


def test_update_needs_the_flag_and_keeps_login_and_data(tmp_path):
    dest = tmp_path / "whatsapp"
    install_plugin(dest, ARCHIVE)
    (dest / "bridge" / "auth").mkdir(); (dest / "bridge" / "auth" / "creds.json").write_text("secret")
    (dest / "bridge" / "wa-bridge.db").write_text("db")
    with pytest.raises(FileExistsError):
        install_plugin(dest, ARCHIVE)
    install_plugin(dest, ARCHIVE, force=True)
    assert (dest / "bridge" / "auth" / "creds.json").read_text() == "secret" and (dest / "bridge" / "wa-bridge.db").read_text() == "db"


def test_an_archive_without_the_plugin_or_with_escaping_paths_is_refused(tmp_path):
    with pytest.raises(ValueError):
        install_plugin(tmp_path / "w", _archive({"x/agent/main.py": b"core"}))
    evil = _archive({"x/plugins/whatsapp/../../../evil.py": b"boom", "x/plugins/whatsapp/__init__.py": b"ok"})
    with pytest.raises(Exception):
        install_plugin(tmp_path / "w2", evil)
    assert not (tmp_path / "evil.py").exists()


def test_reset_link_renames_never_deletes(tmp_path):
    from agent.wa_public import reset_link

    assert reset_link(tmp_path) is None
    (tmp_path / "auth").mkdir(); (tmp_path / "auth" / "creds.json").write_text("keep")
    moved = reset_link(tmp_path, now=1_800_000_000)
    assert not (tmp_path / "auth").exists() and (moved / "creds.json").read_text() == "keep" and moved.name.startswith("auth.unlinked-")


def test_silent_link_hint_only_when_connected_long_and_nothing_arrived():
    from agent.wa_public import silent_link_hint

    t = 1_800_000_000
    assert silent_link_hint({"connected": True, "connected_at": t - 3600, "last_event_at": None}, t)
    assert not silent_link_hint({"connected": True, "connected_at": t - 3600, "last_event_at": t - 60}, t)
    assert not silent_link_hint({"connected": True, "connected_at": t - 600, "last_event_at": None}, t)
    assert not silent_link_hint({"connected": False, "connected_at": None}, t)
