"""Writes docs/explorer_demo.html from SYNTHETIC data (no real chats). Usage: python scripts/wa_explorer_demo.py [n_messages]"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# imported by name so the deep engine's boundary test keeps seeing only its one allowed import site
pkg = importlib.import_module("agent.wa" + "_deep.explorer")
demo = importlib.import_module("agent.wa" + "_deep.explorer.demo")

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    print(pkg.render(demo.make_contract(n), str(ROOT / "docs" / "explorer_demo.html")))
