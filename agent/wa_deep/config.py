"""Defaults for the deep engine. Overridable by an optional `whatsapp.deep:` block in the private config.yaml;
deliberately NOT part of wa_shared._WA_DEFAULTS (that file is public)."""
from __future__ import annotations

import copy

DEFAULTS: dict = {
    "model": "qwen3.8:27b-text",
    "think": "medium",
    "temperature": 0.2,
    "num_ctx": 131072,
    "fit_margin": 0.92,
    "output_reserve": 14000,
    "overlap_pct": 8,
    "overlap_min_msgs": 120,
    "context_before": 6,
    "context_after": 6,
    "fuzzy_min": 0.80,
    "embed_model": "bge-m3",
    "report_dir": "~/.local/share/agent/wa-reports",
    "confirm_each_run": True,
    "quote_mode": "anchors",
    "counter_check": True,
    "signals": {"emotion_model": "", "lexicon_lang": "de+en", "window_days": 14},
    "research": {"enabled": False, "max_per_run": 40},
}


def _merge(base: dict, over: dict) -> dict:
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load(config: dict | None = None) -> dict:
    """Defaults merged with config['whatsapp']['deep'] (if any). Always a fresh deep copy."""
    over = ((config or {}).get("whatsapp") or {}).get("deep") or {}
    return _merge(copy.deepcopy(DEFAULTS), over)
