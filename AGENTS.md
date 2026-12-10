# Nightage (companion-public) - notes for coding agents

Fully local AI agent (Python 3.11+, Typer CLI `agent`, web UI, plugins). The installed `agent` command is an editable
install of THIS repo, so changes are live immediately - keep the working tree runnable.

## Layout
- `agent/` - the package: `main.py` (CLI entry), `llm.py` (Ollama client; per-model routing to the dual-GPU Vulkan
  server :11436, CPU/GPU decisions), `config.py`/`configio.py` (config.yaml), `coding/` + `codeagent/` (coding agent),
  `doctor/`, `memory/`, `night/`, `web/` (FastAPI routes + static JS), `wa_public.py`/`wa_private.py`/`wa_shared.py`
  (WhatsApp CLI; the real logic lives in the private plugin `~/.config/agent/plugins/whatsapp`, its own git repo).
- `tests/` - pytest, ~4900 tests, all offline (fake LLMs, in-memory sqlite). `scripts/` - one-off tools and e2e dry runs.
- `HANDOFF.md` - long design history (private checkout only, not exported). `config.yaml` is the user's live config (git-ignored) - never commit it.

## Commands
- Tests: `.venv/bin/python -m pytest -q` (whole suite) or `-k <name>` / a file path for a quick run. Run the tests of
  what you touched before you finish; run the whole suite before a commit that touches shared code (`llm.py`, `config.py`).
- Integration tests that hit a real Ollama are marked `integration` and excluded by default - do not enable them while
  the user is gaming (the GPUs are shared).

## Rules
- Commit locally only. NEVER `git push`. No `Co-Authored-By` / "Generated with" lines in commits.
- This repo is published as open source. Never add personal data, real chat content, tokens or paths with secrets.
- WhatsApp: never read real chat data (`data/*.db`, the plugin's `*.db`). Tests and dry runs use invented messages only.
  Nothing may ever be sent to a real contact from a test: sending needs `AGENT_WA_ALLOW_SEND=1` AND the bridge's
  `WA_SENDING_ENABLED=1` - never set either in tests. `scripts/wa_autoreply_e2e.py` / `wa_shadow_e2e.py` show how to
  test with a fake bridge.
- Keep the existing style: small functions, comments only for the why, German user-facing text where the surrounding
  code is German.
- Models: generating models run on the Vulkan server (:11436); `qwen4:35b-a3b-ud-q3` is loaded with 256k context -
  never pass a different `num_ctx` for it (forces a ~20 s reload); `llm_util.num_ctx` reuses the loaded size.
