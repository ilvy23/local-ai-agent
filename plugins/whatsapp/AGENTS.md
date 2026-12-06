# Private WhatsApp plugin for Nightage - notes for coding agents

Python modules (`autoreply.py`, `responder.py`, `vibe.py`, `persona*.py`, `summarize.py`, ...) plus a Node.js Baileys
bridge in `bridge/`. Loaded by `~/Documents/AI-Projects/companion-public` (`agent wa ...`). Own local git repo.

## Hard rules
- NEVER read real chat data: `bridge/*.db`, the agent's `data/*.db`, reports in `~/.config/agent/reports/`. Never print
  message contents. Use invented fixtures only.
- NEVER cause a real message to be sent. In tests use a fake bridge object; never set `AGENT_WA_ALLOW_SEND=1` or
  `WA_SENDING_ENABLED=1`, never start `wa-bridge.service`, never call the real `BridgeClient.send`.
- `bridge/auth*/`, `bridge/bridge-token.txt`, `bridge/allowed-send.txt` are credentials/state: never open, print, move
  or commit them (they are git-ignored).
- Commit locally only, never push, no co-author lines.

## Auto-reply model
- Modes: `off`, `draft` (status 'draft', never sent), `shadow` (test day: drafts like auto, rows 'shadow' ->
  'shadow_sent', bridge never called), `auto` (real sends).
- Safety that must stay: halt file, first-run cursor baseline, `max_age_s`, `stale_after_s`, at-most-once
  ('sending' committed before the bridge call), group/broadcast guard, rate limits, sensitive gate -> 'held'.

## Tests
`cd ~/Documents/AI-Projects/companion-public && .venv/bin/python -m pytest -q ~/.config/agent/plugins/whatsapp/tests tests/ -k "wa_"`
