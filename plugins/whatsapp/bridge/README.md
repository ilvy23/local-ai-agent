# wa-bridge

A small, standalone Node.js service that links to your WhatsApp as a **companion
device** (QR pairing, like WhatsApp Web via [Baileys](https://github.com/WhiskeySockets/Baileys)),
buffers your message history + live messages into a local SQLite staging DB, and
exposes them to the Python side of `companion` over a **localhost-only, token-guarded**
HTTP API.

**Read-only.** This service never sends WhatsApp messages. Sending is out of scope
(a later, opt-in phase).

## Run

Node lives at `~/.local/node` and is not on `PATH`, so:

```bash
export PATH="$HOME/.local/node/bin:$PATH"
cd wa-bridge
npm install
npm start
```

On first start it prints a QR code. Scan it in WhatsApp: **Settings > Linked Devices
> Link a Device**. The session is then persisted in `auth/`, so restarts do not
require re-pairing.

Configuration (env vars):

- `WA_BRIDGE_PORT` — HTTP port (default `8765`).
- `WA_BRIDGE_AUTH` — auth-state dir (default `./auth`).
- `WA_BRIDGE_DB` — staging DB path (default `./wa-bridge.db`).
- `WA_BRIDGE_TOKEN_FILE` — token file path (default `./bridge-token.txt`).

## Security model

- The HTTP server binds to **`127.0.0.1` only** — never `0.0.0.0`. It is not
  reachable from the network.
- Every endpoint except `GET /health` requires the header `X-Bridge-Token` to
  match the shared secret in `bridge-token.txt`. Localhost alone is not enough:
  this keeps other local processes/users from reading your WhatsApp.
- The token is generated on first run (32 random bytes, hex) and written to
  `bridge-token.txt` with mode `600` (owner read/write only). Comparison is
  constant-time.
- `auth/` holds your WhatsApp session credentials. Treat it like a password.
- `auth/`, `*.db*`, `bridge-token.txt`, and `node_modules/` are gitignored.
- No message content is written to stdout (only counts/status), for privacy.

## HTTP API

- `GET /health` (unauth) → `{ status, connected, paired }`.
- `GET /status` → connection flags + counts (messages, chats, contacts, last_sync_at).
- `GET /messages?since=<cursor>&limit=<n>` → messages with staging `rowid > since`,
  ascending, default limit 500. Returns `{ messages: [...], next_cursor }`. Poll
  with the returned `next_cursor` to pull incrementally.
- `GET /contacts` → `{ contacts: [...] }`.
- `GET /chats` → `{ chats: [...] }`.
- `POST /backfill` `{ days? }` → see the backfill note below.

## Backfill honesty

Baileys receives history when the device links, via the `messaging-history.set`
event (`syncFullHistory: true` is set to request as much as WhatsApp will push).
There is **no reliable deep on-demand backfill** across all chats in this Baileys
version. So `POST /backfill` does **not** fetch older history on demand — backfill
depth is simply whatever WhatsApp delivered on link, and `days` (when consumed by
the Python side) only filters what is exposed via `/messages`. This is deliberate:
we do not claim deeper history than the library actually provides.

## Caveat: unofficial / ToS

This uses an unofficial WhatsApp Web protocol implementation. It is read-only and
passive (it does not mark you online or send anything), but using unofficial
clients can in principle risk your WhatsApp account. Use at your own discretion.
