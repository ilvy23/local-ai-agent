# Changelog

## 1.0.0 - 2026-12-06

First stable release.

**Agent**
- Terminal chat with memory, a coding agent that plans, edits with exact patches, runs and verifies, and web research
  with sources. Everything runs against a local Ollama.
- Install scripts for Linux, macOS, Windows and Termux, tested on fresh Ubuntu 24.04 and 26.04, Debian 13, Fedora 45,
  Arch and Windows 11. A broken Ollama download is reported and retried; `OLLAMA_HOST` is honoured.
- Safety: a shell-command risk classifier (shell `-c` payloads, power-state changes, disk and account tools, force
  pushes), approval prompts, writes under `.git` never auto-approved.

**WhatsApp (optional plugin)**
- Local sync and search, reply drafts in your own voice per contact, today's plans from your notes to yourself,
  shadow days, auto-reply with guard rails (sending off by default, never re-sends a message that may have gone out).
- `wa analyze`: themes, open threads and the dynamics between two people over time, with verified quotes.
- Chat explorer: one self-contained HTML file with a graph, a timeline, a Dynamics tab, a command palette (Ctrl+K)
  and one query language; smooth playback also on large chats.
- Optional photos: saved for 1:1 chats (never view-once), described by a local vision model with `wa see`.
- `nightage wa install` sets the plugin up in one step; `wa pair --reset` re-links a phone, and `wa status` warns when
  a link stays connected but receives nothing.
- Reply drafts read today's plans as a timeline (busy at and shortly after each plan, a hedged yes otherwise), say
  plans the way people text, and no longer bring up old topics from the chat history.

**Fixed**
- `nightage code "task"` from a script, cron or CI (closed input) stopped before the first step; it now runs the task
  and exits with its result.
- `nightage doctor` on a fresh install reported a missing placeholder chat model although an installed one was used.
- A one-shot `nightage code` run no longer waits 10 minutes for an approval nobody can give (closed input: denied at
  once), and the command passed with `--test` verifies without asking again.
- A model server error now shows the server's own reason instead of a bare "500 Internal Server Error".
- With a second (Vulkan) Ollama server, a model that server cannot load moves to the default server after the first
  failure instead of failing every call.
- `nightage research` with every search engine blocked reported "no evidence found" and counted the question as
  answered; it now says the search failed, why, and how to add another engine.

**Added**
- `nightage --version` / `-V`.

**Changed**
- The public edition is terminal-only; the browser GUI is not part of it.
- All user-facing text is English; German chats are still understood.
