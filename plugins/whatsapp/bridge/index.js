// wa-bridge main entry: link WhatsApp as a companion device (read-only),
// buffer messages/contacts/chats into a local SQLite staging DB, and serve them
// over a localhost-only, token-guarded HTTP API for the Python side to poll.
//
// SCOPE: read-only. This service NEVER sends WhatsApp messages.
import makeWASocket, {
  useMultiFileAuthState,
  DisconnectReason,
  fetchLatestBaileysVersion,
  downloadMediaMessage,
} from "@whiskeysockets/baileys";
import { dirname, join } from "node:path";
import { saveImage, mediaQueue } from "./media.js";
import qrcode from "qrcode-terminal";
import pino from "pino";

import { openStore } from "./store.js";
import { createServer } from "./api.js";
import { loadOrCreateToken } from "./token.js";
import { normalizeMessage, normalizeContact, normalizeChat, nameRowsFromMessage } from "./normalize.js";
import { repairBrokenSessions } from "./session-repair.js";

const PORT = parseInt(process.env.WA_BRIDGE_PORT || "8765", 10);
const AUTH_DIR = process.env.WA_BRIDGE_AUTH || "./auth";
const DB_PATH = process.env.WA_BRIDGE_DB || "./wa-bridge.db";
const TOKEN_PATH = process.env.WA_BRIDGE_TOKEN_FILE || "./bridge-token.txt";
// Images of 1:1 chats for the vision step of the analysis. Opt-in: whatsapp.download_images in the agent config.
const IMAGES = process.env.WA_DOWNLOAD_IMAGES === "1";
const MEDIA_DIR = process.env.WA_BRIDGE_MEDIA || join(dirname(DB_PATH), "media");

const logger = pino({ level: "silent" });

// libsignal (a baileys dependency, not baileys itself) logs decrypt failures with a raw
// console.error + full stack trace, bypassing the pino `logger` above entirely - so
// `level: "silent"` never silenced it. We don't own that file (node_modules, overwritten on
// every install), so filter the two known lines here instead of patching it. Everything else
// still goes to the real console.error.
const _rawConsoleError = console.error.bind(console);
console.error = (...args) => {
  const first = String(args[0] ?? "");
  if (first.startsWith("Failed to decrypt message with any known session") || first.startsWith("Session error:")) {
    return; // handled below, where we also know *which* chat and can repair the session
  }
  _rawConsoleError(...args);
};

// Connection state shared with the API layer.
const conn = {
  connected: false,
  paired: false,
  sock: null,
  me: null, // own number (digits only), set once paired - lets the Python side find "message yourself"
  meLid: null, // own @lid id (digits only): newer WhatsApp keeps the self-chat under it
};

// jid.device -> repaired-this-process, so a burst of old messages replaying the same
// failure in one history-sync batch doesn't re-delete (harmlessly, but noisily) a session
// file we already just recreated. See session-repair.js for the actual repair logic -
// split out so it's unit-testable without starting the real bridge.
const repairedRecently = new Set();

// Recently sent messages, so Baileys can answer retry receipts. When a linked
// device can't decrypt a send ("Waiting for this message"), it sends a retry
// receipt and Baileys calls getMessage(key) to re-encrypt + re-send the
// original — without this cache the retry is silently dropped and the message
// stays undecryptable forever. Survives socket reconnects (module scope).
// ponytail: in-memory, last 256 sends; persist to the store if the bridge
// ever needs retries to survive a process restart.
const sentCache = new Map(); // message id -> proto message content
function cacheSent(id, message) {
  if (!id || !message) return;
  sentCache.set(id, message);
  if (sentCache.size > 256) sentCache.delete(sentCache.keys().next().value);
}

function log(...args) {
  console.log(`[wa-bridge ${new Date().toISOString()}]`, ...args);
}

async function main() {
  const store = openStore(DB_PATH);
  const token = loadOrCreateToken(TOKEN_PATH);

  const api = createServer({
    store,
    token,
    state: {
      getConnected: () => conn.connected,
      getPaired: () => conn.paired,
      getMe: () => conn.me,
      // a fresh link often has no lid on sock.user yet, but the login state carries it: read it at every call
      getMeLid: () => conn.meLid || ((conn.sock?.authState?.creds?.me?.lid || "").split(":")[0].split("@")[0] || null),
      getConnectedAt: () => conn.connectedAt || null,
      getLastEventAt: () => (conn.lastEventAt ? Math.floor(conn.lastEventAt / 1000) : null),
      // Send a text — HARD allowlist here in the bridge (defense in depth): even
      // a bug on the Python side can never message anyone but the allowed JIDs.
      // Set WA_ALLOWED_SEND to a comma-separated JID list to enable sending.
      sendText: async (jid, text) => {
        // MASTER SWITCH: this installation never sends. Only an explicit WA_SENDING_ENABLED=1 in the bridge's
        // own environment (never set by default) lifts it - and the allowlist below still applies after that.
        if (process.env.WA_SENDING_ENABLED !== "1") {
          log(`send BLOCKED - sending is disabled in this installation (${jid})`);
          return { ok: false, error: "sending is disabled" };
        }
        // Allowlist from env WA_ALLOWED_SEND and/or a file (allowed-send.txt, one
        // JID per line) read fresh each send — so it's live-editable and survives
        // env-propagation quirks in detached processes.
        const fs = await import("node:fs");
        let allow = (process.env.WA_ALLOWED_SEND || "")
          .split(",").map((s) => s.trim()).filter(Boolean);
        try {
          allow = allow.concat(
            fs.readFileSync(new URL("./allowed-send.txt", import.meta.url), "utf8")
              .split(/\s+/).map((s) => s.trim()).filter(Boolean));
        } catch { /* no file = env-only */ }
        if (!allow.includes(jid)) {
          log(`send BLOCKED — ${jid} not in WA_ALLOWED_SEND`);
          return { ok: false, error: "recipient not allowed" };
        }
        // Gate on the connection being fully open — sock exists before "open",
        // and sending pre-open produces messages other devices can't decrypt.
        if (!conn.sock || !conn.connected) return { ok: false, error: "not connected" };
        const sent = await conn.sock.sendMessage(jid, { text: String(text) });
        cacheSent(sent?.key?.id, sent?.message);
        log(`sent to ${jid} (id=${sent?.key?.id}): ${String(text).slice(0, 40)}`);
        return { ok: true, id: sent?.key?.id };
      },
      requestBackfill: (days) => {
        // Baileys pushes history on link (messaging-history.set). There is no
        // reliable deep on-demand fetch across chats in this version, so /backfill
        // is honest: it only records the requested window; /messages exposure is
        // already governed by what WhatsApp delivered. See README.
        log(`backfill requested (days=${days ?? "all-available"}); depth is limited to what WhatsApp pushed on link`);
        return { note: "backfill depth is whatever WhatsApp delivered on link; days filters exposure only" };
      },
    },
  });
  await api.listen(PORT);
  log(`HTTP API listening on http://127.0.0.1:${PORT} (token required; see ${TOKEN_PATH})`);

  await startSocket(store);

  const shutdown = async () => {
    log("shutting down");
    try { await api.close(); } catch { /* ignore */ }
    process.exit(0);
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

async function startSocket(store) {
  const { state, saveCreds } = await useMultiFileAuthState(AUTH_DIR);
  conn.paired = !!state.creds?.registered;

  const { version } = await fetchLatestBaileysVersion();
  const sock = makeWASocket({
    version,
    auth: state,
    logger,
    printQRInTerminal: false, // we render QR manually below
    markOnlineOnConnect: false, // stay passive/read-only; don't hijack presence
    syncFullHistory: true, // ask WhatsApp to push history on link
    // Serve retry receipts for our own sends — THE fix for messages showing
    // "Waiting for this message" on other devices (default returns undefined,
    // which silently drops the re-send request).
    getMessage: async (key) => sentCache.get(key?.id),
  });
  conn.sock = sock;
  const images = IMAGES ? mediaQueue(
    async (raw) => saveImage(raw, MEDIA_DIR, {
      download: (m) => downloadMediaMessage(m, "buffer", {}, { logger, reuploadRequest: sock.updateMediaMessage }),
      sharp: (await import("sharp")).default,
    }),
    (row) => store.insertMedia(row), log) : null;

  sock.ev.on("creds.update", saveCreds);

  sock.ev.on("connection.update", (update) => {
    const { connection, lastDisconnect, qr } = update;

    if (qr) {
      log("QR ready — scan with WhatsApp > Linked Devices");
      qrcode.generate(qr, { small: true });
    }

    if (connection === "open") {
      conn.connected = true;
      conn.connectedAt = Math.floor(Date.now() / 1000);
      conn.paired = true;
      const me = sock.user?.id ? sock.user.id.split(":")[0].split("@")[0] : "unknown";
      conn.me = me;
      conn.meLid = sock.user?.lid ? sock.user.lid.split(":")[0].split("@")[0] : null;
      log(`connected; paired as ${me}`);
      // Name contacts from pushNames already stored (incl. @lid group members).
      const named = store.backfillNamesFromMessages();
      if (named) log(`contact-name backfill: ${named} contact(s) named from stored pushNames`);
      // Retroactively name already-synced groups whose subject we never captured.
      backfillGroupNames(store, sock).catch((e) => log("group-name backfill error:", e.message));
    }

    if (connection === "close") {
      conn.connected = false;
      const statusCode = lastDisconnect?.error?.output?.statusCode;
      const loggedOut = statusCode === DisconnectReason.loggedOut;
      if (loggedOut) {
        log("logged out — re-pairing required; not reconnecting");
        conn.paired = false;
      } else {
        log(`connection closed (code=${statusCode}); reconnecting`);
        startSocket(store).catch((e) => log("reconnect failed:", e.message));
      }
    }
  });

  // Live messages.
  sock.ev.on("messages.upsert", ({ messages }) => {
    repairBrokenSessions(messages, AUTH_DIR, { log, seen: repairedRecently });
    const rows = (messages || []).map(normalizeMessage).filter(Boolean);
    // counts only (never content): shows whether WhatsApp delivers at all, and how much is dropped as undecryptable/protocol
    const stubs = (messages || []).filter((m) => m?.messageStubType && !m.message).length;
    conn.lastEventAt = Date.now();
    log(`events: ${(messages || []).length} received, ${stubs} undecryptable, ${rows.length} kept`);
    if (images) images.push(messages || []);
    if (rows.length) {
      const n = store.insertMessages(rows);
      if (n) log(`${n} new message(s)`);
      // Name the sender from THIS message's pushName immediately, instead of
      // only at the next reconnect's retroactive backfillNamesFromMessages().
      // The bridge stays connected for long stretches once paired, so
      // reconnect-only naming meant most contacts never got named at all
      // during normal operation - nameRowsFromMessage already existed for
      // exactly this, it just wasn't wired into the live path.
      for (const row of rows) {
        const { contact, chat } = nameRowsFromMessage(row);
        if (contact) store.upsertContacts([contact]);
        if (chat) store.upsertChats([chat]);
      }
    }
  });

  // Delivery/read acks for our own sends — visibility for send reliability.
  sock.ev.on("messages.update", (updates) => {
    for (const u of updates || []) {
      if (u.key?.fromMe && u.update?.status != null) {
        log(`sent msg ${u.key.id} status=${u.update.status}`); // 2=server ack, 3=delivered, 4=read
      }
    }
  });

  // Backfill on initial sync.
  sock.ev.on("messaging-history.set", ({ messages, contacts, chats }) => {
    if (contacts?.length) store.upsertContacts(contacts.map(normalizeContact).filter(Boolean));
    if (chats?.length) store.upsertChats(chats.map(normalizeChat).filter(Boolean));
    conn.lastEventAt = Date.now();
    if (messages?.length) {
      const rows = messages.map(normalizeMessage).filter(Boolean);
      if (images) images.push(messages);
      const n = store.insertMessages(rows);
      log(`history sync: +${n} message(s), ${chats?.length || 0} chat(s), ${contacts?.length || 0} contact(s)`);
    }
  });

  // A named DM contact should also name its 1:1 chat (chats.name is what the
  // Python side surfaces). Groups are named via subject, not here.
  const dmChatRows = (rows) =>
    rows.filter((r) => r && r.name && !r.is_group && r.jid.endsWith("@s.whatsapp.net"))
      .map((r) => ({ jid: r.jid, name: r.name, is_group: 0, last_message_at: null }));

  sock.ev.on("contacts.upsert", (contacts) => {
    const rows = (contacts || []).map(normalizeContact).filter(Boolean);
    store.upsertContacts(rows);
    store.upsertChats(dmChatRows(rows));
  });
  sock.ev.on("contacts.set", ({ contacts }) => {
    const rows = (contacts || []).map(normalizeContact).filter(Boolean);
    store.upsertContacts(rows);
    store.upsertChats(dmChatRows(rows));
  });
  sock.ev.on("chats.upsert", (chats) => {
    store.upsertChats((chats || []).map(normalizeChat).filter(Boolean));
  });
  sock.ev.on("chats.set", ({ chats }) => {
    store.upsertChats((chats || []).map(normalizeChat).filter(Boolean));
  });
}

// Read-only: fetch group subjects via groupMetadata for groups that still have
// no name, and UPSERT them. Rate-limited and per-group try/catch so a group the
// user has left (which throws) is skipped without aborting the loop. Logs counts
// only — never group names — to keep stdout free of chat metadata.
async function backfillGroupNames(store, sock) {
  const jids = store.groupsNeedingNames();
  if (!jids.length) return;
  log(`group-name backfill: ${jids.length} group(s) to resolve`);
  // A metadata query sent the instant the socket reports "open" tends to fail for every
  // group at once (seen live: 0 named, N skipped, no distinguishable reason) - the
  // connection isn't settled enough yet to answer IQ queries. A short wait before the
  // first query fixes that in practice; the per-call errors are now logged too; so if this
  // wait isn't the whole story, the next run's log says exactly why instead of just a count.
  await new Promise((r) => setTimeout(r, 2000));
  let named = 0;
  let skipped = 0;
  for (const jid of jids) {
    try {
      const meta = await sock.groupMetadata(jid); // read-only metadata fetch
      const subject = meta?.subject?.trim();
      if (subject) {
        store.nameGroup(jid, subject);
        named++;
      } else {
        log(`group-name backfill: ${jid} has no subject yet`);
        skipped++;
      }
    } catch (e) {
      // Left/deleted group or transient error — skip it, keep going.
      log(`group-name backfill: ${jid} failed: ${e.message}`);
      skipped++;
    }
    await new Promise((r) => setTimeout(r, 300)); // rate-limit
  }
  log(`group-name backfill done: ${named} named, ${skipped} skipped`);
}

main().catch((e) => {
  log("fatal:", e.message);
  process.exit(1);
});
