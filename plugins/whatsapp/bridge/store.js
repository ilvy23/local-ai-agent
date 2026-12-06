// SQLite staging store for the WhatsApp bridge.
// Durable buffer between Python polls. Importable/testable with an in-memory DB.
import Database from "./sqlite-compat.js";   // node:sqlite shim (see file) - better-sqlite3 does not load on NixOS
import { nameRowsFromMessage } from "./normalize.js";

export function openStore(path = "./wa-bridge.db") {
  const db = new Database(path);
  db.pragma("journal_mode = WAL");
  db.pragma("foreign_keys = ON");
  initSchema(db);
  return new Store(db);
}

function initSchema(db) {
  db.exec(`
    CREATE TABLE IF NOT EXISTS messages (
      rowid       INTEGER PRIMARY KEY AUTOINCREMENT,
      id          TEXT UNIQUE NOT NULL,
      chat_jid    TEXT NOT NULL,
      sender_jid  TEXT,
      from_me     INTEGER NOT NULL DEFAULT 0,
      timestamp   INTEGER NOT NULL,
      text        TEXT,
      type        TEXT,
      push_name   TEXT
    );
    CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_jid);

    CREATE TABLE IF NOT EXISTS contacts (
      jid       TEXT PRIMARY KEY,
      name      TEXT,
      is_group  INTEGER NOT NULL DEFAULT 0
    );

    CREATE TABLE IF NOT EXISTS chats (
      jid             TEXT PRIMARY KEY,
      name            TEXT,
      is_group        INTEGER NOT NULL DEFAULT 0,
      last_message_at INTEGER
    );

    CREATE TABLE IF NOT EXISTS lid_map (
      lid TEXT PRIMARY KEY,
      pn  TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS meta (
      key   TEXT PRIMARY KEY,
      value TEXT
    );

    -- saved images (media.js); the files live next to the bridge, this only indexes them
    CREATE TABLE IF NOT EXISTS media (
      rowid     INTEGER PRIMARY KEY AUTOINCREMENT,
      msg_id    TEXT UNIQUE NOT NULL,
      chat_jid  TEXT NOT NULL,
      file      TEXT NOT NULL,
      thumb     TEXT NOT NULL,
      mime      TEXT,
      bytes     INTEGER,
      saved_at  INTEGER
    );
  `);

  // Migration: add push_name to pre-existing message tables (the live DB was
  // created before names were captured). SQLite has no ADD COLUMN IF NOT EXISTS.
  const cols = db.prepare(`PRAGMA table_info(messages)`).all();
  if (!cols.some((c) => c.name === "push_name")) {
    db.exec(`ALTER TABLE messages ADD COLUMN push_name TEXT`);
  }
}

class Store {
  constructor(db) {
    this.db = db;

    // INSERT OR IGNORE dedupes by the UNIQUE message id.
    this._insMsg = db.prepare(`
      INSERT OR IGNORE INTO messages (id, chat_jid, sender_jid, from_me, timestamp, text, type, push_name)
      VALUES (@id, @chat_jid, @sender_jid, @from_me, @timestamp, @text, @type, @push_name)
    `);

    this._upsContact = db.prepare(`
      INSERT INTO contacts (jid, name, is_group) VALUES (@jid, @name, @is_group)
      ON CONFLICT(jid) DO UPDATE SET
        name = COALESCE(excluded.name, contacts.name),
        is_group = excluded.is_group
    `);

    this._upsChat = db.prepare(`
      INSERT INTO chats (jid, name, is_group, last_message_at) VALUES (@jid, @name, @is_group, @last_message_at)
      ON CONFLICT(jid) DO UPDATE SET
        name = COALESCE(excluded.name, chats.name),
        is_group = excluded.is_group,
        last_message_at = MAX(COALESCE(excluded.last_message_at, 0), COALESCE(chats.last_message_at, 0))
    `);

    // Name an EXISTING DM chat from a group-participant's pushName without
    // creating a phantom chat for someone you have no DM with.
    this._updChatName = db.prepare(`
      UPDATE chats SET name = @name
      WHERE jid = @jid AND (name IS NULL OR name = '')
    `);

    // @lid <-> phone-JID pairs observed on live message keys. Server-provided,
    // so it's a trustworthy identity link (no heuristics).
    this._insLidMap = db.prepare(`INSERT OR IGNORE INTO lid_map (lid, pn) VALUES (@lid, @pn)`);
    this._selLidName = db.prepare(`SELECT name FROM contacts WHERE jid = ? AND name IS NOT NULL AND name != ''`);

    this._selSince = db.prepare(`
      SELECT rowid, id, chat_jid, sender_jid, from_me, timestamp, text, type
      FROM messages WHERE rowid > ? ORDER BY rowid ASC LIMIT ?
    `);

    this._selContacts = db.prepare(`SELECT jid, name, is_group FROM contacts ORDER BY name`);
    this._selChats = db.prepare(`SELECT jid, name, is_group, last_message_at FROM chats ORDER BY last_message_at DESC`);
    this._selLidMap = db.prepare(`SELECT lid, pn FROM lid_map`);
    this._setMeta = db.prepare(`INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`);
    this._getMeta = db.prepare(`SELECT value FROM meta WHERE key = ?`);
  }

  // rows: array of normalized message rows. Returns number actually inserted (new).
  insertMessages(rows) {
    let inserted = 0;
    const tx = this.db.transaction((batch) => {
      for (const r of batch) {
        if (!r) continue;
        const info = this._insMsg.run({ push_name: null, ...r });
        inserted += info.changes;
        // Keep chat freshness in sync from message flow.
        this._upsChat.run({
          jid: r.chat_jid,
          name: null,
          is_group: r.chat_jid.endsWith("@g.us") ? 1 : 0,
          last_message_at: r.timestamp,
        });
        // Name the sender's contact from pushName (works for group
        // participants too). A real DM gets its chat named; a group-only
        // participant only updates an existing DM chat, never creates one.
        const { contact, chat } = nameRowsFromMessage(r);
        if (contact) this._upsContact.run(contact);
        if (chat) this._upsChat.run(chat);
        else if (contact) this._updChatName.run({ jid: contact.jid, name: contact.name });
        // Live keys carry both sender identities: record the @lid <-> phone pair
        // and carry any known name for the @lid over to the phone contact/DM.
        this._recordLidPair(r);
      }
    });
    tx(rows);
    if (inserted > 0) this.setMeta("last_sync_at", String(Math.floor(Date.now() / 1000)));
    return inserted;
  }

  // From a message row with sender_jid + sender_alt (one @lid, one phone JID),
  // store the pair and name the phone contact / existing DM chat from the best
  // name we have for the @lid identity (this message's pushName or a stored one).
  _recordLidPair(r) {
    if (!r.sender_alt || !r.sender_jid) return;
    const [a, b] = [r.sender_jid, r.sender_alt];
    let lid, pn;
    if (a.endsWith("@lid") && b.endsWith("@s.whatsapp.net")) { lid = a; pn = b; }
    else if (b.endsWith("@lid") && a.endsWith("@s.whatsapp.net")) { lid = b; pn = a; }
    else return; // not a lid/phone pair — ignore
    this._insLidMap.run({ lid, pn });
    const name = r.push_name || this._selLidName.get(lid)?.name || null;
    if (name) {
      this._upsContact.run({ jid: pn, name, is_group: 0 });
      this._updChatName.run({ jid: pn, name }); // name existing DM if any, no phantom
    }
  }

  upsertContacts(rows) {
    const tx = this.db.transaction((batch) => {
      for (const r of batch) if (r) this._upsContact.run(r);
    });
    tx(rows);
  }

  upsertChats(rows) {
    const tx = this.db.transaction((batch) => {
      for (const r of batch) if (r) this._upsChat.run(r);
    });
    tx(rows);
  }

  messagesSince(cursor = 0, limit = 500) {
    const rows = this._selSince.all(cursor | 0, limit | 0);
    const nextCursor = rows.length ? rows[rows.length - 1].rowid : cursor | 0;
    return { messages: rows, next_cursor: nextCursor };
  }

  insertMedia(row) {
    this.db.prepare(`INSERT OR IGNORE INTO media (msg_id, chat_jid, file, thumb, mime, bytes, saved_at)
      VALUES (@msg_id, @chat_jid, @file, @thumb, @mime, @bytes, @saved_at)`).run(row);
  }
  mediaSince(cursor = 0, limit = 200) {
    const rows = this.db.prepare(`SELECT rowid, msg_id, chat_jid, mime, bytes, saved_at FROM media WHERE rowid > ? ORDER BY rowid LIMIT ?`)
      .all(cursor | 0, limit | 0);
    return { media: rows, next_cursor: rows.length ? rows[rows.length - 1].rowid : cursor | 0 };
  }
  mediaFile(msgId, kind) {
    const r = this.db.prepare(`SELECT file, thumb, mime FROM media WHERE msg_id = ?`).get(String(msgId));
    return r ? { path: kind === "thumb" ? r.thumb : r.file, mime: kind === "thumb" ? "image/jpeg" : r.mime || "image/jpeg" } : null;
  }

  contacts() { return this._selContacts.all(); }
  chats() { return this._selChats.all(); }
  lidMap() { return this._selLidMap.all(); }

  // Distinct group JIDs (chats or messages) that still have no name — the
  // retroactive groupMetadata backfill targets these on startup.
  groupsNeedingNames() {
    return this.db.prepare(`
      SELECT jid FROM chats
      WHERE is_group = 1 AND (name IS NULL OR name = '')
      UNION
      SELECT DISTINCT chat_jid AS jid FROM messages
      WHERE chat_jid LIKE '%@g.us'
        AND chat_jid NOT IN (SELECT jid FROM chats WHERE name IS NOT NULL AND name != '')
    `).all().map((r) => r.jid);
  }

  // Retroactively name contacts (and existing DM chats) from pushNames already
  // captured on stored messages — applies the name rules to messages that were
  // inserted before naming existed / before @lid was accepted. Returns count.
  backfillNamesFromMessages() {
    const rows = this.db.prepare(`
      SELECT sender_jid AS jid, push_name AS name FROM (
        SELECT sender_jid, push_name, MAX(timestamp) FROM messages
        WHERE push_name IS NOT NULL AND push_name != '' AND from_me = 0
          AND sender_jid IS NOT NULL AND sender_jid NOT LIKE '%@broadcast'
        GROUP BY sender_jid
      )
    `).all();
    const tx = this.db.transaction((batch) => {
      for (const r of batch) {
        this._upsContact.run({ jid: r.jid, name: r.name, is_group: 0 });
        this._updChatName.run({ jid: r.jid, name: r.name }); // name existing DM if any
      }
      // Propagate @lid names across recorded lid<->phone pairs so DMs keyed by
      // phone JID pick up names learned from group appearances.
      const pairs = this.db.prepare(`
        SELECT m.pn AS jid, c.name AS name FROM lid_map m
        JOIN contacts c ON c.jid = m.lid
        WHERE c.name IS NOT NULL AND c.name != ''
      `).all();
      for (const p of pairs) {
        this._upsContact.run({ jid: p.jid, name: p.name, is_group: 0 });
        this._updChatName.run({ jid: p.jid, name: p.name });
      }
    });
    tx(rows);
    return rows.length;
  }

  // Set a group chat's name (used by the retroactive metadata backfill).
  nameGroup(jid, name) {
    if (!name) return;
    this._upsChat.run({ jid, name, is_group: 1, last_message_at: null });
  }

  counts() {
    return {
      messages: this.db.prepare(`SELECT COUNT(*) c FROM messages`).get().c,
      chats: this.db.prepare(`SELECT COUNT(*) c FROM chats`).get().c,
      contacts: this.db.prepare(`SELECT COUNT(*) c FROM contacts`).get().c,
      images: this.db.prepare(`SELECT COUNT(*) c FROM media`).get().c,
      last_sync_at: this.getMeta("last_sync_at"),
    };
  }

  setMeta(key, value) { this._setMeta.run(key, value); }
  getMeta(key) { const r = this._getMeta.get(key); return r ? r.value : null; }
}
