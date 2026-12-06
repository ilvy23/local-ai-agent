// Pure message/contact/chat normalization from raw Baileys objects.
// No socket, no DB — importable and testable in isolation.

// Extract the best-effort text + a type label from a raw Baileys message content object.
// Media messages get a placeholder + any caption. Protocol/reaction messages return null (ignored).
function extractTextAndType(message) {
  if (!message) return null;

  // Unwrap common wrappers.
  if (message.ephemeralMessage) return extractTextAndType(message.ephemeralMessage.message);
  if (message.viewOnceMessage) return extractTextAndType(message.viewOnceMessage.message);
  if (message.viewOnceMessageV2) return extractTextAndType(message.viewOnceMessageV2.message);
  if (message.viewOnceMessageV2Extension) return extractTextAndType(message.viewOnceMessageV2Extension.message);
  if (message.documentWithCaptionMessage) return extractTextAndType(message.documentWithCaptionMessage.message);

  if (typeof message.conversation === "string") {
    return { text: message.conversation, type: "text" };
  }
  if (message.extendedTextMessage) {
    return { text: message.extendedTextMessage.text || "", type: "text" };
  }
  if (message.imageMessage) {
    return { text: joinCaption("[image]", message.imageMessage.caption), type: "image" };
  }
  if (message.videoMessage) {
    return { text: joinCaption("[video]", message.videoMessage.caption), type: "video" };
  }
  if (message.audioMessage) {
    return { text: "[audio]", type: "audio" };
  }
  if (message.documentMessage) {
    return { text: joinCaption("[document]", message.documentMessage.caption), type: "document" };
  }
  if (message.stickerMessage) {
    return { text: "[sticker]", type: "sticker" };
  }
  if (message.contactMessage || message.contactsArrayMessage) {
    return { text: "[contact]", type: "contact" };
  }
  if (message.locationMessage || message.liveLocationMessage) {
    return { text: "[location]", type: "location" };
  }

  // protocolMessage, reactionMessage, senderKeyDistributionMessage, pollUpdate, etc. -> ignore.
  return null;
}

function joinCaption(placeholder, caption) {
  const c = (caption || "").trim();
  return c ? `${placeholder} ${c}` : placeholder;
}

// Normalize a raw Baileys WAMessage into a staging row, or null if it should be ignored.
export function normalizeMessage(raw) {
  if (!raw || !raw.key || !raw.key.id) return null;

  const extracted = extractTextAndType(raw.message);
  if (!extracted) return null; // protocol/reaction/empty -> ignore

  const chatJid = raw.key.remoteJid;
  if (!chatJid) return null;

  const isGroup = chatJid.endsWith("@g.us");
  const fromMe = raw.key.fromMe ? 1 : 0;

  // In groups the real sender is key.participant; in DMs sender == chat.
  let senderJid;
  if (fromMe) {
    senderJid = null; // "me"
  } else if (isGroup) {
    senderJid = raw.key.participant || null;
  } else {
    senderJid = chatJid;
  }

  // Live stanzas carry BOTH identities of the sender (Baileys decode-wa-message:
  // participant_pn/participant_lid attrs in groups, sender_pn/sender_lid in DMs).
  // That alt JID is the only reliable @lid <-> phone mapping in v6.7.23; history-sync
  // protobuf keys don't carry it, so it accrues from live traffic only.
  let senderAlt = null;
  if (senderJid) {
    const alt = isGroup
      ? (raw.key.participantPn || raw.key.participantLid)
      : (raw.key.senderPn || raw.key.senderLid);
    if (typeof alt === "string" && alt && alt !== senderJid) senderAlt = alt;
  }

  const ts = toUnixSeconds(raw.messageTimestamp);

  // pushName is the sender's WhatsApp display name; only meaningful for
  // messages we received (not our own), and it names the *sender*.
  const pushName = (!fromMe && typeof raw.pushName === "string" && raw.pushName.trim())
    ? raw.pushName.trim()
    : null;

  return {
    id: raw.key.id,
    chat_jid: chatJid,
    sender_jid: senderJid,
    sender_alt: senderAlt,
    from_me: fromMe,
    timestamp: ts,
    text: extracted.text,
    type: extracted.type,
    push_name: pushName,
  };
}

// Derive a contact (+ maybe chat) name row from a message's sender pushName.
// The sender is a person JID whether the message came from a 1:1 DM or from a
// group (in a group, sender_jid = the participant). So a person who posts in a
// group gets their contact named too — that's how DM contacts pick up names
// without ever messaging you directly (Task 16). Returns { contact, chat }:
//   - contact: always set when we have a name (group participant or DM peer).
//   - chat: set ONLY for a real 1:1 DM (sender == chat), so we never fabricate
//     a phantom DM chat for a group-only participant. A real DM that already
//     exists is named separately (store: update-if-exists).
// Groups themselves are named via groupMetadata/subject, not here.
export function nameRowsFromMessage(row) {
  const empty = { contact: null, chat: null };
  if (!row || !row.push_name || row.from_me) return empty;
  const jid = row.sender_jid;
  // Accept both @s.whatsapp.net and @lid: WhatsApp now identifies group
  // participants by @lid JIDs, and that's where their pushName lives. Skip
  // only broadcast/status pseudo-JIDs.
  if (!jid || jid.endsWith("@broadcast") || jid === "status@broadcast") return empty;
  const isDM = row.chat_jid === jid;
  return {
    contact: { jid, name: row.push_name, is_group: 0 },
    chat: isDM ? { jid, name: row.push_name, is_group: 0, last_message_at: null } : null,
  };
}

function toUnixSeconds(t) {
  if (t == null) return Math.floor(Date.now() / 1000);
  // Baileys may hand back a number or a Long ({ low, high, ... } with toNumber()).
  if (typeof t === "number") return t;
  if (typeof t.toNumber === "function") return t.toNumber();
  const n = Number(t);
  return Number.isFinite(n) ? n : Math.floor(Date.now() / 1000);
}

// Normalize a raw Baileys contact.
export function normalizeContact(raw) {
  if (!raw || !raw.id) return null;
  const isGroup = raw.id.endsWith("@g.us") ? 1 : 0;
  const name = raw.name || raw.verifiedName || raw.notify || raw.pushName || null;
  return { jid: raw.id, name, is_group: isGroup };
}

// Normalize a raw Baileys chat.
export function normalizeChat(raw) {
  if (!raw || !raw.id) return null;
  const isGroup = raw.id.endsWith("@g.us") ? 1 : 0;
  const name = raw.name || raw.subject || null;
  const lastAt = raw.conversationTimestamp != null ? toUnixSeconds(raw.conversationTimestamp) : null;
  return { jid: raw.id, name, is_group: isGroup, last_message_at: lastAt };
}
