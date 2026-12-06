// Images of 1:1 chats, saved next to the bridge so the analysis can let a vision model look at them.
// Off unless WA_DOWNLOAD_IMAGES=1. Never: view-once images, stickers, groups, broadcasts, newsletters.
import { createHash } from "node:crypto";
import { mkdirSync, writeFileSync, chmodSync } from "node:fs";
import { join } from "node:path";

export const MAX_IMAGE_BYTES = 15 * 1024 * 1024;
const THUMB_PX = 360;

// Which image to save from a raw Baileys message: { image } or { skip: reason }. Pure, testable.
export function imageOf(raw) {
  const jid = raw?.key?.remoteJid || "";
  if (!jid.endsWith("@s.whatsapp.net") && !jid.endsWith("@lid")) return { skip: "not a 1:1 chat" };
  let m = raw?.message;
  if (m?.ephemeralMessage) m = m.ephemeralMessage.message;
  if (m?.viewOnceMessage || m?.viewOnceMessageV2 || m?.viewOnceMessageV2Extension) return { skip: "view-once" };
  const image = m?.imageMessage;
  if (!image) return { skip: "no image" };
  if (image.viewOnce) return { skip: "view-once" };
  const size = Number(image.fileLength || 0);
  if (size > MAX_IMAGE_BYTES) return { skip: `too big (${size} bytes)` };
  return { image };
}

// The file stem never contains the message id itself (ids are not secret, but names in a folder listing should say nothing).
export const stemOf = (id) => createHash("sha256").update(String(id)).digest("hex").slice(0, 24);

// Download, write <dir>/<stem>.jpg (as sent) and <stem>.thumb.jpg (small, for the report). Returns a staging row.
export async function saveImage(raw, dir, { download, sharp, now = () => Math.floor(Date.now() / 1000) }) {
  const pick = imageOf(raw);
  if (pick.skip) return null;
  const buf = await download(raw);
  if (!buf || !buf.length || buf.length > MAX_IMAGE_BYTES) throw new Error(`unusable download (${buf ? buf.length : 0} bytes)`);
  mkdirSync(dir, { recursive: true, mode: 0o700 });
  const stem = stemOf(raw.key.id), file = join(dir, `${stem}.jpg`), thumb = join(dir, `${stem}.thumb.jpg`);
  writeFileSync(file, buf, { mode: 0o600 });
  const small = await sharp(buf).rotate().resize(THUMB_PX, THUMB_PX, { fit: "inside", withoutEnlargement: true }).jpeg({ quality: 72 }).toBuffer();
  writeFileSync(thumb, small, { mode: 0o600 });
  for (const p of [file, thumb]) chmodSync(p, 0o600);
  return { msg_id: raw.key.id, chat_jid: raw.key.remoteJid, file, thumb, mime: pick.image.mimetype || "image/jpeg", bytes: buf.length, saved_at: now() };
}

// One download at a time, so a history sync with hundreds of images never floods WhatsApp's media servers.
export function mediaQueue(save, onRow, log = () => {}) {
  const pending = [];
  let busy = false;
  const pump = async () => {
    if (busy) return;
    busy = true;
    while (pending.length) {
      const raw = pending.shift();
      try {
        const row = await save(raw);
        if (row) onRow(row);
      } catch (e) {
        log(`image ${raw?.key?.id} not saved: ${e.message}`);
      }
    }
    busy = false;
  };
  return { push(raws) { for (const r of raws) if (!imageOf(r).skip) pending.push(r); pump(); }, get size() { return pending.length; } };
}
