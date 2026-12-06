// Self-heal a stale 1:1 Signal session instead of leaving it permanently undecryptable.
// Split out of index.js so it can be unit-tested without starting the real bridge (main()
// in index.js runs unconditionally on import).
import { proto, jidDecode } from "@whiskeysockets/baileys";
import fs from "fs";
import path from "path";

/** True for a stub-message whose text says the Signal session itself is broken
 * (vs. e.g. a plain "message not found" stub, which a session delete can't fix). */
export function isBrokenSessionStub(m) {
  if (m?.messageStubType !== proto.WebMessageInfo.StubType.CIPHERTEXT) return false;
  const reason = (m.messageStubParameters || []).join(" ");
  return /Bad MAC|No matching sessions|No session/i.test(reason);
}

/** Delete the session file(s) for every contact whose session just failed to decrypt, so
 * useMultiFileAuthState recreates them from a fresh PreKey handshake on their next message -
 * the same recovery a full re-link would force for every contact at once, just scoped to the
 * one that's actually broken. Returns the refs it repaired. Only covers 1:1 sessions
 * (SessionCipher/"Bad MAC") - a group's sender-key failure (GroupCipher) is a different,
 * rarer repair path this does not attempt. `seen` lets a caller skip a ref already handled in
 * this process (e.g. a burst of old messages replaying the same failure in one batch). */
export function repairBrokenSessions(messages, authDir, { log = () => {}, seen = new Set() } = {}) {
  const repaired = [];
  for (const m of messages || []) {
    if (!isBrokenSessionStub(m)) continue;
    const jid = m.key?.participant || m.key?.remoteJid;
    const decoded = jid && jidDecode(jid);
    if (!decoded?.user) continue;
    const ref = `${decoded.user}.${decoded.device || 0}`;
    if (seen.has(ref)) continue;
    try {
      fs.unlinkSync(path.join(authDir, `session-${ref}.json`));
      seen.add(ref);
      repaired.push(ref);
      log(`repaired a stale session (contact ...${decoded.user.slice(-4)}) - it will re-establish on their next message`);
    } catch (e) {
      if (e.code !== "ENOENT") log(`session repair failed for ...${decoded.user.slice(-4)}:`, e.message);
    }
  }
  return repaired;
}
