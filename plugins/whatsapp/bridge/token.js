// Shared-secret token: generate once, persist with mode 600.
import { randomBytes } from "node:crypto";
import { readFileSync, writeFileSync, existsSync, chmodSync } from "node:fs";

export function loadOrCreateToken(path = "./bridge-token.txt") {
  if (existsSync(path)) {
    const tok = readFileSync(path, "utf8").trim();
    try { chmodSync(path, 0o600); } catch { /* best effort */ }
    if (tok) return tok;
  }
  const tok = randomBytes(32).toString("hex");
  writeFileSync(path, tok + "\n", { mode: 0o600 });
  chmodSync(path, 0o600);
  return tok;
}
