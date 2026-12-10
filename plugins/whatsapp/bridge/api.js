// Localhost-only, token-guarded HTTP API over Node's built-in http.
// No express (YAGNI). Reads from the staging Store; never touches the socket directly
// except through the injected `state` provider.
import http from "node:http";
import { timingSafeEqual } from "node:crypto";
import { readFileSync } from "node:fs";

const HOST = "127.0.0.1";

// state: { getConnected(): bool, getPaired(): bool, requestBackfill(days): void }
export function createServer({ store, token, state }) {
  const authOk = (req) => {
    const got = req.headers["x-bridge-token"];
    if (typeof got !== "string" || got.length === 0) return false;
    const a = Buffer.from(got);
    const b = Buffer.from(token);
    return a.length === b.length && timingSafeEqual(a, b);
  };

  const server = http.createServer((req, res) => {
    const url = new URL(req.url, `http://${HOST}`);
    const path = url.pathname;
    const method = req.method || "GET";

    // Health is unauthenticated.
    if (path === "/health" && method === "GET") {
      return json(res, 200, {
        status: "ok",
        connected: !!state.getConnected(),
        paired: !!state.getPaired(),
        // seconds since epoch: a link WhatsApp no longer serves stays "connected" but goes silent
        connected_at: state.getConnectedAt ? state.getConnectedAt() : null,
        last_event_at: state.getLastEventAt ? state.getLastEventAt() : null,
      });
    }

    // Everything else requires the token.
    if (!authOk(req)) {
      return json(res, 401, { error: "unauthorized" });
    }

    if (path === "/status" && method === "GET") {
      return json(res, 200, {
        connected: !!state.getConnected(),
        paired: !!state.getPaired(),
        me: state.getMe ? state.getMe() : null,
        me_lid: state.getMeLid ? state.getMeLid() : null,
        ...store.counts(),
      });
    }

    if (path === "/messages" && method === "GET") {
      const since = parseInt(url.searchParams.get("since") || "0", 10) || 0;
      let limit = parseInt(url.searchParams.get("limit") || "500", 10) || 500;
      limit = Math.max(1, Math.min(limit, 2000));
      return json(res, 200, store.messagesSince(since, limit));
    }

    if (path === "/media" && method === "GET") {
      const since = parseInt(url.searchParams.get("since") || "0", 10) || 0;
      return json(res, 200, store.mediaSince(since, 200));
    }

    if (path === "/media/file" && method === "GET") {
      const hit = store.mediaFile(url.searchParams.get("id") || "", url.searchParams.get("kind"));
      if (!hit) return json(res, 404, { error: "not_found" });
      try {
        const buf = readFileSync(hit.path);
        res.writeHead(200, { "content-type": hit.mime, "content-length": buf.length });
        return res.end(buf);
      } catch {
        return json(res, 410, { error: "file gone" });
      }
    }

    if (path === "/contacts" && method === "GET") {
      return json(res, 200, { contacts: store.contacts() });
    }

    if (path === "/chats" && method === "GET") {
      return json(res, 200, { chats: store.chats() });
    }

    if (path === "/lid-map" && method === "GET") {
      return json(res, 200, { lid_map: store.lidMap() });
    }

    if (path === "/send" && method === "POST") {
      if (process.env.WA_SENDING_ENABLED !== "1") {
        return json(res, 403, { ok: false, error: "sending is disabled" });   // never sends in this installation
      }
      return readJson(req, async (body) => {
        const jid = body && typeof body.jid === "string" ? body.jid : null;
        const text = body && typeof body.text === "string" ? body.text : null;
        if (!jid || !text) return json(res, 400, { error: "jid and text required" });
        try {
          const r = await state.sendText(jid, text);
          return json(res, r.ok ? 200 : 403, r);
        } catch (e) {
          return json(res, 500, { ok: false, error: e.message });
        }
      });
    }

    if (path === "/backfill" && method === "POST") {
      return readJson(req, (body) => {
        const days = body && Number.isFinite(body.days) ? body.days : null;
        const result = state.requestBackfill ? state.requestBackfill(days) : { requested: false };
        return json(res, 200, { ok: true, days, ...result });
      });
    }

    return json(res, 404, { error: "not_found" });
  });

  return {
    server,
    listen(port) {
      return new Promise((resolve) => server.listen(port, HOST, resolve));
    },
    close() {
      return new Promise((resolve) => server.close(resolve));
    },
  };
}

function json(res, code, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(code, { "content-type": "application/json" });
  res.end(body);
}

function readJson(req, cb) {
  let data = "";
  req.on("data", (c) => {
    data += c;
    if (data.length > 1e6) req.destroy(); // cap body size
  });
  req.on("end", () => {
    let parsed = {};
    try { parsed = data ? JSON.parse(data) : {}; } catch { parsed = {}; }
    cb(parsed);
  });
}
