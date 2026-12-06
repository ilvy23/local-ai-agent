// Drop-in for the small part of better-sqlite3 that store.js uses, on Node's built-in node:sqlite.
// Why: the better-sqlite3 binary from the old Ubuntu install does not load on NixOS, and rebuilding
// it needs a compiler plus downloads. node:sqlite (Node >= 22.13) needs neither.
import { DatabaseSync } from "node:sqlite";

// better-sqlite3 silently ignores keys of a parameter object that the SQL does not use; node:sqlite throws
// "Unknown named parameter". Keep only the names the statement actually has.
class Statement {
  constructor(stmt, sql) {
    this.stmt = stmt;
    this.names = new Set([...sql.matchAll(/[@:$]([A-Za-z_]\w*)/g)].map((m) => m[1]));
  }
  _args(args) {
    return args.map((a) => {
      if (a && typeof a === "object" && !Array.isArray(a) && !(a instanceof Uint8Array)) {
        return Object.fromEntries(Object.entries(a).filter(([k]) => this.names.has(k.replace(/^[@:$]/, ""))));
      }
      return a;
    });
  }
  run(...args) { return this.stmt.run(...this._args(args)); }
  get(...args) { return this.stmt.get(...this._args(args)); }
  all(...args) { return this.stmt.all(...this._args(args)); }
}

export default class Database {
  constructor(path) {
    this.db = new DatabaseSync(path);
  }
  pragma(text) {
    return this.db.prepare(`PRAGMA ${text}`).all();
  }
  exec(sql) {
    return this.db.exec(sql);
  }
  prepare(sql) {
    return new Statement(this.db.prepare(sql), sql);
  }
  transaction(fn) {
    return (...args) => {
      this.db.exec("BEGIN");
      try {
        const result = fn(...args);
        this.db.exec("COMMIT");
        return result;
      } catch (err) {
        try { this.db.exec("ROLLBACK"); } catch { /* already rolled back */ }
        throw err;
      }
    };
  }
  close() {
    this.db.close();
  }
}
