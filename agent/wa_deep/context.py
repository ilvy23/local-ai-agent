"""ChatContext: one chat, loaded once, with stable message ids (m1..mN), transcript, windows and slices.

Self-contained on purpose (plain sqlite rows, no plugin import) so it is testable and never depends on code that
lives outside git."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime

MEDIA = {"image": "[image]", "sticker": "[sticker]", "audio": "[audio, not transcribed]", "video": "[video]",
         "document": "[document]", "ptt": "[audio, not transcribed]"}
MAX_LINE = 600
DEFAULT_RATIO = 1 / 3.0          # tokens per char before calibration; German text is roughly 3 chars per token
LINE_OVERHEAD = 8


@dataclass(frozen=True)
class Msg:
    n: int
    id: str
    ts: int
    from_me: bool
    sender: str
    text: str            # real text, or a media slot like "[image]"
    type: str
    is_text: bool

    @property
    def mid(self) -> str:
        return f"m{self.n}"


def day_of(ts: int) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def weekday_of(ts: int) -> str:
    return datetime.fromtimestamp(ts).strftime("%a")


def clock_of(ts: int) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M")


def est_tokens(text: str, ratio: float = DEFAULT_RATIO) -> int:
    return int(len(text) * ratio) + 1


def _slot(row) -> tuple[str, bool]:
    text = (row["text"] or "").strip()
    if text:
        return text, True
    t = (row["type"] or "").lower()
    return MEDIA.get(t, f"[{t or 'message'}]"), False


def seen_images(conn, chat_jid: str) -> dict[str, dict]:
    """msg_id -> what a vision model saw (wa_media_vision, written by the WhatsApp plugin). Empty when no model has looked at
    any image of this chat, or the tables do not exist: an image nobody looked at stays a plain "[image]"."""
    import sqlite3

    try:
        rows = conn.execute(
            "SELECT v.msg_id, v.description, v.kind, v.text_in_image, v.model, v.viewed_at, m.thumb_path FROM wa_media_vision v "
            "JOIN wa_media m ON m.msg_id = v.msg_id WHERE m.chat_jid = ?", (chat_jid,)).fetchall()
    except sqlite3.Error:
        return {}
    return {r[0]: {"description": r[1], "kind": r[2] or "", "text": r[3] or "", "model": r[4], "viewed_at": r[5], "thumb_path": r[6]}
            for r in rows}


def _seen_slot(text: str, seen: dict) -> str:
    caption = text[len("[image]"):].strip() if text.startswith("[image]") else text
    inner = seen["description"] + (f"; text in the image: {seen['text']}" if seen["text"] else "")
    return f"[image: {inner}]" + (f" {caption}" if caption else "")


def parse_mid(s) -> int | None:
    s = str(s or "").strip().lower()
    if s.startswith("m") and s[1:].isdigit():
        return int(s[1:])
    return None


def fp_hash(msgs) -> str:
    h = hashlib.sha256()
    for m in msgs:
        h.update(f"{m.id}|{m.ts}|{int(m.from_me)}|{m.text}\n".encode())
    return h.hexdigest()[:16]


class ChatContext:
    def __init__(self, chat_jid: str, msgs: list[Msg], *, other: str, me: str, rebuilt: bool = False) -> None:
        self.chat_jid = chat_jid
        self.msgs = msgs
        self.other = other
        self.me = me
        self.rebuilt = rebuilt
        self._by_n = {m.n: m for m in msgs}
        self._pos = {m.n: i for i, m in enumerate(msgs)}
        self._alias: dict[int, int] = {}
        self.ratio = DEFAULT_RATIO

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, conn, chat_jid: str, *, since: int | None = None, until: int | None = None,
             other: str | None = None, me: str = "ich", persist: bool = True) -> "ChatContext":
        rows = conn.execute(
            "SELECT rowid AS rid, id, sender_jid, from_me, timestamp, text, type FROM wa_messages "
            "WHERE chat_jid = ? ORDER BY timestamp, rowid", (chat_jid,)).fetchall()
        ids = [r["id"] for r in rows]
        mapping, rebuilt = _stable_map(conn, chat_jid, ids, persist)
        names = _names(conn, rows)
        seen = seen_images(conn, chat_jid)
        label = other or _chat_label(conn, chat_jid)
        msgs: list[Msg] = []
        for r in rows:
            ts = int(r["timestamp"] or 0)
            if (since is not None and ts < since) or (until is not None and ts > until):
                continue
            text, is_text = _slot(r)
            if r["id"] in seen:
                text, is_text = _seen_slot(text, seen[r["id"]]), True
            who = me if r["from_me"] else (names.get(r["sender_jid"]) or label)
            msgs.append(Msg(mapping[r["id"]], r["id"], ts, bool(r["from_me"]), who, text, (r["type"] or "").lower(), is_text))
        return cls(chat_jid, msgs, other=label, me=me, rebuilt=rebuilt)

    # ------------------------------------------------------------------ lookups
    def get(self, n: int) -> Msg | None:
        return self._by_n.get(self._alias.get(n, n))

    def __len__(self) -> int:
        return len(self.msgs)

    def index_of(self, n: int) -> int | None:
        return self._pos.get(n)

    # ------------------------------------------------------------------ transcript
    def _line(self, m: Msg, ids: bool) -> str:
        text = " ⏎ ".join(t.strip() for t in m.text.splitlines() if t.strip()) or m.text
        if len(text) > MAX_LINE:
            text = text[:MAX_LINE] + " […]"
        return f"{'[' + m.mid + '] ' if ids else ''}{clock_of(m.ts)} {m.sender}: {text}"

    def transcript(self, start_n: int | None = None, end_n: int | None = None, ids: bool = True) -> str:
        """`## 2026-03-14 Sat` headers and `[m412] 21:07 Name: text`. Identical consecutive lines collapse onto the
        first id (the dropped ids stay resolvable through get())."""
        out: list[str] = []
        day = prev = prev_n = None
        for m in self.msgs:
            if (start_n is not None and m.n < start_n) or (end_n is not None and m.n > end_n):
                continue
            d = day_of(m.ts)
            if d != day:
                day, prev, prev_n = d, None, None
                out.append(f"## {d} {weekday_of(m.ts)}")
            body = (m.sender, m.text)
            if body == prev:
                self._alias[m.n] = prev_n
                continue
            prev, prev_n = body, m.n
            out.append(self._line(m, ids))
        return "\n".join(out)

    # ------------------------------------------------------------------ windows
    def around(self, n: int, before: int = 6, after: int = 6, max_gap_s: int = 1800) -> dict:
        """Deterministic context: `before` and `after` slices around message n, cut early at a silence > max_gap_s."""
        i = self.index_of(self._alias.get(n, n))
        if i is None:
            return {"before": [], "after": [], "cut_by_gap": False, "last_speaker_before": None}
        cut = False
        b: list[Msg] = []
        j = i
        while j > 0 and len(b) < before:
            if self.msgs[j].ts - self.msgs[j - 1].ts > max_gap_s:
                cut = True
                break
            j -= 1
            b.append(self.msgs[j])
        a: list[Msg] = []
        j = i
        while j < len(self.msgs) - 1 and len(a) < after:
            if self.msgs[j + 1].ts - self.msgs[j].ts > max_gap_s:
                cut = True
                break
            j += 1
            a.append(self.msgs[j])
        b.reverse()
        return {"before": b, "after": a, "cut_by_gap": cut, "last_speaker_before": b[-1].sender if b else None}

    # ------------------------------------------------------------------ size and slicing
    def msg_tokens(self, m: Msg) -> int:
        return est_tokens(m.text, self.ratio) + LINE_OVERHEAD + 4          # +4: the [mN] id

    def tokens(self) -> int:
        return sum(self.msg_tokens(m) for m in self.msgs)

    def calibrate(self, multiplier: float) -> None:
        """multiplier = real prompt tokens / estimated tokens, measured once per model (cache.save_token_ratio)."""
        self.ratio = DEFAULT_RATIO * multiplier

    def fits_whole(self, num_ctx: int = 131072, system: int = 2500, question: int = 500, reserve: int = 14000,
                   margin: float = 0.92) -> bool:
        budget = num_ctx - system - question - reserve
        return self.tokens() <= budget * margin

    def fingerprint(self) -> tuple:
        last = self.msgs[-1] if self.msgs else None
        return (self.chat_jid, len(self.msgs), last.id if last else "", last.ts if last else 0, fp_hash(self.msgs))

    def slices(self, max_tokens: int, overlap_pct: float = 8, overlap_min_msgs: int = 120) -> list[list[Msg]]:
        """Deterministic slices cut at the longest silence of the last quarter, each prefixed with an overlap tail of
        the previous slice so a topic straddling a boundary appears whole in at least one slice."""
        base: list[list[Msg]] = []
        cur: list[Msg] = []
        used = 0
        for m in self.msgs:
            t = self.msg_tokens(m)
            if cur and used + t > max_tokens:
                k = max(1, int(len(cur) * 0.75))
                gaps = [(cur[i + 1].ts - cur[i].ts, i) for i in range(k - 1, len(cur) - 1)]
                cut = max(gaps)[1] + 1 if gaps else len(cur)
                base.append(cur[:cut])
                cur = cur[cut:]
                used = sum(self.msg_tokens(x) for x in cur)
            cur.append(m)
            used += t
        if cur:
            base.append(cur)
        out = []
        for i, sl in enumerate(base):
            if i == 0:
                out.append(sl)
                continue
            prev = base[i - 1]
            k = min(len(prev), max(overlap_min_msgs, int(len(prev) * overlap_pct / 100)))
            out.append(prev[-k:] + sl)
        return out


# ---------------------------------------------------------------------- helpers
def _stable_map(conn, chat_jid: str, ids: list[str], persist: bool) -> tuple[dict[str, int], bool]:
    old = [r[0] for r in conn.execute("SELECT msg_id FROM wa_deep_msgmap WHERE chat_jid = ? ORDER BY n", (chat_jid,))]
    rebuilt = False
    if old and ids[:len(old)] != old:           # history was rewritten (merge, deletion, late insert): start over
        rebuilt = True
        old = []
        if persist:
            conn.execute("DELETE FROM wa_deep_msgmap WHERE chat_jid = ?", (chat_jid,))
    mapping = {mid: i + 1 for i, mid in enumerate(ids)}
    if persist and len(ids) > len(old):
        conn.executemany("INSERT OR REPLACE INTO wa_deep_msgmap(chat_jid, n, msg_id) VALUES(?,?,?)",
                         [(chat_jid, mapping[m], m) for m in ids[len(old):]])
        conn.commit()
    return mapping, rebuilt


def _names(conn, rows) -> dict[str, str]:
    jids = {r["sender_jid"] for r in rows if r["sender_jid"] and not r["from_me"]}
    if not jids:
        return {}
    q = ",".join("?" * len(jids))
    return {r["jid"]: r["name"] for r in conn.execute(
        f"SELECT jid, name FROM wa_contacts WHERE jid IN ({q}) AND name IS NOT NULL AND name != ''", tuple(jids))}


def _chat_label(conn, chat_jid: str) -> str:
    for table in ("wa_chats", "wa_contacts"):
        r = conn.execute(f"SELECT name FROM {table} WHERE jid = ?", (chat_jid,)).fetchone()
        if r and r["name"]:
            return r["name"]
    return "the other person"        # neutral label, never a gendered noun (plan 3.13)
