# Explorer contract (flat input of `agent.wa_deep.explorer.render`)

Real reports use `report.render.build_data` (engine shapes). This flat format feeds the same page through `explorer.to_data`.

- `meta`: `{contact_label, generated_at, model?, notes?[], stats?{}}`
- `messages[]`: `{id, ts (epoch seconds), sender "me"|"contact", text, len?, mood?{label,score -1..1}, topic? (topics id), flags?[]}`
- `edges[]`: `{from, to, kind, why?, confidence?, gap_days?}` (kind: callback|topic|song|reply)
- `topics[]`: `{id, label, color?}`
- `findings[]`: `{id, title, claim, cls? "stated"|"interpretation", confidence?, alternative?, evidence[{msg_id, phrase, start?, end?}], counter_evidence[]}`
- Message numbers in the page are `n = position + 1` after sorting by `ts`; evidence ids become `m<n>`.
