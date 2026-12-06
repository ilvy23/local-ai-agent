# Nightage WhatsApp deep analysis / Tiefenanalyse (private)

PRIVATE. Reports contain chat text and are written to `~/.local/share/agent/wa-reports/` (0700/0600). Never share them.
Alles beruht auf deinen eigenen synchronisierten Chats. Zitate werden aus der Datenbank geschnitten (nie vom Modell abgetippt); Deutungen sind
als solche markiert und haben eine andere Lesart. Keine Diagnosen, kein Versenden.

Big-model commands ask before they start and stop when a game runs / Befehle mit dem grossen Modell fragen vorher und brechen bei laufendem Spiel ab.
`--yes` skips the question, `--think low|medium|high` (default medium). Results are cached; a changed chat makes them stale.

## Commands / Befehle

| Command | Model | What you get / Was du bekommst |
|---|---|---|
| `nightage wa ask Anna "Worueber haben wir ueber X geredet?"` | 27B | Answer + dated, verified quotes with the messages before/after and the state back then. `--fast` skips the counter-check, `--dry-run` only estimates. Unverified claims are listed as "could not be verified". |
| `nightage wa analyze Anna` | 27B | Themes, what matters, expression, arcs, shifts, open threads, epochs and the interactive explorer file. |
| `nightage wa explore Anna` | none | Interactive explorer of the whole chat from measured signals. |
| `nightage wa report Anna` | none | Re-render the explorer from the cached `analyze`. |
| `nightage wa see Anna [--model qwen3.5:9b]` | vision | Let a model that can see images (Ollama reports `vision`) describe the saved photos of the chat. Needs `whatsapp.download_images: true`. Only described images are used anywhere. |
| `nightage wa find "Konzert" [--contact Anna]` | none | Every mention with context and state-at-time. |
| `nightage wa open Anna` | none | Unanswered questions and unfollowed promises (both directions). Candidates only. |
| `nightage wa topics Anna` / `callbacks Anna` | none | Topic timelines (start, peak, returns after silence) / typed links between messages and inside jokes. |
| `nightage wa voice Anna` | none | How each side writes per epoch. |
| `nightage wa episodes Anna` | 27B | Friction and repair episodes about the exchange (never a verdict on a person), who reached out first and after how long. |
| `nightage wa taste Anna [--research]` | 27B | Songs, artists, hobbies; `--research` adds sourced public facts (only titles leave the machine). |
| `nightage wa memories` | none | On this day with context and links. |
| `nightage wa persona reply Anna "Hast du Lust?"` / `persona sim-eval Anna` | 27B | SIMULATION of how the contact would answer (their real messages as examples) / style comparison on held-out exchanges. Always labelled, never sent. |
| `nightage wa persona rehearse Anna` | 27B | Multi-turn SIMULATION chat to rehearse a conversation; starts after the real chat's last message, nothing is stored or sent. |
| `persona sim-eval Anna --thin 20 [--no-boost]` | 27B | Pretends the chat had only the contact's last 20 messages, to measure the small-chat boosters (with / without). |

**How the clone works (v2).** Style is measured from the contact's *current* era (last 30 %, at least 60 messages), not the whole-chat
average. Real example exchanges (similar + most recent) are given as earlier chat turns; the contact's own earlier statements on the topic
are recalled so facts and opinions stay consistent. n candidates are written, an authenticity judge ranks them, style distance breaks ties.
**Small chats** (most one-to-one chats have under 25 messages from the contact) get boosters: the same person's group-chat messages
(also via LID), their exact spelling habits measured against everyone else's messages ("nd", "ambesten", stretched words), a
deterministic pass that applies those habits plus case / final full stop / signature emoji at the measured rates, and for very thin
data the replies of the contacts whose style is closest, as a form reference only. sim-eval replays each case with everything before its
real reply, and adds content similarity and a blind test (how often a judge mistakes the clone for the real reply; 50 % = indistinguishable).
A persona card (life lately, tastes, how they talk to the user, stated opinions) is built once per chat by the big model and cached
(`persona_card`); in sim-eval only from messages before the first held-out exchange.

| `nightage wa jobs [--cancel ID]`, `deep-queue add analyze Anna`, `deep-queue drain`, `unload`, `forget Anna`, `deep-chats` | none | Job list, overnight queue (never overrides a game), free VRAM, delete cached analyses, chat sizes. |

Removed: `speech-profile`. Deprecated (still work, notice on stderr): `profile(s)`, `moments`, `summaries`, ...

## Reading an output / Ausgabe lesen
- `[exact]`, `[fuzzy]`, `[anchor]`... = how the quote was matched; the printed text is always the database text.
- Confidence + "other reading": an interpretation, not a fact. Dashed cards in the explorer = interpretations.
- Mood is a measured proxy (word lists, optional local classifier, metrics), relative to this chat.
- Explorer: Ctrl+K (or `/`) opens a command palette over views, actions, topics, findings, images and messages. The search
  box and the colour groups share one query language: `thema:musik`, `bild:pizza` (what a model saw in the image),
  `befund:…`, `sender:ich`, `stimmung:neg`, `tag:…`. Images show as thumbnails in the graph, in the message view (with
  the model and time it looked at them) and in the Bilder tab. The page is self-contained: it never loads anything from
  the network, and the images inside it are as private as the chat text.
- Explorer: wheel = zoom, drag = pan, click = message with context, edits (notes, tags, topic names, hide/merge, pins) are saved in the browser and via the export/import buttons or "Save as HTML".
