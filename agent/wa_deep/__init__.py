"""PRIVATE deep analysis of WhatsApp chats (grounded, verifiable, offline-first).

Never part of the public export (scripts/export_public.py DENY). Nothing in here may send a
message: there is no bridge import anywhere in this package (tests/wa_deep/test_boundary.py)."""

PROMPT_VERSION = 2   # 2: analyze gained the dynamics section
