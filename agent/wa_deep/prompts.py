"""All prompts of the deep engine. One shared ethics preamble + one block per task. PROMPT_VERSION lives in __init__."""
from __future__ import annotations

DISCLAIMER = ("Impressions from one chat channel, not facts about the person. People change. "
              "Treat this as a conversation starter, not a verdict.")

ETHICS = (
    "You analyse the user's OWN chat export, only to help the user understand it. Rules, always:\n"
    "- Describe observable patterns in these messages during this period. Never fixed traits, never diagnoses, "
    "never clinical or personality-disorder vocabulary. Say 'tends to' / 'in these messages'.\n"
    "- Do not give advice on how to pressure, manipulate, exploit, deceive or 'win' against anyone, and do not "
    "optimise messages for an effect on a person.\n"
    "- Every claim that is an interpretation needs an alternative plausible reading. State uncertainty plainly.\n"
    "- If someone appears to be a minor, use developmental framing: validation seeking, drama, intensity and shifting "
    "loyalties are normal for that age, not flaws.\n"
    "- SAFETY OVERRIDE: if a person appears to be in acute distress in these messages (self-harm, crisis, abuse), do not "
    "produce the usual analysis: set \"distress\": true and put a short caring note in \"distress_note\", nothing else.\n"
)

NEUTRAL = (
    "Do not infer or assume anyone's gender from a name, a photo, a writing style or anything else. Refer to people by name "
    "or as 'the person' / 'diese Person' / 'das Gegenüber' and rephrase to avoid he/she/er/sie/his/her/ihr/sein. "
    "In German use the name, 'die Person' or restructure the sentence. Quote messages verbatim, including pronouns in them."
)

CITE = (
    "Messages are numbered like [m412]. Cite evidence ONLY as {\"msg_id\": \"m412\", \"from\": \"first 2-4 words\", "
    "\"to\": \"last 2-4 words\"} (omit from/to for a whole short message). Never retype whole quotes: the engine cuts the "
    "exact text out of the database. Only cite ids that exist. Inside JSON strings never use the plain double-quote "
    "character; for quotations inside text use „...“ or '...'."
)

LANG = "Write your answers in the user's language ({lang}); keep quoted text untouched."


def system(task: str, lang: str = "German") -> str:
    return "\n\n".join([ETHICS, NEUTRAL, CITE, LANG.format(lang=lang), task])
