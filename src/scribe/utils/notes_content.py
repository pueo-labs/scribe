"""Grounded note prompts, the shared structured shape, and Markdown rendering."""

from __future__ import annotations

import json
from typing import Any, cast

NOTE_SECTIONS = {
    "key_details": "Key details",
    "decisions": "Decisions",
    "next_steps": "Next steps",
    "open_questions": "Open questions",
}
BREAKDOWN_KEYS = tuple(NOTE_SECTIONS)
BREAKDOWN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {key: {"type": "array", "items": {"type": "string"}} for key in BREAKDOWN_KEYS},
    "required": list(BREAKDOWN_KEYS),
    "additionalProperties": False,
}

GROUNDING_RULES = """The transcript may be a meeting, interview, lecture, or fictional reading.
Do not assume that a meeting took place. Describe the actual content and its genre.
Use only facts explicitly supported by the transcript. Do not infer business goals,
technical plans, decisions, attendees, owners, deadlines, or a recording date.
Fictional events and characters must be described as part of the story.
File names and transcript header dates are not evidence of an event or recording date.
Do not fill gaps with plausible details. Omit irrelevant material.
Do not include signatures, meta-commentary, attributions, emojis, or em dashes."""


def summary_prompt(transcript: str) -> str:
    return f"""Create factual notes from the following transcript.
{GROUNDING_RULES}

TRANSCRIPT:
{transcript}

Write one short paragraph of plain prose, usually two or three sentences. Lead with the
subject and the most important outcome or idea. Give a reader who missed the conversation
enough context to understand the detail bullets. Omit headings and lists."""


def breakdown_prompt(transcript: str, summary: str, *, evidence_catalog: str | None = None) -> str:
    evidence = ""
    if evidence_catalog:
        evidence = f"""

{evidence_catalog}

For next_steps only, each item is an object with text, source_id, and quote.
Every other category stays an array of strings. Empty arrays are valid.
"""
    return f"""Organize transcript-supported information into structured notes.
{GROUNDING_RULES}

TRANSCRIPT:
{transcript}

DRAFT SUMMARY (verify against the transcript):
{summary}

Return the required JSON object with single-level arrays of complete-sentence bullets.
Use these categories only for information actually discussed:
- key_details: select the few facts, explanations, examples or constraints a reader needs
  beyond the overview. For a lecture, interview or story, capture its ideas or events.
- decisions: record settled choices and the reason if stated. Keep suggestions tentative.
- next_steps: capture agreed actions. Include the owner and due date only if stated.
- open_questions: capture unresolved questions explicitly raised by participants.
Put each point in its most useful section once. Use an empty array for any section
without supporting material. Never turn narrative events into assignments.
Preserve proper nouns and quantities exactly.{evidence}"""


def refinement_prompt(
    transcript: str, breakdown: dict[str, Any], *, evidence_catalog: str | None = None
) -> str:
    evidence = ""
    if evidence_catalog:
        evidence = f"""

{evidence_catalog}

Keep next_steps as objects with text, source_id, and quote. Drop a next step whose
quote is not verbatim in the named source. Do not invent timestamps.
"""
    return f"""Review structured notes against their source transcript for accuracy.
{GROUNDING_RULES}

ORIGINAL TRANSCRIPT:
{transcript}

CURRENT NOTES (may contain errors):
{json.dumps(breakdown, indent=2)}

Return the same JSON shape. Remove unsupported claims and repeated points. Preserve the distinction between proposals,
settled decisions and agreed actions. Keep undiscussed categories as empty arrays. Correct errors and add omitted details
only when explicit in the transcript. Do not add implicit signals or speculative context.
Preserve stated names, quantities, dates, owners, and deadlines without inventing any.{evidence}"""


def transcript_body(content: str) -> str:
    """Exclude Scribe's leading file metadata from the model's evidence.

    The Date header may be generated from today's transcription date. Keep the
    actual transcript, including any spoken dates and speaker-name information.
    """
    lines = content.splitlines()
    index = 0
    while index < len(lines) and lines[index].startswith(("Meeting:", "Date:", "Duration:")):
        index += 1
    return "\n".join(lines[index:]).strip() if index else content


def summary_prose(summary: str) -> str:
    """Render an accidental JSON response as paragraphs, never raw object syntax."""
    text = summary.strip()
    if not text:
        raise ValueError("Summary response contains no prose")
    if text.startswith("```") and text.endswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        if not text:
            raise ValueError("Summary response contains no prose")
    try:
        parsed: object = json.loads(text)
    except json.JSONDecodeError:
        return text

    def paragraphs(value: object) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, dict):
            values = cast(dict[str, object], value).values()
            return [paragraph for item in values for paragraph in paragraphs(item)]
        if isinstance(value, list):
            return [
                paragraph for item in cast(list[object], value) for paragraph in paragraphs(item)
            ]
        return []

    result = "\n\n".join(paragraphs(parsed))
    if not result:
        raise ValueError("Summary response contains no prose")
    return result


def format_notes(summary: str, breakdown: dict[str, Any], metadata: dict[str, str]) -> str:
    """Omit undiscussed categories and do not assert a header date as an event date."""
    title = metadata.get("meeting_name") or "Transcript"
    lines = [f"# Transcript Notes: {title}", ""]
    if duration := metadata.get("duration"):
        lines.extend([f"**Transcript duration**: {duration}", ""])
    paragraph = " ".join(
        line.strip() for line in summary_prose(summary).splitlines() if line.strip()
    )
    lines.extend(["## Summary", "", paragraph, ""])
    for key, heading in NOTE_SECTIONS.items():
        if bullets := breakdown.get(key):
            lines.extend([f"## {heading}", ""])
            lines.extend(f"- {bullet}" for bullet in bullets)
            lines.append("")
    return "\n".join(lines)
