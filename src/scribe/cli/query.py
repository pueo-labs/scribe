"""
`scribe query`: keyword and structured search across stored transcripts.

Reads the JSON transcripts (schema scribe.transcript/v1) that the structured-output
writers leave next to each `.txt`, and prints matching segments by text and/or
speaker. This is the lean, no-index "ask across my meetings" capability: plain
keyword and field search over your output folder, not semantic retrieval.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text

from scribe.utils.audio import format_timestamp
from scribe.utils.theme import ScribeTheme
from scribe.utils.transcript_writers import JSON_SCHEMA

if TYPE_CHECKING:
    from rich.console import Console


# Skip absurdly large JSON files rather than reading them fully into memory; a real
# transcript is far smaller, and the output folder may be a synced/shared location.
_MAX_TRANSCRIPT_BYTES = 50 * 1024 * 1024


def _load_transcript(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > _MAX_TRANSCRIPT_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != JSON_SCHEMA:
        return None
    return data


def _iter_transcript_documents(folder: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Yield (path, parsed_transcript) for structured transcripts under folder."""
    for path in sorted(folder.rglob("*.json")):
        # Each acoustic pass uses the transcript schema but is a review artifact.
        if path.name in {"primary-acoustic.json", "secondary.json"} and re.search(
            r"_review_[0-9a-f]{10}$", path.parent.name
        ):
            continue
        data = _load_transcript(path)
        if data is not None:
            yield path, data


def search_transcripts(
    folder: Path,
    text: str | None = None,
    speaker: str | None = None,
    limit: int = 50,
) -> list[tuple[Path, float, str | None, str]]:
    """Return (file, start, speaker, text) for segments matching the filters."""
    needle = text.casefold() if text else None
    speaker_needle = speaker.casefold() if speaker else None
    results: list[tuple[Path, float, str | None, str]] = []
    for path, data in _iter_transcript_documents(folder):
        segments = data.get("segments")
        if not isinstance(segments, list):
            continue
        for segment in segments:
            if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
                continue
            seg_text = segment["text"].strip()
            if not seg_text:
                continue
            seg_speaker = segment.get("speaker")
            if not isinstance(seg_speaker, str):
                seg_speaker = None
            if needle and needle not in seg_text.casefold():
                continue
            # Speaker match is case-insensitive substring, like the text filter,
            # so `--speaker nick` finds "Nick" and `--speaker 01` finds "SPEAKER_01".
            if speaker_needle and speaker_needle not in (seg_speaker or "").casefold():
                continue
            # Coerce defensively: a hand-edited or malformed start must not crash
            # the whole search across every file.
            try:
                start = float(segment.get("start", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                start = 0.0
            if not math.isfinite(start) or start < 0:
                start = 0.0
            results.append((path, start, seg_speaker, seg_text))
            # limit <= 0 means "no cap" (return everything matched).
            if limit > 0 and len(results) >= limit:
                return results
    return results


def run_query(
    console: Console,
    folder: Path,
    text: str | None = None,
    speaker: str | None = None,
    limit: int = 50,
) -> int:
    """Print matches; returns the number shown."""
    if not folder.exists():
        console.print(Text(f"Output folder not found: {folder}", style="yellow"))
        return 0

    results = search_transcripts(folder, text=text, speaker=speaker, limit=limit)
    if not results:
        json_count = sum(1 for _ in _iter_transcript_documents(folder))
        if json_count == 0:
            console.print(
                Text(
                    f"No structured (.json) transcripts found in {folder}. "
                    "Pass --folder <dir> or transcribe a file first.",
                    style="yellow",
                )
            )
        else:
            console.print(
                Text(
                    f"No matching transcript segments in {json_count} transcript(s) under {folder}.",
                    style="yellow",
                )
            )
        return 0

    for path, start, seg_speaker, seg_text in results:
        line = Text()
        line.append(str(path.relative_to(folder)), style="dim")
        line.append(" " + format_timestamp(start), style="cyan")
        if seg_speaker:
            line.append(" " + seg_speaker, style=ScribeTheme.SPEAKER)
        line.append(" " + seg_text)
        console.print(line)
    if limit > 0 and len(results) >= limit:
        console.print(f"[dim](showing the first {limit} matches; pass --limit 0 for all)[/dim]")
    return len(results)
