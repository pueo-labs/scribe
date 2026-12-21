"""
`scribe query`: keyword and structured search across stored transcripts.

Reads the JSON transcripts (schema scribe.transcript/v1) that the structured-output
writers leave next to each `.txt`, and prints the moments that match. Words match
in any order within a short stretch of speech, and quoted text matches exactly.
This is plain keyword search over your output folder. It keeps no index, writes
nothing, and does not understand meaning.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.text import Text

from scribe.utils.audio import format_timestamp
from scribe.utils.files import extract_date_from_filename
from scribe.utils.theme import ScribeTheme
from scribe.utils.transcript_writers import JSON_SCHEMA

if TYPE_CHECKING:
    from rich.console import Console


# Skip absurdly large JSON files rather than reading them fully into memory; a real
# transcript is far smaller, and the output folder may be a synced/shared location.
_MAX_TRANSCRIPT_BYTES = 50 * 1024 * 1024

QUERY_SCHEMA = "scribe.query/v1"
# Words of one query may be spread over a short stretch of speech.
_WINDOW_SECONDS = 30.0
_WINDOW_SEGMENTS = 8
_CLOSEST_LIMIT = 10


@dataclass(frozen=True)
class Line:
    """One transcript segment as search sees it."""

    start: float
    end: float
    speaker: str | None
    text: str
    folded: str


@dataclass(frozen=True)
class Moment:
    """A stretch of one recording that matches a query."""

    path: Path
    recorded: date
    date_source: str
    lines: list[Line]
    score: float
    before: list[Line] = field(default_factory=list)
    after: list[Line] = field(default_factory=list)


@dataclass(frozen=True)
class SearchResult:
    """Ranked moments and how they matched: `all` words, the `closest`, or `none`.

    `truncated` means the search stopped at the limit and more matches may exist.
    """

    match: str
    moments: list[Moment]
    truncated: bool = False


def _without_word_timings(raw: str) -> str:
    """Drop word timing lists, which are most of a transcript and never searched.

    Quotes inside transcript text are escaped, so the key cannot match there. A list
    that holds a bracket is kept, and the caller parses the original if a cut is wrong.
    """
    key = '"words":'
    pieces: list[str] = []
    copied = 0
    found = raw.find(key)
    while found >= 0:
        opening = found + len(key)
        while raw[opening : opening + 1].isspace():
            opening += 1
        closing = raw.find("]", opening)
        if (
            raw[opening : opening + 1] == "["
            and raw[found - 1] != "\\"
            and closing >= 0
            and raw.find("[", opening + 1, closing) < 0
        ):
            pieces.append(raw[copied : opening + 1])
            copied = closing
        found = raw.find(key, max(opening, copied))
    return "".join((*pieces, raw[copied:]))


def _load_transcript(path: Path) -> dict[str, Any] | None:
    try:
        if path.stat().st_size > _MAX_TRANSCRIPT_BYTES:
            return None
        raw = path.read_text(encoding="utf-8")
        try:
            data = json.loads(_without_word_timings(raw))
        except json.JSONDecodeError:
            data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("schema") != JSON_SCHEMA:
        return None
    return data


def _iter_transcript_documents(
    folder: Path, paths: list[Path] | None = None
) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Yield (path, parsed_transcript) for structured transcripts under folder."""
    for path in sorted(folder.rglob("*.json")) if paths is None else paths:
        # Each acoustic pass uses the transcript schema but is a review artifact.
        if path.name in {"primary-acoustic.json", "secondary.json"} and re.search(
            r"_review_[0-9a-f]{10}$", path.parent.name
        ):
            continue
        data = _load_transcript(path)
        if data is not None:
            yield path, data


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def parse_terms(text: str | None) -> list[str]:
    """Split a query into words, keeping each double-quoted phrase whole."""
    terms: list[str] = []
    for phrase, word in re.findall(r'"([^"]+)"|(\S+)', text or ""):
        term = _fold(phrase) if phrase else _fold(word).strip(".,;:!?\"'()[]")
        if term and term not in terms:
            terms.append(term)
    fallback = _fold(text or "")
    return terms or ([fallback] if fallback else [])


def _seconds(value: Any) -> float:
    # A hand-edited or malformed time must not end the search across every file.
    try:
        seconds = float(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return seconds if math.isfinite(seconds) and seconds >= 0 else 0.0


def _lines(data: dict[str, Any]) -> list[Line]:
    segments = data.get("segments")
    lines: list[Line] = []
    for segment in segments if isinstance(segments, list) else []:
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            continue
        text = segment["text"].strip()
        if not text:
            continue
        speaker = segment.get("speaker")
        start = _seconds(segment.get("start"))
        lines.append(
            Line(
                start=start,
                end=max(start, _seconds(segment.get("end"))),
                speaker=speaker if isinstance(speaker, str) else None,
                text=text,
                folded=_fold(text),
            )
        )
    return lines


def recording_date(path: Path, folder: Path) -> tuple[date, str]:
    """Date from the file or folder name, else when the transcript was last changed."""
    for name in (path.stem, *(parent.name for parent in path.relative_to(folder).parents)):
        found = extract_date_from_filename(name)
        if found:
            return date.fromisoformat(found), "name"
    return datetime.fromtimestamp(path.stat().st_mtime).date(), "modified"


def _newest_first(
    folder: Path, since: date | None, until: date | None
) -> dict[Path, tuple[date, str]]:
    dated: dict[Path, tuple[date, str]] = {}
    for path in folder.rglob("*.json"):
        try:
            recorded, source = recording_date(path, folder)
        except OSError:
            continue  # removed or replaced while searching
        if not ((since and recorded < since) or (until and recorded > until)):
            dated[path] = (recorded, source)
    order = sorted(dated, key=lambda path: (-dated[path][0].toordinal(), str(path)))
    return {path: dated[path] for path in order}


def _windows(lines: list[Line], terms: list[str]) -> list[tuple[int, int]]:
    """Shortest non-overlapping runs of lines that hold every term."""
    found: list[tuple[int, int]] = []
    for first, line in enumerate(lines):
        joined = ""
        for last in range(first, min(first + _WINDOW_SEGMENTS, len(lines))):
            if lines[last].start - line.start > _WINDOW_SECONDS:
                break
            joined = f"{joined} {lines[last].folded}".strip()
            if all(term in joined for term in terms):
                while found and found[-1][0] <= first and last <= found[-1][1]:
                    found.pop()  # a shorter run inside the previous one
                if not found or first > found[-1][1]:
                    found.append((first, last))
                break
    return found


def _whole_words(term: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text) is not None


# The highest value _score can return for one term, and for several.
_BEST_SCORE_ONE, _BEST_SCORE_MANY = 2.0, 4.0


def _score(lines: list[Line], terms: list[str]) -> float:
    """Prefer the words as typed, then whole words, then words close together."""
    joined = " ".join(line.folded for line in lines)
    typed = 2.0 if len(terms) > 1 and " ".join(terms) in joined else 0.0
    whole = sum(_whole_words(term, joined) for term in terms) / max(1, len(terms))
    return typed + whole + 1 / len(lines)


def find_moments(
    folder: Path,
    text: str | None = None,
    speaker: str | None = None,
    limit: int = 50,
    since: date | None = None,
    until: date | None = None,
    context: int = 0,
) -> SearchResult:
    """Find the moments that match, best first and then newest first."""
    terms = parse_terms(text)
    wanted_speaker = speaker.casefold() if speaker else None
    best_score = (0.0, _BEST_SCORE_ONE, _BEST_SCORE_MANY)[min(len(terms), 2)]
    moments: list[Moment] = []
    partial: list[tuple[Moment, frozenset[str]]] = []
    recordings_with: Counter[str] = Counter()
    recordings = 0
    truncated = False
    dates = _newest_first(folder, since, until)
    for path, data in _iter_transcript_documents(folder, list(dates)):
        every_line = _lines(data)
        # Speaker labels match like text, so `--speaker 01` finds "SPEAKER_01".
        positions = [
            index
            for index, line in enumerate(every_line)
            if not wanted_speaker or wanted_speaker in (line.speaker or "").casefold()
        ]
        lines = [every_line[index] for index in positions]
        recordings += 1
        joined = " ".join(line.folded for line in lines)
        present = [term for term in terms if term in joined]
        recordings_with.update(present)

        hits: list[tuple[float, int, int]] = []
        if not terms:
            hits = [(0.0, index, index) for index in range(len(lines))]
        elif len(present) == len(terms):
            hits = [
                (_score(lines[first : last + 1], terms), first, last)
                for first, last in _windows(lines, terms)
            ]
        hits.sort(key=lambda hit: (-hit[0], hit[1]))
        if 0 < limit < len(hits):
            truncated = True
            del hits[limit:]

        recorded, date_source = dates[path]
        nearby = max(0, context)

        def moment(
            score: float,
            first: int,
            last: int,
            *,
            source: Path = path,
            day: date = recorded,
            day_source: str = date_source,
            matched: list[Line] = lines,
            everything: list[Line] = every_line,
            where: list[int] = positions,
            around: int = nearby,
        ) -> Moment:
            begin, end = where[first], where[last] + 1
            return Moment(
                path=source,
                recorded=day,
                date_source=day_source,
                lines=matched[first : last + 1],
                score=score,
                before=everything[max(0, begin - around) : begin],
                after=everything[end : end + around],
            )

        moments.extend(moment(*hit) for hit in hits)
        if not moments and present and len(terms) > 1:
            for index, line in enumerate(lines):
                held = frozenset(term for term in present if term in line.folded)
                if held:
                    partial.append((moment(0.0, index, index), held))
        elif moments:
            partial.clear()
        if 0 < limit <= len(moments):
            _rank(moments)
            truncated = truncated or len(moments) > limit
            del moments[limit:]
            if moments[-1].score >= best_score:
                # Recordings are read newest first, so nothing left can rank higher.
                truncated = truncated or recordings < len(dates)
                break

    match = "all"
    if not moments and partial:
        match = "closest"
        # A word found in few recordings says more than one found in all of them.
        weight = {
            term: math.log((1 + recordings) / (1 + recordings_with[term])) + 0.1 for term in terms
        }
        moments = [
            replace(candidate, score=sum(weight[term] for term in held))
            for candidate, held in partial
        ]
        limit = min(limit, _CLOSEST_LIMIT) if limit > 0 else _CLOSEST_LIMIT
        truncated = len(moments) > limit
    _rank(moments)
    if limit > 0:
        del moments[limit:]
    return SearchResult(match if moments else "none", moments, truncated)


def _rank(moments: list[Moment]) -> None:
    """Best first, then newest, then in the order spoken."""
    moments.sort(
        key=lambda item: (
            -item.score,
            -item.recorded.toordinal(),
            str(item.path),
            item.lines[0].start,
        )
    )


def search_transcripts(
    folder: Path,
    text: str | None = None,
    speaker: str | None = None,
    limit: int = 50,
) -> list[tuple[Path, float, str | None, str]]:
    """Return (file, start, speaker, text) for moments that hold every word."""
    result = find_moments(folder, text=text, speaker=speaker, limit=limit)
    if result.match != "all":
        return []
    return [
        (
            moment.path,
            moment.lines[0].start,
            moment.lines[0].speaker,
            " ".join(line.text for line in moment.lines),
        )
        for moment in result.moments
    ]


def result_document(folder: Path, text: str | None, result: SearchResult) -> dict[str, Any]:
    """The versioned machine-readable form of a search result."""

    def rows(lines: list[Line], *, context: bool) -> list[dict[str, Any]]:
        return [
            {
                "start": line.start,
                "end": line.end,
                "speaker": line.speaker,
                "text": line.text,
                "context": context,
            }
            for line in lines
        ]

    return {
        "schema": QUERY_SCHEMA,
        "folder": str(folder),
        "query": text,
        "match": result.match,
        "truncated": result.truncated,
        "results": [
            {
                "file": moment.path.relative_to(folder).as_posix(),
                "date": moment.recorded.isoformat(),
                "date_source": moment.date_source,
                "start": moment.lines[0].start,
                "end": max(line.end for line in moment.lines),
                "segments": [
                    *rows(moment.before, context=True),
                    *rows(moment.lines, context=False),
                    *rows(moment.after, context=True),
                ],
            }
            for moment in result.moments
        ],
    }


def _print_line(console: Console, line: Line, *, context: bool) -> None:
    row = Text("  ")
    row.append(format_timestamp(line.start), style="dim" if context else "cyan")
    if line.speaker:
        row.append(" " + line.speaker, style="dim" if context else ScribeTheme.SPEAKER)
    row.append(" " + line.text, style="dim" if context else "")
    console.print(row)


def _print_moments(console: Console, folder: Path, result: SearchResult, context: int) -> None:
    by_recording: dict[Path, list[Moment]] = {}
    for moment in result.moments:
        by_recording.setdefault(moment.path, []).append(moment)
    for path, moments in by_recording.items():
        header = Text(str(path.relative_to(folder)), style=ScribeTheme.TEXT_PRIMARY)
        header.append(f"  {moments[0].recorded.isoformat()}", style="dim")
        console.print(header)
        moments.sort(key=lambda item: item.lines[0].start)
        for index, moment in enumerate(moments):
            if index and context > 0:
                console.print()
            for line in moment.before:
                _print_line(console, line, context=True)
            for line in moment.lines:
                _print_line(console, line, context=False)
            for line in moment.after:
                _print_line(console, line, context=True)


def run_query(
    console: Console,
    folder: Path,
    text: str | None = None,
    speaker: str | None = None,
    limit: int = 50,
    since: date | None = None,
    until: date | None = None,
    context: int = 0,
) -> int:
    """Print matches; returns the number shown."""
    if not folder.exists():
        console.print(Text(f"Output folder not found: {folder}", style="yellow"))
        return 0

    result = find_moments(folder, text, speaker, limit, since, until, context)
    if not result.moments:
        json_count = sum(1 for _ in _iter_transcript_documents(folder))
        if json_count == 0:
            message = (
                f"No structured (.json) transcripts found in {folder}. "
                "Pass --folder <dir> or transcribe a file first."
            )
        else:
            message = (
                f"No matching transcript segments in {json_count} transcript(s) under {folder}."
            )
        console.print(Text(message, style="yellow"))
        return 0

    if result.match == "closest":
        console.print(
            Text("No moment holds every word. These are the closest matches.", style="yellow")
        )
    _print_moments(console, folder, result, context)
    if result.truncated and result.match == "all":
        console.print(f"[dim](showing the best {limit} matches; pass --limit 0 for all)[/dim]")
    return len(result.moments)
