"""
Structured output writers for the Transcript model.

These serialize a ``Transcript`` (models/transcript.py) into machine-readable and
subtitle formats so a transcript is ingestible by other tools and queryable. The
plain ``.txt`` produced by the transcription backends is unchanged; these are
additional artifacts written alongside it.

Formats:
- ``json``: the full structured transcript (segments, speakers, provenance).
- ``vtt`` / ``srt``: subtitle cues with timestamps and speaker prefixes.
- ``md``: Markdown with a YAML frontmatter block of metadata.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scribe.models.transcript import Transcript
from scribe.utils.safe_write import atomic_write

JSON_SCHEMA = "scribe.transcript/v1"

# Formats this module can produce (besides the always-written plain "txt").
SUPPORTED_FORMATS = ("txt", "json", "vtt", "srt", "md")


def _clock(seconds: float, *, millis_sep: str) -> str:
    """HH:MM:SS<sep>mmm timestamp; ``,`` for SRT, ``.`` for VTT."""
    seconds = max(0.0, seconds)
    total_ms = round(seconds * 1000)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{millis_sep}{ms:03d}"


def transcript_to_dict(transcript: Transcript) -> dict[str, Any]:
    """The JSON-serializable representation of a transcript."""
    segments_data: list[dict[str, Any]] = []
    for s in transcript.segments:
        seg_dict: dict[str, Any] = {
            "start": round(s.start, 3),
            "end": round(s.end, 3),
            "text": s.text.strip(),
            "speaker": s.speaker,
            "confidence": s.confidence,
        }
        if s.words is not None:
            seg_dict["words"] = [
                {
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "text": w.text,
                    "speaker": w.speaker,
                    "confidence": w.confidence,
                }
                for w in s.words
            ]
        segments_data.append(seg_dict)

    return {
        "schema": JSON_SCHEMA,
        "language": transcript.language,
        "duration": transcript.duration,
        "backend": transcript.backend,
        "model": transcript.model,
        "speakers": transcript.speakers,
        "metadata": transcript.metadata,
        "segments": segments_data,
    }


def write_json(transcript: Transcript, path: Path) -> Path:
    return atomic_write(
        path,
        json.dumps(transcript_to_dict(transcript), indent=2, ensure_ascii=False) + "\n",
    )


def write_vtt(transcript: Transcript, path: Path) -> Path:
    lines = ["WEBVTT", ""]
    for segment in transcript.segments:
        text = segment.text.strip()
        if not text:
            continue
        lines.append(
            f"{_clock(segment.start, millis_sep='.')} --> {_clock(segment.end, millis_sep='.')}"
        )
        speaker = transcript.speaker_name(segment.speaker)
        lines.append(f"<v {speaker}>{text}" if speaker else text)
        lines.append("")
    return atomic_write(path, "\n".join(lines))


def write_srt(transcript: Transcript, path: Path) -> Path:
    lines: list[str] = []
    index = 1
    for segment in transcript.segments:
        text = segment.text.strip()
        if not text:
            continue
        lines.append(str(index))
        lines.append(
            f"{_clock(segment.start, millis_sep=',')} --> {_clock(segment.end, millis_sep=',')}"
        )
        speaker = transcript.speaker_name(segment.speaker)
        lines.append(f"{speaker}: {text}" if speaker else text)
        lines.append("")
        index += 1
    return atomic_write(path, "\n".join(lines))


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    # JSON strings are valid YAML double-quoted scalars. Quoting every string keeps
    # values such as "null", dates, and numeric-looking identifiers as strings and
    # correctly escapes control characters without maintaining a partial YAML parser.
    return json.dumps(str(value), ensure_ascii=False)


def write_markdown(transcript: Transcript, path: Path, extra: dict[str, Any] | None = None) -> Path:
    """Markdown with a YAML frontmatter block, then speaker-turned body."""
    front: dict[str, Any] = {
        "backend": transcript.backend,
        "model": transcript.model,
        "language": transcript.language,
        "duration": transcript.duration,
        "speakers": transcript.speakers,
    }
    if extra:
        front.update(extra)

    lines = ["---"]
    for key, value in front.items():
        if isinstance(value, list):
            rendered = ", ".join(_yaml_scalar(v) for v in value)
            lines.append(f"{key}: [{rendered}]")
        else:
            lines.append(f"{key}: {_yaml_scalar(value)}")
    lines.append("---")
    lines.append("")

    for speaker, turn in transcript.iter_speaker_turns():
        text = " ".join(s.text.strip() for s in turn if s.text.strip())
        if not text:
            continue
        name = transcript.speaker_name(speaker)
        lines.append(f"**{name}:** {text}" if name else text)
        lines.append("")

    return atomic_write(path, "\n".join(lines))


_WRITERS = {"json": write_json, "vtt": write_vtt, "srt": write_srt, "md": write_markdown}
STRUCTURED_FORMAT_LABELS = {
    "json": "JSON",
    "vtt": "VTT",
    "srt": "SRT",
    "md": "Markdown",
}


def validate_output_formats(raw: str | None) -> list[str]:
    """Parse and validate a comma-separated list of transcript output formats.

    Accepts ``json``, ``vtt``, ``srt``, ``md``, and ``txt`` (plain text is always
    written). Empty items are ignored. Raises ``ValueError`` for any unknown format.
    """
    if raw is None:
        return []
    formats = [item.strip().lower() for item in str(raw).split(",") if item.strip()]
    unknown = [fmt for fmt in dict.fromkeys(formats) if fmt not in SUPPORTED_FORMATS]
    if unknown:
        bad = ", ".join(unknown)
        allowed = ", ".join(_WRITERS)
        raise ValueError(f"Unknown format: {bad}. Choose from: {allowed}")
    return list(dict.fromkeys(formats))


def write_formats(transcript: Transcript, txt_path: Path, formats: list[str]) -> list[Path]:
    """Write the requested formats next to ``txt_path``. Returns the paths written.

    ``txt`` is ignored here (the backends already wrote it). Unknown formats are skipped.
    """
    written: list[Path] = []
    for fmt in formats:
        writer = _WRITERS.get(fmt.lower())
        if writer is None:
            continue
        out = txt_path.with_suffix(f".{fmt.lower()}")
        written.append(writer(transcript, out))
    return written
