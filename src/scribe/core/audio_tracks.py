"""Make every recorded audio track reach transcription.

OBS can store the microphone and desktop audio as separate tracks. Decoders read
one track by default, so the other speaker would be missing from a transcript
that still looks complete.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.markup import escape

from scribe.utils.logging import get_logger
from scribe.utils.platform import get_ffprobe_path

logger = get_logger(__name__)

MIXED_TRACKS_SUFFIX = "_converted.wav"
_UNDECLARED_LANGUAGES = {"", "und"}


def audio_track_languages(path: Path) -> list[str]:
    """Return one declared language (or an empty string) for each audio track."""
    ffprobe = get_ffprobe_path()
    if ffprobe is None:
        return []
    try:
        result = subprocess.run(  # noqa: S603 - trusted local ffprobe binary
            [
                str(ffprobe),
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index:stream_tags=language",
                "-of",
                "json",
                "--",
                str(path.resolve()),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        streams = json.loads(result.stdout or "{}").get("streams") or []
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        logger.warning("Could not count audio tracks in %s: %s", path.name, error)
        return []
    languages = [str((stream.get("tags") or {}).get("language", "")).lower() for stream in streams]
    return ["" if value in _UNDECLARED_LANGUAGES else value for value in languages]


def mix_recording_tracks(source: Path, output: Path) -> bool:
    """Write one mix of a recording's separate tracks; False when none is needed.

    Tracks with no declared language are parts of one recording. A declared
    language marks a dub or commentary, which must not be mixed over the main track.
    """
    languages = audio_track_languages(source)
    if len(languages) < 2 or any(languages):
        return False
    from scribe.core.converter import Converter

    Converter().combine_audio_tracks(source, output, track_count=len(languages))
    return True


def combine_recording_tracks(
    source: Path, output_for: Callable[[Path, str], Path], console: Any
) -> Path:
    """Return media whose first audio track holds every voice, and report the choice."""
    languages = audio_track_languages(source)
    if len(languages) < 2:
        return source
    if any(languages):
        first = f" ({languages[0]})" if languages[0] else ""
        console.print(
            f"[yellow]{escape(source.name)} has {len(languages)} audio tracks with language "
            f"labels. Only the first{escape(first)} is transcribed.[/yellow]"
        )
        return source

    console.print(
        f"[cyan]Combining {len(languages)} audio tracks so every voice is transcribed...[/cyan]"
    )
    output = output_for(source, MIXED_TRACKS_SUFFIX)
    return output if mix_recording_tracks(source, output) else source
