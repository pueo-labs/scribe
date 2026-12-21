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
from scribe.utils.platform import get_ffmpeg_path, get_ffprobe_path

logger = get_logger(__name__)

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


def _decodes(source: Path, track: int) -> bool:
    """Whether FFmpeg can read this track; phones add tracks it has no decoder for."""
    ffmpeg = get_ffmpeg_path()
    if ffmpeg is None:
        return False
    command = [str(ffmpeg), "-v", "error", "-nostdin", "-i", str(source.resolve())]
    command += ["-map", f"0:a:{track}", "-t", "0.5", "-f", "null", "-"]
    try:
        result = subprocess.run(  # noqa: S603 - trusted local ffmpeg binary
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Could not test audio track %s of %s: %s", track + 1, source.name, error)
        return False
    return result.returncode == 0


def tracks_to_mix(source: Path) -> list[int]:
    """Tracks that belong in one mix, or an empty list when the first track is enough.

    Tracks with no declared language are parts of one recording. A declared
    language marks a dub or commentary, which must not be mixed over the main track.
    """
    languages = audio_track_languages(source)
    if len(languages) < 2 or any(languages):
        return []
    readable = [track for track in range(len(languages)) if _decodes(source, track)]
    return [] if readable in ([], [0]) else readable


def mix_recording_tracks(source: Path, output: Path) -> bool:
    """Write one mix of a recording's separate tracks; False when none is needed."""
    tracks = tracks_to_mix(source)
    if not tracks:
        return False
    from scribe.core.converter import Converter

    Converter().combine_audio_tracks(source, output, tracks)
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

    tracks = tracks_to_mix(source)
    unreadable = len(languages) - (len(tracks) or 1)
    if unreadable:
        console.print(
            f"[yellow]FFmpeg cannot read {unreadable} of the {len(languages)} audio tracks in "
            f"{escape(source.name)}. Speech found only there is not transcribed.[/yellow]"
        )
    if not tracks:
        return source
    console.print(
        f"[cyan]Combining {len(tracks)} audio tracks so every voice is transcribed...[/cyan]"
    )
    output = output_for(source, "_converted.wav")
    return output if mix_recording_tracks(source, output) else source
