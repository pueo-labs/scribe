"""Make every recorded audio track reach transcription.

OBS can store the microphone and desktop audio as separate tracks. Decoders read
one track by default, so the other speaker would be missing from a transcript
that still looks complete.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.markup import escape

from scribe.utils.logging import get_logger
from scribe.utils.platform import MEDIA_INPUT_OPTIONS, get_ffmpeg_path, get_ffprobe_path

logger = get_logger(__name__)

_UNDECLARED_LANGUAGES = {"", "und"}
_GENERIC_NAME = re.compile(
    r"(track|audio|simple|adv).*\d|.*handler|core media audio", re.IGNORECASE
)


def _audio_track_tags(path: Path) -> list[dict[str, Any]]:
    """Return the container tags of each audio track."""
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
                "stream=index:stream_tags=language,title,handler_name",
                "-of",
                "json",
                *MEDIA_INPUT_OPTIONS,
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
    return [stream.get("tags") or {} for stream in streams]


def audio_track_languages(path: Path) -> list[str]:
    """Return one declared language (or an empty string) for each audio track."""
    languages = [str(tags.get("language", "")).lower() for tags in _audio_track_tags(path)]
    return ["" if value in _UNDECLARED_LANGUAGES else value for value in languages]


def track_name_options(path: Path) -> list[str]:
    """FFmpeg options that carry OBS track names into MP4, which has no title field."""
    import av

    try:
        with av.open(str(path), metadata_errors="ignore") as container:
            titles = [stream.metadata.get("title", "") for stream in container.streams.audio]
    except (OSError, ValueError, av.FFmpegError) as error:
        logger.warning("Could not read track names in %s: %s", path.name, error)
        return []
    return [
        option
        for index, title in enumerate(titles)
        if title.strip()
        for option in (f"-metadata:s:a:{index}", f"handler_name={title.strip()}")
    ]


def audio_track_names(path: Path, tracks: list[int]) -> list[str]:
    """Names for speaker labels: the track name set in OBS, or "Track 1" and so on."""
    tags = _audio_track_tags(path)
    names: list[str] = []
    for track in tracks:
        own = tags[track] if track < len(tags) else {}
        title = str(own.get("title") or own.get("handler_name") or "")
        name = " ".join(re.sub(r"[^\w\s'().&-]", " ", title).split())[:40].strip()
        if not name or _GENERIC_NAME.fullmatch(name) or name in names:
            name = f"Track {track + 1}"
        names.append(name)
    return names


def _decodes(source: Path, track: int) -> bool:
    """Whether FFmpeg can read this track; phones add tracks it has no decoder for."""
    ffmpeg = get_ffmpeg_path()
    if ffmpeg is None:
        return False
    command = [str(ffmpeg), "-v", "error", "-nostdin", *MEDIA_INPUT_OPTIONS]
    command += ["-i", str(source.resolve())]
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
