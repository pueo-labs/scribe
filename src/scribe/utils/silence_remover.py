"""
Silence removal utility for cleaning up long recordings.

Useful for recordings left running overnight or with long pauses.
"""

import logging
import math
import re
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SILENCE_THRESHOLD_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:dB)?$", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"^(?:\d+:)?(?:\d+:)?\d+(?:\.\d+)?$")
_FFMPEG_CLEAN_TIMEOUT_SECONDS = 3600


def _validate_silence_threshold(value: str) -> str:
    cleaned = str(value).strip()
    if not _SILENCE_THRESHOLD_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid silence_threshold '{value}'; expected numeric value like '-50dB' or '0.01'"
        )
    return cleaned


def _validate_silence_duration(value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"silence_duration must be a positive finite number, got {value!r}")
    return float(value)


def _validate_timestamp(value: str, *, field_name: str) -> str:
    cleaned = str(value).strip()
    if not _TIMESTAMP_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid {field_name} '{value}'; expected HH:MM:SS, MM:SS, or seconds")
    return cleaned


def _ffmpeg() -> str:
    """Resolve ffmpeg to a full path (matching the converter) to avoid PATH hijack."""
    from scribe.utils.platform import get_ffmpeg_path

    resolved = get_ffmpeg_path()
    return str(resolved) if resolved else "ffmpeg"


_MULTITRACK_SUFFIXES = {".mkv", ".mka", ".mp4", ".m4v", ".m4a", ".mov", ".webm", ".avi", ".ts"}
_AUDIO_CODECS = {
    ".wav": ["pcm_s16le"],
    ".flac": ["flac"],
    ".mp3": ["libmp3lame", "-b:a", "192k"],
    ".ogg": ["libvorbis", "-q:a", "5"],
    ".opus": ["libopus", "-b:a", "128k"],
    ".webm": ["libopus", "-b:a", "128k"],
    **{
        suffix: ["aac", "-b:a", "192k"]
        for suffix in (".m4a", ".mp4", ".m4v", ".mov", ".mkv", ".aac")
    },
}


def remove_silence(
    input_path: Path,
    output_path: Path | None = None,
    silence_threshold: str = "-50dB",
    silence_duration: float = 2.0,
    keep_silence: float = 0.5,
) -> Path:
    """
    Write the audio of a recording with long silences cut out.

    The result is audio only and shorter than the source, so its times no longer match
    the original. Video cannot follow the cuts. Separate recording tracks are mixed.

    This uses a simple but effective approach: the silenceremove filter
    which reduces silent sections. While it doesn't physically cut out
    the silence (file duration stays the same), it makes silent sections
    nearly inaudible, which is perfect for transcription since Whisper
    will skip over the silent parts anyway.

    Args:
        input_path: Path to input audio/video file
        output_path: Path for output file (default: input_cleaned.ext)
        silence_threshold: Volume threshold for silence (default: -50dB)
        silence_duration: Minimum duration of silence to remove in seconds (default: 2.0)
        keep_silence: Amount of silence to keep at cuts in seconds (default: 0.5)

    Returns:
        Path to cleaned file

    Note:
        The output file will have the same duration as the input, but silent
        sections will be reduced to near-silence. This is ideal for transcription
        as Whisper will process it much faster by skipping the silent parts.

    Example:
        >>> clean_file = remove_silence(Path("long_recording.mp4"))
        >>> print(f"Cleaned file: {clean_file}")
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    threshold = _validate_silence_threshold(silence_threshold)
    duration = _validate_silence_duration(silence_duration)

    # Default output path
    if output_path is None:
        suffix = input_path.suffix if input_path.suffix.lower() in _AUDIO_CODECS else ".m4a"
        output_path = input_path.parent / f"{input_path.stem}_cleaned{suffix}"
    if output_path.resolve() == input_path.resolve():
        raise ValueError("The cleaned file cannot replace the original")
    codec = _AUDIO_CODECS.get(output_path.suffix.lower())
    if codec is None:
        raise ValueError(
            f"Cannot write {output_path.suffix or 'a file without an extension'}; "
            f"use one of: {', '.join(_AUDIO_CODECS)}"
        )

    logger.info(f"Removing silence from: {input_path.name}")
    logger.info(f"Threshold: {threshold}, Min duration: {duration}s")

    filter_complex = (
        f"silenceremove="
        f"start_periods=1:"
        f"start_threshold={threshold}:"
        f"start_duration={duration}:"
        f"stop_periods=-1:"
        f"stop_threshold={threshold}:"
        f"stop_duration={duration}:"
        f"detection=peak"
    )

    from scribe.core.audio_tracks import tracks_to_mix
    from scribe.utils.platform import MEDIA_INPUT_OPTIONS

    tracks = tracks_to_mix(input_path)
    if tracks:
        pads = "".join(f"[0:a:{track}]" for track in tracks)
        mix = f"{pads}amix=inputs={len(tracks)}:duration=longest:normalize=0"
        filters = [
            "-filter_complex",
            f"{mix},alimiter=limit=0.95:level=disabled,{filter_complex}[out]",
            "-map",
            "[out]",
        ]
    else:
        filters = ["-map", "0:a:0", "-af", filter_complex]

    cmd = [
        _ffmpeg(),
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        *MEDIA_INPUT_OPTIONS,
        "-i",
        str(input_path),
        *filters,
        "-vn",
        "-c:a",
        *codec,
        "-y",  # Overwrite output file
        str(output_path),
    ]

    try:
        logger.info("Running FFmpeg silence removal...")
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=_FFMPEG_CLEAN_TIMEOUT_SECONDS,
        )

        logger.info(f"Silence removed successfully: {output_path}")
        return output_path

    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed: {e.stderr}")
        raise RuntimeError(f"Failed to remove silence: {e.stderr}")
    except FileNotFoundError:
        raise RuntimeError(
            "FFmpeg not found. Please install FFmpeg:\n"
            "  Windows: choco install ffmpeg\n"
            "  macOS: brew install ffmpeg\n"
            "  Linux: apt-get install ffmpeg"
        )


def analyze_silence(
    input_path: Path, silence_threshold: str = "-50dB", silence_duration: float = 2.0
) -> dict[str, Any]:
    """
    Analyze how much silence is in a file without removing it.

    Args:
        input_path: Path to audio/video file
        silence_threshold: Volume threshold for silence
        silence_duration: Minimum duration to count as silence

    Returns:
        Dictionary with analysis results
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    threshold = _validate_silence_threshold(silence_threshold)
    duration = _validate_silence_duration(silence_duration)

    logger.info(f"Analyzing silence in: {input_path.name}")

    from scribe.utils.platform import MEDIA_INPUT_OPTIONS

    # Use silencedetect filter to analyze
    cmd = [
        _ffmpeg(),
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        *MEDIA_INPUT_OPTIONS,
        "-i",
        str(input_path),
        "-af",
        f"silencedetect=noise={threshold}:d={duration}",
        "-f",
        "null",
        "-",
    ]

    try:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,  # Don't raise on non-zero exit (expected for analysis)
            timeout=_FFMPEG_CLEAN_TIMEOUT_SECONDS,
        )

        # Parse silence periods from stderr
        stderr = result.stderr
        silence_starts = []
        silence_ends = []

        for line in stderr.split("\n"):
            if "silence_start" in line:
                try:
                    time = float(line.split("silence_start: ")[1].split()[0])
                    silence_starts.append(time)
                except (IndexError, ValueError):
                    pass
            elif "silence_end" in line:
                try:
                    time = float(line.split("silence_end: ")[1].split()[0])
                    silence_ends.append(time)
                except (IndexError, ValueError):
                    pass

        # Calculate total silence
        total_silence = 0.0
        silence_periods: list[dict[str, float]] = []
        for start, end in zip(silence_starts, silence_ends, strict=False):
            duration = end - start
            total_silence += duration
            silence_periods.append({"start": start, "end": end, "duration": duration})

        return {
            "total_silence_seconds": total_silence,
            "total_silence_minutes": total_silence / 60,
            "silence_periods": len(silence_periods),
            "periods": silence_periods,
        }

    except FileNotFoundError:
        raise RuntimeError("FFmpeg not found. Please install FFmpeg.")


def trim_file(
    input_path: Path,
    output_path: Path | None = None,
    end_time: str | None = None,
    start_time: str = "00:00:00",
) -> Path:
    """
    Trim audio/video file to a specific time range.

    Args:
        input_path: Path to input audio/video file
        output_path: Path for output file (default: input_trimmed.ext)
        end_time: End time in format HH:MM:SS or seconds (e.g., "01:42:00" or "6120")
        start_time: Start time in format HH:MM:SS (default: "00:00:00")

    Returns:
        Path to trimmed file

    Example:
        >>> # Trim to first 1.7 hours
        >>> trimmed = trim_file(Path("long.mp4"), end_time="01:42:00")
        >>> # Or use seconds
        >>> trimmed = trim_file(Path("long.mp4"), end_time="6120")
    """
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if not end_time:
        raise ValueError("end_time is required")

    safe_start = _validate_timestamp(start_time, field_name="start_time")
    safe_end = _validate_timestamp(end_time, field_name="end_time")

    # Default output path
    if output_path is None:
        output_path = input_path.parent / f"{input_path.stem}_trimmed{input_path.suffix}"

    logger.info(f"Trimming file: {input_path.name}")
    logger.info(f"Time range: {safe_start} to {safe_end}")

    from scribe.utils.platform import MEDIA_INPUT_OPTIONS

    # Seeking to zero after the input drops the first seconds of video with B-frames.
    seek = ["-ss", safe_start]
    from_start = not safe_start.strip("0:.")
    every_track = ["-map", "0:v?", "-map", "0:a?", "-map", "0:s?"]
    cmd = [
        _ffmpeg(),
        "-nostdin",
        "-protocol_whitelist",
        "file,pipe",
        *(seek if from_start else []),
        *MEDIA_INPUT_OPTIONS,
        "-i",
        str(input_path),
        *([] if from_start else seek),
        "-to",
        safe_end,
        # FFmpeg otherwise keeps one audio track of a recording that has several. Audio
        # formats that hold a single track are left to its own choice.
        *(every_track if output_path.suffix.lower() in _MULTITRACK_SUFFIXES else []),
        "-c",
        "copy",  # Copy without re-encoding (fast!)
        "-y",  # Overwrite output file
        str(output_path),
    ]

    try:
        logger.info("Running FFmpeg trim...")
        subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=True,
            timeout=_FFMPEG_CLEAN_TIMEOUT_SECONDS,
        )

        logger.info(f"File trimmed successfully: {output_path}")
        return output_path

    except subprocess.CalledProcessError as e:
        logger.error(f"FFmpeg failed: {e.stderr}")
        raise RuntimeError(f"Failed to trim file: {e.stderr}")
    except FileNotFoundError:
        raise RuntimeError("FFmpeg not found. Please install FFmpeg.")
