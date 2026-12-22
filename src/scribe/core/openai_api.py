"""
OpenAI API transcription module with chunking and bug fixes.

This module provides cloud-based transcription using OpenAI's API with:
- Audio standardization (phase-safe mono, 16kHz)
- Silence-based chunking with duration cap
- Exponential backoff retry logic
- CRITICAL FIX: Proper text concatenation and file flushing
"""

import importlib
import math
import random
import re
import subprocess
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    OpenAI,
    OpenAIError,
    RateLimitError,
)
from pydub import AudioSegment
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

from scribe.core.converter import FRONTEND_OPENAI_CHUNKED
from scribe.exceptions import APIError, CircuitBreakerOpen, TranscriptionError
from scribe.models.transcript import Transcript, TranscriptSegment
from scribe.providers.openai_models import (
    TRANSCRIBE_MODEL,
    RetiredModelError,
    audio_transcription_fields,
)
from scribe.utils.api_resilience import (
    ensure_api_circuit_closed,
    record_api_failure,
    record_api_success,
)
from scribe.utils.audio import (
    get_audio_duration,
)
from scribe.utils.costs import estimate_audio_cost_usd
from scribe.utils.files import (
    default_transcript_path,
    extract_date_from_filename,
    format_date,
    format_duration_minutes,
    verify_file_content,
)
from scribe.utils.logging import console, get_logger
from scribe.utils.platform import MEDIA_INPUT_OPTIONS, get_ffmpeg_path
from scribe.utils.resilience import retry_backoff_seconds
from scribe.utils.resource_limits import reject_linked_media
from scribe.utils.safe_write import atomic_write

logger = get_logger(__name__)
_MP3_DURATION_MARGIN_MS = 250
_OVERLAP_TOKEN_EDGE_RE = re.compile(r"^\W+|\W+$", re.UNICODE)


# OpenAI has an undocumented limit of about 1400 seconds per file; leave a margin.
SPLIT_ABOVE_SECONDS = 1300


def splits_long_audio(path: Path) -> bool:
    """Whether this file is sent in parts, so its total size does not matter."""
    duration = get_audio_duration(path)
    return duration is not None and duration > SPLIT_ABOVE_SECONDS


@dataclass(frozen=True)
class ChunkPlan:
    """Planned audio slice and boundary metadata for one client-side chunk."""

    index: int
    path: Path
    start_ms: int
    end_ms: int
    hard_cut_before: bool = False
    hard_cut_after: bool = False


def _format_clock_ms(ms: int) -> str:
    """Format milliseconds as HH:MM:SS for user-facing missing-range messages."""
    total_seconds = max(0, round(ms / 1000))
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _normalize_overlap_token(token: str) -> str:
    return _OVERLAP_TOKEN_EDGE_RE.sub("", token).casefold()


def _deduplicate_overlap(previous_text: str, next_text: str, *, max_overlap_words: int = 12) -> str:
    """Drop duplicated boundary words at a hard-cut overlap between adjacent chunks."""
    prev_words = previous_text.split()
    next_words = next_text.split()
    if not prev_words or not next_words:
        return next_text.strip()

    prev_norm = [_normalize_overlap_token(word) for word in prev_words]
    next_norm = [_normalize_overlap_token(word) for word in next_words]
    limit = min(len(prev_norm), len(next_norm), max_overlap_words)
    for overlap_len in range(limit, 0, -1):
        suffix = prev_norm[-overlap_len:]
        if not any(suffix):
            continue
        if suffix == next_norm[:overlap_len]:
            return " ".join(next_words[overlap_len:]).strip()
    return next_text.strip()


def _join_chunk_texts(
    texts: Sequence[str], *, hard_cut_boundaries: Sequence[bool] | None = None
) -> list[tuple[int, str]]:
    """Remove hard-cut overlap and return ``(input index, text)`` for what remains.

    The index keeps each text with its own time range when a chunk is dropped
    because it only repeated the end of the previous one.
    """
    cleaned: list[tuple[int, str]] = []
    previous_text = ""
    for idx, raw_text in enumerate(texts):
        text = raw_text.strip()
        if not text:
            # The words before a silent part do not overlap the words after it.
            previous_text = ""
            continue
        if (
            idx > 0
            and previous_text
            and hard_cut_boundaries is not None
            and idx - 1 < len(hard_cut_boundaries)
            and hard_cut_boundaries[idx - 1]
        ):
            text = _deduplicate_overlap(previous_text, text)
        if text:
            cleaned.append((idx, text))
            previous_text = text
    return cleaned


def _bounded_chunk_endpoints(
    candidate_points_ms: Iterable[int], *, duration_ms: int, cap_ms: int
) -> list[int]:
    """Return balanced chunk endpoints with every interval bounded by ``cap_ms``."""
    if duration_ms <= 0:
        raise ValueError("duration_ms must be positive")
    if cap_ms < 2:
        raise ValueError("cap_ms must be at least 2")
    if duration_ms <= cap_ms:
        return [duration_ms]

    candidates = sorted({point for point in candidate_points_ms if 0 < point < duration_ms})
    total_chunks = math.ceil(duration_ms / cap_ms)
    endpoints: list[int] = []
    chunk_start_ms = 0

    for step in range(total_chunks - 1):
        chunks_left = total_chunks - step
        remaining_ms = duration_ms - chunk_start_ms
        ideal_len = remaining_ms // chunks_left
        target_ms = chunk_start_ms + ideal_len

        hard_high = chunk_start_ms + cap_ms
        max_tail = (chunks_left - 1) * cap_ms
        hard_low = max(chunk_start_ms + 1, max(0, duration_ms - max_tail))

        slack = min(cap_ms - ideal_len, ideal_len // 2)
        low = max(hard_low, max(0, target_ms - slack))
        high = min(hard_high, target_ms + slack)

        in_window = [point for point in candidates if low <= point <= high]
        if in_window:
            chunk_end_ms = min(in_window, key=lambda point: (abs(point - target_ms), point))
        else:
            chunk_end_ms = target_ms

        endpoints.append(chunk_end_ms)
        chunk_start_ms = chunk_end_ms

    endpoints.append(duration_ms)
    return endpoints


def _load_native_audio_core() -> Any:
    """Load the optional native audio accelerator."""
    return importlib.import_module("scribe_audio_core")


class OpenAITranscriber:
    """
    OpenAI API-based transcription with chunking for large files.

    This class handles:
    - Audio standardization to optimal format
    - Chunking large files to stay under API limits
    - Retry logic with exponential backoff
    - Proper text concatenation (fixes blank file bug)
    """

    def __init__(
        self,
        api_key: str,
        model: str = TRANSCRIBE_MODEL,
        use_server_chunking: bool = True,
        *,
        language: str | None = None,
    ):
        """
        Initialize OpenAI transcriber.

        Args:
            api_key: OpenAI API key
            model: Model to use (default: gpt-transcribe)
            use_server_chunking: Use OpenAI's server-side chunking (recommended)
        """
        self.api_key = api_key
        self.model = model
        self.use_server_chunking = use_server_chunking
        self.language = language
        self.client = OpenAI(api_key=api_key)
        # Structured transcript from the most recent transcription, for reuse by the
        # structured-output writers without re-parsing the rendered text.
        self.last_transcript: Transcript | None = None
        self._last_chunk_plans: list[ChunkPlan] = []
        self._last_chunk_auth_error: str | None = None

        logger.debug(f"Initialized OpenAI transcriber with model: {model}")

    def transcribe_with_server_chunking(
        self, audio_path: Path, output_path: Path, prompt: str | None = None
    ) -> Path:
        """
        Transcribe using OpenAI's server-side chunking (2025 best practice).

        This method uses chunking_strategy="auto" to let OpenAI handle
        long audio files server-side using Voice Activity Detection.

        Args:
            audio_path: Path to audio file
            output_path: Path for output transcript
            prompt: Optional glossary/prompt

        Returns:
            Path to transcript file
        """
        logger.info(f"Using server-side chunking for: {audio_path.name}")

        try:
            with open(audio_path, "rb") as audio_file:
                logger.info(f"Uploading to OpenAI ({self.model})...")

                params: dict[str, Any] = {"model": self.model, "file": audio_file}
                params.update(
                    audio_transcription_fields(
                        self.model,
                        language=self.language,
                        prompt=prompt,
                        include_chunking=True,
                    )
                )

                try:
                    transcript_response = cast(Any, self.client.audio.transcriptions).create(
                        **params
                    )
                except OpenAIError as api_error:
                    # If chunking_strategy fails, retry without it
                    if "chunking_strategy" in str(api_error) and "chunking_strategy" in params:
                        logger.warning("chunking_strategy not supported, retrying without it...")
                        del params["chunking_strategy"]
                        audio_file.seek(0)
                        transcript_response = cast(Any, self.client.audio.transcriptions).create(
                            **params
                        )
                    else:
                        raise

            # Extract text and format with speaker labels if available
            logger.info("Processing transcription response...")

            # Format the output, and keep the structured transcript for downstream writers.
            formatted_text = self._format_transcript_response(transcript_response, audio_path)
            self.last_transcript = self._response_to_transcript(transcript_response)

            # Write output
            logger.info(f"Writing transcript to: {output_path}")
            atomic_write(output_path, formatted_text, private=False)

            # Verify output
            verify_file_content(output_path, min_size=10)
            logger.info(f"Transcription verified: {output_path.name}")

            # Log exact cost if possible
            duration_sec = get_audio_duration(audio_path)
            if duration_sec:
                cost = estimate_audio_cost_usd(self.model, duration_sec)
                if cost is not None:
                    logger.info(f"API Cost: ${cost:.4f} ({(duration_sec / 60):.1f}m at $0.006/m)")

            return output_path

        except RetiredModelError as e:
            raise TranscriptionError(
                str(e),
                context={"audio_file": audio_path.name, "model": self.model},
            ) from e
        except AuthenticationError as e:
            raise APIError(
                "OpenAI API authentication failed",
                context={"error": str(e)},
            )
        except OpenAIError as e:
            error_msg = str(e)
            # Check for duration limit error - retry with client-side chunking
            if "longer than" in error_msg and "seconds" in error_msg:
                logger.warning("Hit OpenAI duration limit, retrying with client-side chunking...")
                self.use_server_chunking = False
                return self.transcribe(audio_path, output_path, prompt)

            raise TranscriptionError(
                f"OpenAI transcription failed: {error_msg}",
                context={"audio_file": audio_path.name, "phase": "transcription"},
            )
        except OSError as e:
            raise TranscriptionError(
                f"File operation failed during API transcription: {e}",
                context={"audio_file": audio_path.name, "phase": "transcription"},
            )

    def _format_transcript_response(self, response: Any, audio_path: Path) -> str:
        """
        Format transcription response with header and speaker labels.

        Args:
            response: OpenAI API response (string if response_format="text", object if "json")
            audio_path: Original audio file path

        Returns:
            Formatted transcript text
        """
        # Extract metadata
        meeting_name = audio_path.stem
        for suffix in ["_16k_mono", "_standardized", "_converted"]:
            meeting_name = meeting_name.replace(suffix, "")

        date_str = extract_date_from_filename(audio_path.name)
        formatted_date = format_date(date_str) if date_str else "Unknown"

        # Get duration if available
        duration_str = "Unknown"
        raw_duration = getattr(response, "duration", None)
        if isinstance(raw_duration, int | float) and math.isfinite(raw_duration):
            duration_str = format_duration_minutes(int(raw_duration))

        # Build header
        lines = [
            f"Meeting: {meeting_name}",
            f"Date: {formatted_date}",
            f"Duration: {duration_str}",
            "",
            "─" * 80,
            "",
        ]

        # Handle different response formats defensively
        if isinstance(response, str):
            # response_format="text" returns a plain string
            lines.append(response.strip())
        elif (segments := self._extract_segments(response)) is not None and segments:
            # diarized_json: one line per speaker turn, consecutive fragments merged.
            for segment in segments:
                timestamp = self._format_timestamp(segment.start)
                if segment.speaker:
                    lines.append(f"[{timestamp}] {segment.speaker}: {segment.text}")
                else:
                    lines.append(f"[{timestamp}] {segment.text}")
                lines.append("")
        elif hasattr(response, "text"):
            # response_format="json" or "verbose_json" with simple text
            lines.append(response.text.strip())
        else:
            # Fallback - convert to string
            logger.warning(f"Unexpected response format: {type(response)}")
            lines.append(str(response).strip())

        return "\n".join(lines)

    def _response_to_transcript(self, response: Any) -> Transcript:
        """Build the structured Transcript from an API response.

        Mirrors the extraction in _format_transcript_response but yields typed
        segments (with speaker labels) instead of rendered lines.
        """
        duration: float | None = None
        raw_duration = getattr(response, "duration", None)
        if isinstance(raw_duration, int | float):
            duration = float(raw_duration)

        returned_language = getattr(response, "language", None)
        if not isinstance(returned_language, str) or not returned_language:
            returned_language = _language_code(getattr(response, "languages", None))
        language = returned_language if isinstance(returned_language, str) else self.language
        language_metadata = {
            "language_mode": "forced" if self.language is not None else "provider automatic",
            "requested_language": self.language,
            "detected_language": language if self.language is None else None,
            "language_probability": None,
            "language_confidence_support": "not exposed by this response format",
        }

        segments: list[TranscriptSegment] = []
        if isinstance(response, str):
            text = response.strip()
            if text:
                segments.append(TranscriptSegment(start=0.0, end=duration or 0.0, text=text))
            return Transcript(
                segments=segments,
                duration=duration,
                backend="openai",
                model=self.model,
                language=language,
                metadata=language_metadata,
            )

        # Try the diarized/segmented shape, falling back to a plain text blob the same
        # way the renderer does, so a malformed response never crashes.
        segments = self._extract_segments(response) or []

        if not segments:
            blob = getattr(response, "text", None)
            text = str(blob).strip() if blob else ""
            if text:
                segments.append(TranscriptSegment(start=0.0, end=duration or 0.0, text=text))

        return Transcript(
            segments=segments,
            duration=duration,
            backend="openai",
            model=self.model,
            language=language,
            metadata=language_metadata,
        )

    #: Consecutive same-speaker fragments closer than this merge into one turn.
    _MERGE_GAP_SECONDS = 2.0

    def _extract_segments(self, response: Any) -> list[TranscriptSegment] | None:
        """Typed segments from a segmented response, merged into speaker turns.

        The diarize model returns short fragments ("Good morning," / "everyone.").
        Consecutive fragments from the same speaker separated by a short gap merge
        into one readable turn. Returns None when the response is malformed.
        """
        segments: list[TranscriptSegment] = []
        try:
            for segment in getattr(response, "segments", None) or []:
                if isinstance(segment, dict):
                    start = float(segment.get("start", 0) or 0)
                    end = float(segment.get("end", start) or start)
                    text = str(segment.get("text", "")).strip()
                    speaker = segment.get("speaker")
                else:
                    start = float(getattr(segment, "start", 0) or 0)
                    end = float(getattr(segment, "end", start) or start)
                    text = str(getattr(segment, "text", "")).strip()
                    speaker = getattr(segment, "speaker", None)
                if not text:
                    continue
                speaker = str(speaker) if speaker else None
                end = max(start, end)
                previous = segments[-1] if segments else None
                if (
                    previous is not None
                    and speaker is not None
                    and previous.speaker == speaker
                    and start - previous.end <= self._MERGE_GAP_SECONDS
                ):
                    segments[-1] = TranscriptSegment(
                        start=previous.start,
                        end=max(previous.end, end),
                        text=f"{previous.text} {text}",
                        speaker=speaker,
                    )
                else:
                    segments.append(
                        TranscriptSegment(start=start, end=end, text=text, speaker=speaker)
                    )
        except (AttributeError, KeyError, TypeError, ValueError) as e:
            logger.warning(f"Could not structure segments, using plain text: {e}")
            return None
        return segments

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def standardize_audio(self, input_path: Path, target_bitrate_kbps: int = 48) -> Path:
        """
        Convert audio to stable format for ASR.

        Creates phase-safe mono 16kHz MP3 at target bitrate.

        Args:
            input_path: Original audio file
            target_bitrate_kbps: Target MP3 bitrate

        Returns:
            Path to standardized audio file
        """
        logger.info(
            f"Standardizing audio (phase-safe mono, 16kHz, {target_bitrate_kbps}kbps MP3)..."
        )

        reject_linked_media(input_path)
        audio = AudioSegment.from_file(str(input_path))
        logger.debug(f"Source: {len(audio) / 1000:.1f}s, {audio.channels}ch, {audio.frame_rate}Hz")

        use_channel = None

        # Averaging keeps a person who is on one channel only. It fails only when the
        # channels cancel each other out, which has to hold for the whole recording.
        if audio.channels >= 2:
            step = max(1, audio.frame_rate // 4000)
            samples = np.array(audio.get_array_of_samples()).reshape((-1, audio.channels))
            pair = samples[::step, :2].astype(np.float64)
            level = pair.std(axis=0)
            if level.min() > 0 and float(np.corrcoef(pair[:, 0], pair[:, 1])[0, 1]) < -0.5:
                use_channel = "L" if level[0] >= level[1] else "R"
                logger.info(f"The channels cancel out. Using the {use_channel} channel only.")

        # Convert to mono
        if use_channel and audio.channels >= 2:
            L, R = audio.split_to_mono()[:2]
            chosen = L if use_channel == "L" else R
            stable = chosen.set_frame_rate(16000)
        else:
            stable = audio.set_channels(1).set_frame_rate(16000)

        # Normalize audio level if too quiet (skip silent / -inf tracks)
        current_dbfs = stable.dBFS
        logger.debug(f"Current audio level: {current_dbfs:.1f}dBFS")

        # Target -20dBFS for good transcription (not too loud, not too quiet)
        target_dbfs = -20.0
        if math.isfinite(current_dbfs) and current_dbfs < -35:  # If very quiet
            gain_needed = min(40.0, target_dbfs - current_dbfs)
            logger.info(
                f"Audio is quiet ({current_dbfs:.1f}dBFS), normalizing with +{gain_needed:.1f}dB gain"
            )
            stable = stable.apply_gain(gain_needed)
        elif math.isfinite(current_dbfs) and current_dbfs < -25:  # If somewhat quiet
            gain_needed = target_dbfs - current_dbfs
            logger.info(f"Boosting audio level by +{gain_needed:.1f}dB for better transcription")
            stable = stable.apply_gain(gain_needed)

        # Export as MP3
        standardized_path = input_path.with_name(f"{input_path.stem}_standardized.mp3")
        stable.export(str(standardized_path), format="mp3", bitrate=f"{target_bitrate_kbps}k")

        # Verify final level
        std = AudioSegment.from_file(str(standardized_path))
        logger.debug(f"Final audio level: {std.dBFS:.1f}dBFS")
        if std.dBFS < -30:
            logger.warning(
                f"Audio level is still low ({std.dBFS:.1f}dBFS) - transcription quality may be affected"
            )

        logger.info(f"Standardized audio: {standardized_path.name}")
        return standardized_path

    def split_audio_on_silence(
        self,
        file_path: Path,
        max_chunk_minutes: int = 9,
        min_silence_len_ms: int = 500,
        silence_thresh_delta_db: int = -30,
        keep_silence_ms: int = 300,
        export_bitrate_kbps: int = 48,
    ) -> list[Path]:
        """
        Split audio on silence with duration cap.

        Args:
            file_path: Path to audio file
            max_chunk_minutes: Maximum chunk duration
            min_silence_len_ms: Minimum silence length to split on
            silence_thresh_delta_db: Silence threshold relative to average
            keep_silence_ms: Silence to keep at boundaries
            export_bitrate_kbps: Export bitrate for chunks

        Returns:
            List of chunk file paths
        """
        if max_chunk_minutes <= 0:
            raise ValueError("max_chunk_minutes must be positive")
        if keep_silence_ms < 0:
            raise ValueError("keep_silence_ms cannot be negative")
        if export_bitrate_kbps <= 0:
            raise ValueError("export_bitrate_kbps must be positive")

        logger.info("Splitting audio into bounded chunks...")
        cap_ms = max_chunk_minutes * 60 * 1000
        payload_cap_ms = cap_ms - (keep_silence_ms * 2) - _MP3_DURATION_MARGIN_MS
        if payload_cap_ms <= 0:
            raise ValueError("chunk cap must exceed overlap and MP3 encoder margin")

        split_points_ms: list[int] = []
        duration_ms = 0
        try:
            native_core = _load_native_audio_core()
            dbfs = float(native_core.get_audio_dbfs(str(file_path)))
            if dbfs == float("-inf"):
                dbfs = -50.0
            silence_thresh = dbfs + silence_thresh_delta_db
            split_points_ms = [
                int(point)
                for point in native_core.get_split_timestamps(
                    str(file_path),
                    min_silence_ms=min_silence_len_ms,
                    silence_thresh_db=silence_thresh,
                    max_duration_ms=payload_cap_ms,
                )
            ]
            duration_ms = max(split_points_ms, default=0)
            if duration_ms <= 0:
                raise ValueError("native analysis returned no audio duration")
            logger.info("Using native silence analysis with hard duration bounds")
        except Exception as exc:
            logger.warning(
                "Native audio analysis unavailable "
                f"({type(exc).__name__}: {exc}); using portable duration-based chunking"
            )
            duration = get_audio_duration(file_path)
            if duration is None or duration <= 0:
                raise TranscriptionError(
                    f"Could not determine audio duration for chunking: {file_path.name}"
                ) from exc
            duration_ms = max(1, round(duration * 1000))
            split_points_ms = []

        silence_candidates = {point for point in split_points_ms if 0 < point < duration_ms}
        if duration_ms + _MP3_DURATION_MARGIN_MS <= cap_ms:
            endpoints_ms = [duration_ms]
        else:
            endpoints_ms = _bounded_chunk_endpoints(
                split_points_ms,
                duration_ms=duration_ms,
                cap_ms=payload_cap_ms,
            )

        # At a silence cut, keep padding within half the minimum silence window
        # so exported chunks never reach past the silence into neighbor speech.
        silence_pad_ms = (
            min(keep_silence_ms, min_silence_len_ms // 2)
            if min_silence_len_ms > 0
            else keep_silence_ms
        )

        ffmpeg_bin = str(get_ffmpeg_path() or "ffmpeg")
        out_paths: list[Path] = []
        chunk_plans: list[ChunkPlan] = []
        stem = file_path.stem
        chunk_start_ms = 0

        try:
            for chunk_idx, chunk_end_ms in enumerate(endpoints_ms, 1):
                hard_cut_before = chunk_start_ms > 0 and chunk_start_ms not in silence_candidates
                hard_cut_after = (
                    chunk_end_ms < duration_ms and chunk_end_ms not in silence_candidates
                )
                start_pad_ms = (
                    (keep_silence_ms if hard_cut_before else silence_pad_ms)
                    if chunk_start_ms > 0
                    else 0
                )
                end_pad_ms = (
                    (keep_silence_ms if hard_cut_after else silence_pad_ms)
                    if chunk_end_ms < duration_ms
                    else 0
                )
                export_start_ms = max(0, chunk_start_ms - start_pad_ms)
                export_end_ms = min(duration_ms, chunk_end_ms + end_pad_ms)
                out_name = file_path.parent / f"{stem}_chunk_{chunk_idx}.mp3"
                subprocess.run(  # noqa: S603
                    [
                        ffmpeg_bin,
                        "-y",
                        "-ss",
                        f"{export_start_ms / 1000:.3f}",
                        *MEDIA_INPUT_OPTIONS,
                        "-i",
                        str(file_path),
                        "-t",
                        f"{(export_end_ms - export_start_ms) / 1000:.3f}",
                        "-vn",
                        "-c:a",
                        "libmp3lame",
                        "-b:a",
                        f"{export_bitrate_kbps}k",
                        str(out_name),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                out_paths.append(out_name)
                chunk_plans.append(
                    ChunkPlan(
                        index=chunk_idx,
                        path=out_name,
                        start_ms=chunk_start_ms,
                        end_ms=chunk_end_ms,
                        hard_cut_before=hard_cut_before,
                        hard_cut_after=hard_cut_after,
                    )
                )
                chunk_start_ms = chunk_end_ms
        except (OSError, subprocess.CalledProcessError) as exc:
            for output_path in [*out_paths, out_name]:
                output_path.unlink(missing_ok=True)
            stderr = getattr(exc, "stderr", "")
            detail = stderr.strip() if isinstance(stderr, str) else ""
            message = f"Failed to export audio chunk {len(out_paths) + 1}"
            if detail:
                message = f"{message}: {detail}"
            raise TranscriptionError(message) from exc

        self._last_chunk_plans = chunk_plans
        logger.info(f"Created {len(out_paths)} chunks for transcription")
        return out_paths

    def transcribe_chunk(
        self, chunk_path: Path, prompt: str | None = None, retries: int = 5
    ) -> tuple[bool, str | None]:
        """
        Transcribe a single chunk with retry logic.

        Args:
            chunk_path: Path to audio chunk
            prompt: Optional glossary/prompt
            retries: Number of retry attempts

        Returns:
            Tuple of (success, text)
        """
        self._last_chunk_auth_error = None
        for attempt in range(retries):
            try:
                ensure_api_circuit_closed()
                with open(chunk_path, "rb") as f:
                    kwargs: dict[str, Any] = {"model": self.model, "file": f}
                    kwargs.update(
                        audio_transcription_fields(
                            self.model,
                            language=self.language,
                            prompt=prompt,
                            include_chunking=False,
                        )
                    )

                    response = cast(Any, self.client.audio.transcriptions).create(**kwargs)

                    # Extract text
                    text = response.text if hasattr(response, "text") else str(response)

                    record_api_success()
                    return True, text or ""

            except CircuitBreakerOpen:
                raise

            except AuthenticationError as e:
                # A bad API key can never succeed on retry - fail fast instead of
                # sleeping through the full backoff schedule for every chunk.
                self._last_chunk_auth_error = str(e)
                logger.error(f"Authentication failed ({chunk_path.name}): {e}")
                return False, None

            except (APIConnectionError, RateLimitError, APIStatusError) as e:
                logger.warning(f"API error ({chunk_path.name}, attempt {attempt + 1}): {e}")
                record_api_failure()

                if attempt < retries - 1:
                    sleep_time = retry_backoff_seconds(
                        attempt,
                        jitter_fraction=0.2,
                        jitter_unit=random.random(),
                    )
                    logger.info(f"Retrying in {sleep_time:.2f}s...")
                    time.sleep(sleep_time)
                else:
                    return False, None

            except (OSError, OpenAIError, ValueError) as e:
                logger.error(f"Unexpected error on {chunk_path.name}: {e}")
                return False, None

        return False, None

    def transcribe(
        self,
        audio_path: Path,
        output_path: Path | None = None,
        prompt: str | None = None,
        cleanup_temp: bool = True,
        initial_prompt: str | None = None,
    ) -> Path:
        """
        Transcribe audio file with chunking.

        CRITICAL: This method includes the fix for blank output files.

        Args:
            audio_path: Path to audio file
            output_path: Optional output path
            prompt: Optional glossary/prompt (deprecated, use initial_prompt)
            cleanup_temp: Whether to clean up temporary files
            initial_prompt: Optional prompt to guide transcription (for custom vocabulary)

        Returns:
            Path to transcript file

        Raises:
            TranscriptionError: If transcription fails
        """
        logger.info(f"Starting OpenAI transcription: {audio_path.name}")

        # Generate output path - use original filename without intermediate suffixes
        if output_path is None:
            output_path = default_transcript_path(audio_path)

        # Check duration to decide chunking strategy
        duration = get_audio_duration(audio_path)

        if duration and duration > SPLIT_ABOVE_SECONDS:
            logger.info(f"Audio is {duration / 60:.1f} minutes, using client-side chunking")
            self.use_server_chunking = False

        # Use initial_prompt if provided, otherwise fall back to prompt
        effective_prompt = initial_prompt or prompt

        # Use server-side chunking if enabled and file is short enough
        if self.use_server_chunking:
            logger.info("Using server-side chunking (single API call)")
            return self.transcribe_with_server_chunking(audio_path, output_path, effective_prompt)

        # Legacy client-side chunking (fallback)
        logger.info("Using client-side chunking (legacy mode)")
        temp_files: list[Path] = []

        try:
            # Step 1: Standardize audio
            standardized_path = self.standardize_audio(audio_path)
            temp_files.append(standardized_path)

            # Step 2: Split into chunks
            self._last_chunk_plans = []
            chunk_paths = self.split_audio_on_silence(standardized_path)
            temp_files.extend(chunk_paths)

            if len(self._last_chunk_plans) == len(chunk_paths):
                chunk_plans = list(self._last_chunk_plans)
            else:
                total_ms = max(0, round((duration or 0.0) * 1000))
                chunk_count = max(1, len(chunk_paths))
                chunk_plans = []
                for idx, path in enumerate(chunk_paths, 1):
                    start_ms = (idx - 1) * total_ms // chunk_count
                    end_ms = idx * total_ms // chunk_count
                    chunk_plans.append(
                        ChunkPlan(
                            index=idx,
                            path=path,
                            start_ms=start_ms,
                            end_ms=end_ms,
                            hard_cut_before=idx > 1,
                            hard_cut_after=idx < len(chunk_paths),
                        )
                    )

            # Step 3: Transcribe chunks with progress
            logger.info(f"Transcribing {len(chunk_paths)} chunks...")

            chunk_results: list[tuple[ChunkPlan, str | None]] = []
            failed_plans: list[ChunkPlan] = []
            auth_failed = False

            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Transcribing chunks..."),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TextColumn("({task.completed}/{task.total})"),
                TimeElapsedColumn(),
                console=console,
                transient=False,
            ) as progress:
                task = progress.add_task("Transcribing", total=len(chunk_paths))

                for pos, plan in enumerate(chunk_plans):
                    logger.debug(
                        f"Transcribing chunk {plan.index}/{len(chunk_paths)}: {plan.path.name}"
                    )

                    outage = False
                    try:
                        success, text = self.transcribe_chunk(plan.path, prompt=effective_prompt)
                    except CircuitBreakerOpen as error:
                        # Keep the chunks that were transcribed and paid for.
                        logger.warning("OpenAI is unavailable: %s", error)
                        success, text, outage = False, None, True

                    if success and text is not None:
                        chunk_results.append((plan, text.strip()))
                        if not text.strip():
                            console.print(
                                "[yellow]No speech was returned for "
                                f"{_format_clock_ms(plan.start_ms)} to "
                                f"{_format_clock_ms(plan.end_ms)}.[/yellow]"
                            )
                    else:
                        chunk_results.append((plan, None))
                        failed_plans.append(plan)
                        logger.warning(
                            "Chunk %s (%s-%s) failed",
                            plan.index,
                            _format_clock_ms(plan.start_ms),
                            _format_clock_ms(plan.end_ms),
                        )
                        if outage or self._last_chunk_auth_error is not None:
                            auth_failed = self._last_chunk_auth_error is not None
                            for remaining in chunk_plans[pos + 1 :]:
                                chunk_results.append((remaining, None))
                                failed_plans.append(remaining)
                            progress.update(task, advance=len(chunk_plans) - pos)
                            break

                    progress.update(task, advance=1)
                    if pos + 1 < len(chunk_plans):
                        time.sleep(1.2)  # Rate limiting

            # Step 4: Combine transcripts truthfully (never hide missing chunks)
            logger.info("Combining transcripts...")

            succeeded = [(plan, text) for plan, text in chunk_results if text is not None]
            if not any(text for _, text in succeeded):
                context: dict[str, Any] = {"chunks": len(chunk_paths)}
                if auth_failed and self._last_chunk_auth_error:
                    context["auth_error"] = self._last_chunk_auth_error
                raise TranscriptionError(
                    "No transcripts generated from any chunks", context=context
                )

            meeting_name = audio_path.stem.replace("_standardized", "")
            date_str = extract_date_from_filename(audio_path.name)

            if failed_plans:
                missing_ranges = [
                    f"{_format_clock_ms(plan.start_ms)}-{_format_clock_ms(plan.end_ms)}"
                    for plan in failed_plans
                ]
                partial_path = output_path.with_name(
                    f"{output_path.stem}.partial{output_path.suffix}"
                )
                lines: list[str] = []
                if date_str:
                    lines.append(f"Meeting: {meeting_name}")
                    lines.append(f"Date: {format_date(date_str)}")
                else:
                    lines.append(f"Transcription: {meeting_name}")
                lines.append("Status: INCOMPLETE TRANSCRIPT (partial)")
                lines.append(f"Completed chunks: {len(succeeded)}/{len(chunk_paths)}")
                lines.append(f"Missing audio ranges: {', '.join(missing_ranges)}")
                lines.append("")
                lines.append("-" * 80)
                lines.append("")

                segments: list[TranscriptSegment] = []
                previous_completed_text = ""
                previous_had_hard_cut = False
                for plan, text in chunk_results:
                    if text is None:
                        lines.append(
                            f"[Missing audio: {_format_clock_ms(plan.start_ms)} to "
                            f"{_format_clock_ms(plan.end_ms)} (chunk {plan.index} failed)]"
                        )
                        lines.append("")
                        previous_completed_text = ""
                        previous_had_hard_cut = False
                        continue
                    if not text.strip():
                        previous_completed_text = ""
                        continue
                    cleaned = (
                        _deduplicate_overlap(previous_completed_text, text)
                        if previous_completed_text and previous_had_hard_cut
                        else text
                    )
                    if cleaned:
                        lines.append(cleaned)
                        lines.append("")
                        segments.append(
                            TranscriptSegment(
                                start=plan.start_ms / 1000.0,
                                end=plan.end_ms / 1000.0,
                                text=cleaned,
                            )
                        )
                        previous_completed_text = cleaned
                    previous_had_hard_cut = plan.hard_cut_after

                atomic_write(partial_path, "\n".join(lines).rstrip() + "\n")
                self.last_transcript = Transcript(
                    segments=segments,
                    language=self.language,
                    duration=duration,
                    backend="openai",
                    model=self.model,
                    metadata={
                        "partial": True,
                        "completed_chunks": len(succeeded),
                        "total_chunks": len(chunk_paths),
                        "failed_chunks": [plan.index for plan in failed_plans],
                        "missing_ranges": missing_ranges,
                        "language_probability": None,
                        "audio_frontend": FRONTEND_OPENAI_CHUNKED,
                    },
                )
                raise TranscriptionError(
                    f"OpenAI transcription incomplete: {len(failed_plans)} of {len(chunk_paths)} "
                    f"chunks failed (missing {', '.join(missing_ranges)}); partial transcript saved",
                    context={
                        "outcome": "partial",
                        "completed_chunks": len(succeeded),
                        "total_chunks": len(chunk_paths),
                        "failed_chunks": [plan.index for plan in failed_plans],
                        "missing_ranges": missing_ranges,
                        "partial_transcript": str(partial_path),
                    },
                )

            raw_texts = [text for _, text in succeeded]
            hard_cuts = [plan.hard_cut_after for plan, _ in succeeded[:-1]]
            transcripts = [
                (succeeded[index][0], text)
                for index, text in _join_chunk_texts(raw_texts, hard_cut_boundaries=hard_cuts)
            ]

            if date_str:
                header = [f"Meeting: {meeting_name}", f"Date: {format_date(date_str)}"]
            else:
                header = [f"Transcription: {meeting_name}"]
            body = [*header, "", "-" * 80, ""]
            for _, text in transcripts:
                body.extend((text, ""))
            atomic_write(output_path, "\n".join(body) + "\n", private=False)

            self.last_transcript = Transcript(
                segments=[
                    TranscriptSegment(
                        start=plan.start_ms / 1000.0,
                        end=plan.end_ms / 1000.0,
                        text=chunk_text,
                    )
                    for plan, chunk_text in transcripts
                ],
                language=self.language,
                duration=duration,
                backend="openai",
                model=self.model,
                metadata={
                    "completed_chunks": len(succeeded),
                    "total_chunks": len(chunk_paths),
                    "language_probability": None,
                    "audio_frontend": FRONTEND_OPENAI_CHUNKED,
                },
            )

            # Step 5: CRITICAL FIX - Verify output is not empty
            try:
                verify_file_content(output_path, min_size=100)
                logger.info(f"Transcription verified: {output_path.name}")
            except (OSError, ValueError) as e:
                raise TranscriptionError(
                    "Output file is empty or too small",
                    context={
                        "output_path": str(output_path),
                        "file_size": output_path.stat().st_size if output_path.exists() else 0,
                        "error": str(e),
                    },
                )

            logger.info(f"Transcription complete: {output_path}")

            # Log exact cost if possible
            duration_sec = get_audio_duration(audio_path)
            if duration_sec:
                cost = estimate_audio_cost_usd(self.model, duration_sec)
                if cost is not None:
                    logger.info(f"API Cost: ${cost:.4f} ({(duration_sec / 60):.1f}m at $0.006/m)")

            return output_path

        finally:
            # Cleanup temporary files
            if cleanup_temp:
                logger.debug("Cleaning up temporary files...")
                for temp_file in temp_files:
                    try:
                        if temp_file and temp_file.exists():
                            temp_file.unlink()
                            logger.debug(f"Deleted: {temp_file.name}")
                    except OSError as e:
                        logger.warning(f"Could not delete {temp_file.name}: {e}")


def _language_code(languages: object) -> str | None:
    """Return the first language code from a gpt-transcribe languages array."""
    if not isinstance(languages, list) or not languages:
        return None
    first = languages[0]
    if isinstance(first, dict):
        code = first.get("code")
    else:
        code = getattr(first, "code", None)
    return code if isinstance(code, str) and code else None


def transcribe_with_openai(
    audio_path: Path,
    api_key: str,
    model: str = TRANSCRIBE_MODEL,
    **kwargs: Any,
) -> Path:
    """
    Convenience function for OpenAI transcription.

    Args:
        audio_path: Path to audio file
        api_key: OpenAI API key
        model: Model to use
        **kwargs: Additional arguments for OpenAITranscriber.transcribe()

    Returns:
        Path to transcript file
    """
    transcriber = OpenAITranscriber(api_key=api_key, model=model)
    return transcriber.transcribe(audio_path, **kwargs)
