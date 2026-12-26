"""
Audio/video format conversion module.

This module provides conversion to optimal formats for transcription:
- 16kHz mono WAV for local GPU transcription
- Optimized MP3 for OpenAI API transcription
"""

import math
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
)

from scribe.exceptions import AudioFormatError, ProcessError
from scribe.utils.audio import get_audio_duration
from scribe.utils.files import verify_file_content
from scribe.utils.logging import (
    TERMINAL_OUTPUT_ERRORS,
    console,
    get_logger,
    is_terminal_output_error,
)
from scribe.utils.platform import MEDIA_INPUT_OPTIONS, ffmpeg_install_command, get_ffmpeg_path
from scribe.utils.terminal_ui import get_terminal_ui_config

logger = get_logger(__name__)

# Explicit audio front-end provenance identities recorded on transcripts (issue #111).
FRONTEND_PYAV_RAW = "pyav:decode-mono-16k:filter=none"
FRONTEND_PYAV_EVEN = "pyav:decode-mono-16k:filter=dynaudnorm"
FRONTEND_FFMPEG_CONDITIONED = "ffmpeg:pcm_s16le-mono-16k:filter=loudnorm+acompressor+alimiter"
FRONTEND_FFMPEG_RAW = "ffmpeg:pcm_s16le-mono-16k:filter=none"
FRONTEND_OPENAI_DIRECT = "openai:direct-upload:filter=none"
FRONTEND_OPENAI_MP3 = "ffmpeg:mp3-48k:filter=none"
FRONTEND_OPENAI_CHUNKED = "pydub+ffmpeg:mp3-48k-mono-16k:filter=normalize"
FRONTEND_OPENROUTER_CHUNKED = "pydub+ffmpeg:mp3-48k-mono-16k:filter=normalize"


def _show_rich_progress(requested: bool = True) -> bool:
    """Only animate where the shared terminal policy says rendering is safe."""
    if not requested or get_terminal_ui_config().animation_mode == "off":
        return False
    encoding = getattr(console.file, "encoding", None) or "utf-8"
    try:
        "━".encode(encoding)
    except (LookupError, UnicodeEncodeError):
        return False
    return True


def _stop_progress_safely(progress: Progress | None) -> None:
    """Do not let a broken or legacy terminal turn successful FFmpeg work into failure."""
    if progress is None:
        return
    try:
        progress.__exit__(None, None, None)
    except TERMINAL_OUTPUT_ERRORS as error:
        if not is_terminal_output_error(error):
            raise
        with suppress(Exception):
            logger.warning("Conversion progress display disabled: %s", error)


def _is_finite_number(value: Any) -> bool:
    """True if ``value`` parses as a finite float (not -inf/inf/nan)."""
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class Converter:
    """
    Audio/video format converter with progress tracking.

    This class handles conversion of various audio/video formats to
    optimized formats for transcription using ffmpeg.
    """

    def __init__(self, *, output_path_factory: Callable[[Path, str], Path] | None = None) -> None:
        """Initialize converter and validate ffmpeg availability."""
        self.output_path_factory = output_path_factory
        self.ffmpeg_path = get_ffmpeg_path()
        if not self.ffmpeg_path:
            install = ffmpeg_install_command()
            raise ProcessError(
                f"ffmpeg not found. Install it with: {install}\n"
                "Then re-run, or run `scribe doctor` to verify.",
                context={"ffmpeg_path": None},
            )

        logger.debug(f"Using ffmpeg: {self.ffmpeg_path}")

    def _analyze_audio_loudness(
        self,
        input_file: Path,
        duration: float | None,
        show_progress: bool,
        progress_callback: Callable[[float], None] | None,
    ) -> dict[str, str]:
        """
        Analyze audio for optimal loudness normalization parameters.

        Returns dict with measured_i, measured_tp, measured_lra, measured_thresh.
        """
        logger.info("Analyzing audio for optimal normalization...")

        analyze_command = [
            str(self.ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "info",
            *MEDIA_INPUT_OPTIONS,
            "-i",
            str(input_file),
            "-vn",
            "-map",
            "0:a:0?",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json",
            "-f",
            "null",
            "-",
        ]

        render_progress = _show_rich_progress(show_progress)
        if render_progress:
            progress_ctx = Progress(
                SpinnerColumn("line" if os.name == "nt" else "dots"),
                TextColumn("[bold blue]Analyzing audio for optimal normalization..."),
                TimeElapsedColumn(),
                console=console,
                transient=False,
            )
            progress_ctx.__enter__()
            task = progress_ctx.add_task("Analyzing", total=None)
        else:
            progress_ctx = None

        defaults = {
            "measured_i": "-16",
            "measured_tp": "-1.5",
            "measured_lra": "11",
            "measured_thresh": "-27",
        }

        try:
            if progress_callback:
                progress_callback(0.05)

            result = subprocess.run(
                analyze_command,
                capture_output=True,
                text=True,
                timeout=max(60, duration * 2) if duration else 300,
            )

            if progress_callback:
                progress_callback(0.50)

            # Extract loudnorm measurements from stderr
            import json
            import re

            json_match = re.search(
                r'\{[^}]*"input_i"[^}]*"input_tp"[^}]*"input_lra"[^}]*"input_thresh"[^}]*\}',
                result.stderr,
                re.DOTALL,
            )

            if json_match:
                try:
                    loudnorm_data = json.loads(json_match.group())
                    measured = {
                        "measured_i": loudnorm_data.get("input_i", "-16"),
                        "measured_tp": loudnorm_data.get("input_tp", "-1.5"),
                        "measured_lra": loudnorm_data.get("input_lra", "11"),
                        "measured_thresh": loudnorm_data.get("input_thresh", "-27"),
                    }
                    # Near-silent or empty audio makes ffmpeg report "-inf" for these,
                    # which the second loudnorm pass then rejects. Fall back to the
                    # standard targets so silent intros/instrumentals still convert.
                    if not all(_is_finite_number(v) for v in measured.values()):
                        logger.info(
                            "Loudnorm measurements are not finite (near-silent audio); "
                            "using default normalization"
                        )
                        if progress_ctx:
                            progress_ctx.update(task, description="Using default settings")
                        return defaults
                    logger.info(
                        f"Audio analysis complete: I={measured['measured_i']}, TP={measured['measured_tp']}"
                    )
                    if progress_ctx:
                        progress_ctx.update(task, description="Analysis complete")
                    return measured
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse loudnorm JSON: {e}")
            else:
                logger.warning("Could not find loudnorm JSON in output")

            if progress_ctx:
                progress_ctx.update(task, description="[yellow]Warning: using default settings")
            return defaults

        except Exception as e:
            logger.warning(f"Audio analysis failed, using defaults: {e}")
            if progress_ctx:
                progress_ctx.update(
                    task, description="[yellow]Warning: analysis failed, using defaults"
                )
            return defaults
        finally:
            _stop_progress_safely(progress_ctx)

    def _build_conversion_command(
        self,
        input_file: Path,
        output_file: Path,
        sample_rate: int,
        channels: int,
        loudness_params: dict[str, str],
    ) -> list[str]:
        """Build ffmpeg command for audio conversion with normalization."""
        return [
            str(self.ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "0",
            "-y",
            *MEDIA_INPUT_OPTIONS,
            "-i",
            str(input_file),
            "-vn",
            "-map",
            "0:a:0?",
            "-af",
            (
                f"loudnorm=I=-16:TP=-1.5:LRA=11:"
                f"measured_I={loudness_params['measured_i']}:"
                f"measured_TP={loudness_params['measured_tp']}:"
                f"measured_LRA={loudness_params['measured_lra']}:"
                f"measured_thresh={loudness_params['measured_thresh']}:"
                f"linear=true,acompressor=threshold=-18dB:ratio=4:attack=5:release=50,"
                f"alimiter=limit=0.95"
            ),
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(output_file),
        ]

    def _build_raw_conversion_command(
        self,
        input_file: Path,
        output_file: Path,
        sample_rate: int,
        channels: int,
    ) -> list[str]:
        """Build ffmpeg command for raw decode/downmix/resample with no dynamic filters."""
        return [
            str(self.ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "0",
            "-y",
            *MEDIA_INPUT_OPTIONS,
            "-i",
            str(input_file),
            "-vn",
            "-map",
            "0:a:0?",
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(output_file),
        ]

    def _execute_conversion_with_progress(
        self,
        command: list[str],
        input_file: Path,
        duration: float | None,
        show_progress: bool,
        progress_callback: Callable[[float], None] | None,
    ) -> None:
        """Execute ffmpeg conversion with progress monitoring."""
        start_time = time.time()
        timeout_seconds = max(300, (duration * 2) if duration else 600)
        expected_total_time = max(15, (duration / 25)) if duration else 30

        render_progress = _show_rich_progress(show_progress)
        if render_progress:
            progress_ctx = Progress(
                SpinnerColumn("line" if os.name == "nt" else "dots"),
                TextColumn("[bold blue]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=console,
                transient=False,
            )
            progress_ctx.__enter__()
            task: TaskID | None = progress_ctx.add_task(
                "Converting to WAV (with audio normalization)", total=100
            )
        else:
            progress_ctx = None
            task = None

        process: subprocess.Popen[str] | None = None
        try:
            with tempfile.TemporaryFile(
                mode="w+t", encoding="utf-8", errors="replace"
            ) as stderr_file:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                    text=True,
                    stdin=subprocess.DEVNULL,
                )

                last_update = time.time()

                while process.poll() is None:
                    current_time = time.time()
                    elapsed = current_time - start_time

                    if elapsed > timeout_seconds:
                        process.kill()
                        with suppress(Exception):
                            process.wait(timeout=5)
                        raise ProcessError(
                            f"Conversion timed out after {timeout_seconds}s",
                            context={"timeout": timeout_seconds, "input_file": str(input_file)},
                        )

                    if current_time - last_update > 1.0:
                        if duration and duration > 0:
                            conversion_progress = min(1.0, elapsed / expected_total_time)
                            progress_ratio = 0.50 + (conversion_progress * 0.50)
                            overall_progress = progress_ratio * 100

                            if progress_ctx is not None and task is not None:
                                progress_ctx.update(task, completed=overall_progress)
                            if progress_callback:
                                progress_callback(progress_ratio)
                        else:
                            if progress_callback:
                                progress_callback(0.75)

                        last_update = current_time

                    time.sleep(0.5)

                try:
                    _stdout, comm_stderr = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    _stdout, comm_stderr = process.communicate()
                    raise ProcessError("Process hung during final communication")

                stderr_file.seek(0)
                stderr = comm_stderr if comm_stderr else stderr_file.read()

            if progress_ctx is not None and task is not None:
                progress_ctx.update(task, description="Converted to WAV", completed=100)

            if process.returncode != 0:
                raise ProcessError(
                    f"ffmpeg conversion failed with return code {process.returncode}",
                    context={
                        "return_code": process.returncode,
                        "stderr": stderr[-500:] if stderr else None,
                    },
                )

        except ProcessError:
            raise
        except Exception as e:
            raise ProcessError(f"Conversion failed: {e}")
        finally:
            if process is not None and process.poll() is None:
                with suppress(Exception):
                    process.kill()
                with suppress(Exception):
                    process.wait(timeout=5)
            _stop_progress_safely(progress_ctx)

    def convert_to_wav(
        self,
        input_file: Path,
        output_file: Path | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        show_progress: bool = True,
        progress_callback: Callable[[float], None] | None = None,
        *,
        normalize: bool = True,
    ) -> Path:
        """
        Convert audio/video to 16 kHz mono PCM WAV for transcription.

        When ``normalize=True`` (the conditioned front end), applies two-pass
        loudnorm, acompressor, and alimiter. When ``normalize=False`` (the raw
        front end), decodes, downmixes, and resamples with no dynamic filters.

        Args:
            input_file: Path to input file (MP4, MP3, WAV, etc.)
            output_file: Optional output path (auto-generated if None)
            sample_rate: Target sample rate (default: 16000 Hz)
            channels: Number of channels (default: 1 for mono)
            show_progress: Show progress indicators
            progress_callback: Optional callback for progress updates
            normalize: Whether to apply two-pass loudnorm + compressor + limiter

        Returns:
            Path to converted WAV file

        Raises:
            ProcessError: If conversion fails
            AudioFormatError: If input file is invalid
        """
        # Validate input
        if not input_file.exists():
            raise AudioFormatError(
                f"Input file does not exist: {input_file}", context={"path": str(input_file)}
            )

        # Generate output filename if not provided
        if output_file is None:
            output_file = (
                self.output_path_factory(input_file, "_16k_mono.wav")
                if self.output_path_factory is not None
                else input_file.with_name(f"{input_file.stem}_16k_mono.wav")
            )

        logger.info(
            "Converting %s to 16kHz mono WAV (%s)...",
            input_file.name,
            "conditioned" if normalize else "raw",
        )

        # Get duration for progress estimation
        duration = get_audio_duration(input_file)
        if duration:
            logger.debug(f"Input duration: {duration:.1f}s ({duration / 3600:.2f}h)")

        start_time = time.time()

        staged_output: Path | None = None
        try:
            loudness_params: dict[str, str] | None = None
            if normalize:
                # Pass 1: Analyze audio for optimal normalization
                loudness_params = self._analyze_audio_loudness(
                    input_file, duration, show_progress, progress_callback
                )

                # Pass 2: Apply normalization and convert
                if show_progress:
                    console.print()
                logger.info("Applying normalization and processing...")

            fd, staged_name = tempfile.mkstemp(
                prefix=f".{output_file.stem}.",
                suffix=output_file.suffix or ".wav",
                dir=output_file.parent,
            )
            staged_output = Path(staged_name)
            try:
                os.close(fd)
            except OSError as close_error:
                try:
                    os.fdopen(fd, "wb").close()
                except OSError as fallback_error:
                    logger.warning(
                        "Could not close staged WAV descriptor %s after close failure: %s",
                        staged_output,
                        fallback_error,
                    )
                raise close_error

            if loudness_params is not None:
                command = self._build_conversion_command(
                    input_file, staged_output, sample_rate, channels, loudness_params
                )
            else:
                command = self._build_raw_conversion_command(
                    input_file, staged_output, sample_rate, channels
                )

            self._execute_conversion_with_progress(
                command, input_file, duration, show_progress, progress_callback
            )

            # Verify output
            if not staged_output.exists():
                raise ProcessError(
                    "Conversion completed but output file not found",
                    context={"output_file": str(staged_output)},
                )

            verify_file_content(staged_output, min_size=1024)
            output_size_mb = staged_output.stat().st_size / (1024 * 1024)
            os.replace(staged_output, output_file)
            staged_output = None

            elapsed = time.time() - start_time
            logger.info(
                f"Conversion complete: {output_file.name} ({output_size_mb:.1f}MB, {elapsed:.1f}s)"
            )

            return output_file

        except ProcessError:
            raise
        except Exception as e:
            raise ProcessError(
                f"Conversion failed: {e}", context={"input": str(input_file), "error": str(e)}
            )
        finally:
            if staged_output is not None:
                try:
                    staged_output.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    logger.warning(
                        "Could not remove staged WAV %s after conversion failure: %s",
                        staged_output,
                        cleanup_error,
                    )

    def _execute_simple_conversion(
        self,
        command: list[str],
        input_file: Path,
        output_file: Path,
        duration: float | None,
        format_name: str,
    ) -> None:
        """Execute simple ffmpeg conversion with spinner progress."""
        start_time = time.time()
        timeout_seconds = max(300, (duration * 2) if duration else 600)

        progress: Progress | None = None
        task: TaskID | None = None
        if _show_rich_progress():
            progress = Progress(
                SpinnerColumn("line" if os.name == "nt" else "dots"),
                TextColumn(f"[bold blue]Converting to {format_name}..."),
                TimeElapsedColumn(),
                console=console,
                transient=False,
            )
            try:
                progress.__enter__()
                task = progress.add_task("Converting", total=None)
            except TERMINAL_OUTPUT_ERRORS as error:
                if not is_terminal_output_error(error):
                    raise
                _stop_progress_safely(progress)
                progress = None
                task = None
                logger.warning("Conversion progress display disabled: %s", error)

        process: subprocess.Popen[str] | None = None
        try:
            with tempfile.TemporaryFile(
                mode="w+t", encoding="utf-8", errors="replace"
            ) as stderr_file:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                    text=True,
                    stdin=subprocess.DEVNULL,
                )

                while process.poll() is None:
                    elapsed = time.time() - start_time

                    if elapsed > timeout_seconds:
                        process.kill()
                        with suppress(Exception):
                            process.wait(timeout=5)
                        raise ProcessError(
                            f"{format_name} conversion timed out after {timeout_seconds}s",
                            context={"timeout": timeout_seconds, "input_file": str(input_file)},
                        )

                    time.sleep(0.1)
                    if progress is not None and task is not None:
                        progress.update(task)

                try:
                    _stdout, comm_stderr = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    _stdout, comm_stderr = process.communicate()
                    raise ProcessError(
                        f"{format_name} process hung during final communication",
                        context={"input_file": str(input_file)},
                    )

                stderr_file.seek(0)
                stderr = comm_stderr if comm_stderr else stderr_file.read()

            if process.returncode != 0:
                raise ProcessError(
                    f"{format_name} conversion failed with return code {process.returncode}",
                    context={
                        "return_code": process.returncode,
                        "stderr": stderr[-500:] if stderr else None,
                    },
                )
        finally:
            if process is not None and process.poll() is None:
                with suppress(Exception):
                    process.kill()
                with suppress(Exception):
                    process.wait(timeout=5)
            _stop_progress_safely(progress)

    def combine_audio_tracks(self, input_file: Path, output_file: Path, tracks: list[int]) -> Path:
        """Mix audio tracks into one 16kHz mono WAV at their own level, limited, not clipped."""
        output_file.parent.mkdir(parents=True, exist_ok=True)
        # Pad each track to the start of the file so late tracks keep their timing.
        aligned = "".join(
            f"[0:a:{index}]aresample=async=1:first_pts=0[a{index}];" for index in tracks
        )
        inputs = "".join(f"[a{index}]" for index in tracks)
        command = [
            str(self.ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            *MEDIA_INPUT_OPTIONS,
            "-i",
            str(input_file),
            "-filter_complex",
            f"{aligned}{inputs}amix=inputs={len(tracks)}:duration=longest:normalize=0,"
            "alimiter=limit=0.95:level=disabled[mix]",
            "-map",
            "[mix]",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(output_file),
        ]
        self._execute_simple_conversion(
            command, input_file, output_file, get_audio_duration(input_file), "WAV"
        )
        verify_file_content(output_file, min_size=1024)
        return output_file

    def convert_to_mp3(
        self, input_file: Path, output_file: Path | None = None, bitrate: int = 48
    ) -> Path:
        """
        Convert audio to optimized MP3 for OpenAI API.

        Creates a mono 16kHz MP3 at specified bitrate, optimized
        for API upload size limits.

        Args:
            input_file: Path to input file
            output_file: Optional output path
            bitrate: Target bitrate in kbps (default: 48)

        Returns:
            Path to converted MP3 file

        Raises:
            ProcessError: If conversion fails
        """
        if not input_file.exists():
            raise AudioFormatError(
                f"Input file does not exist: {input_file}", context={"path": str(input_file)}
            )

        if output_file is None:
            if self.output_path_factory is not None:
                output_file = self.output_path_factory(input_file, "_converted.mp3")
            else:
                output_file = input_file.with_suffix(".mp3")
                # Never convert an MP3 in place or reuse the untouched input.
                if output_file == input_file:
                    output_file = input_file.with_name(f"{input_file.stem}_converted.mp3")

        # Reuse an existing, distinct output only if it is newer than the input.
        if output_file != input_file and output_file.exists():
            output_info = output_file.stat()
            if output_info.st_size > 0 and output_info.st_mtime >= input_file.stat().st_mtime:
                logger.info(f"Already converted: {output_file.name}")
                return output_file

        logger.info(f"Converting {input_file.name} to MP3 ({bitrate}kbps)...")

        output_file.parent.mkdir(parents=True, exist_ok=True)
        staged_fd, staged_name = tempfile.mkstemp(
            dir=output_file.parent,
            prefix=f".{output_file.stem}.",
            suffix=".tmp.mp3",
        )
        os.close(staged_fd)
        staged_output = Path(staged_name)

        command = [
            str(self.ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-threads",
            "0",
            "-y",
            *MEDIA_INPUT_OPTIONS,
            "-i",
            str(input_file),
            "-vn",
            "-af",
            "loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            f"{bitrate}k",
            str(staged_output),
        ]

        duration = get_audio_duration(input_file)
        start_time = time.time()

        try:
            self._execute_simple_conversion(command, input_file, staged_output, duration, "MP3")

            elapsed = time.time() - start_time
            verify_file_content(staged_output, min_size=1024)
            os.replace(staged_output, output_file)

            output_size_mb = output_file.stat().st_size / (1024 * 1024)
            logger.info(
                f"MP3 conversion complete: {output_file.name} "
                f"({output_size_mb:.1f}MB, {elapsed:.1f}s)"
            )

            return output_file

        except ProcessError:
            with suppress(OSError):
                staged_output.unlink(missing_ok=True)
            raise
        except Exception as e:
            with suppress(OSError):
                staged_output.unlink(missing_ok=True)
            raise ProcessError(
                f"MP3 conversion failed: {e}", context={"input": str(input_file), "error": str(e)}
            )


def convert_to_wav(input_file: Path, **kwargs: Any) -> Path:
    """
    Convenience function for WAV conversion.

    Args:
        input_file: Path to input file
        **kwargs: Additional arguments for Converter.convert_to_wav()

    Returns:
        Path to converted WAV file
    """
    converter = Converter()
    return converter.convert_to_wav(input_file, **kwargs)


def convert_to_mp3(input_file: Path, **kwargs: Any) -> Path:
    """
    Convenience function for MP3 conversion.

    Args:
        input_file: Path to input file
        **kwargs: Additional arguments for Converter.convert_to_mp3()

    Returns:
        Path to converted MP3 file
    """
    converter = Converter()
    return converter.convert_to_mp3(input_file, **kwargs)
