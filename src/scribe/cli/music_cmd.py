"""Typed command boundary for `scribe music` lyrics transcription."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer
from rich.markup import escape

from scribe.cli.artifacts import (
    MusicResult,
    add_music_issue,
    require_music_transcript_output,
    write_instrumental_marker,
    write_music_lyrics,
)
from scribe.cli.transcription_review import apply_review_options
from scribe.exceptions import ScribeError, TranscriptionError
from scribe.models.options import FileQuality, ModelSize, TranscriptionMethod, VerificationPolicy
from scribe.utils.logging import get_logger

if TYPE_CHECKING:
    from scribe.core.transcriber import Transcriber as TranscriberType
    from scribe.models.config import ScribeConfig as ScribeConfigType
    from scribe.models.session import TranscriptionSession as TranscriptionSessionType

SUPPORTED_MUSIC_EXTENSIONS: frozenset[str] = frozenset(
    {".mp3", ".flac", ".wav", ".m4a", ".ogg", ".opus"}
)

SEGMENT_HALLUCINATION_PHRASES: tuple[str, ...] = (
    "suscríbete",
    "gracias por ver",
    "thanks for watching",
    "please subscribe",
    "amara.org",
    "subtitle",
    "caption",
)

LYRICS_HALLUCINATION_PATTERNS: frozenset[str] = frozenset(
    {
        # YouTube/video watermarks (English)
        "thank you for watching",
        "thanks for watching",
        "please subscribe",
        "like and subscribe",
        "don't forget to subscribe",
        # YouTube/video watermarks (Spanish)
        "suscríbete al canal",
        "suscríbete",
        "dale like",
        "gracias por ver",
        "no olvides suscribirte",
        # YouTube/video watermarks (Portuguese)
        "inscreva-se no canal",
        "inscreva-se",
        "deixe seu like",
        # Transcription service watermarks
        "transcription by castingwords",
        "high-quality transcription",
        "transcribed by",
        "subtítulos realizados por",
        "subtitles by",
        "amara.org",
        # Generic filler
        "we'll be right back",
        "thank you",
        "thanks",
        # Music-specific hallucinations
        "music playing",
        "music",
    }
)


@dataclass(frozen=True, slots=True)
class MusicCommandRequest:
    """Validated user inputs for a `scribe music` invocation."""

    audio_files: list[Path]
    method: TranscriptionMethod = "auto"
    openrouter_max_spend: float | None = None
    model: ModelSize | None = None
    quality: FileQuality | None = None
    verification: VerificationPolicy | None = None
    verification_model: ModelSize | None = None
    language: str | None = None
    continue_on_error: bool = True


@dataclass(frozen=True, slots=True)
class MusicCommandDeps:
    """Explicit runtime collaborators for `scribe music`."""

    console: Any
    load_config: Callable[[float | None], ScribeConfigType]
    setup_logging: Callable[[str, Path], Any]
    get_current_log_file: Callable[[], Path | None]
    session_factory: Callable[[str], TranscriptionSessionType]
    transcriber_factory: Callable[[ScribeConfigType], TranscriberType]
    persist_music_session: Callable[[TranscriptionSessionType, MusicResult, Path], Path | None]
    exit_on_cli_error: Callable[..., NoReturn]


def extract_transcript_body(raw_text: str) -> str:
    """Strip the 80-character divider header emitted by Scribe text transcripts."""
    if "─" in raw_text:
        parts = raw_text.split("─" * 80, 1)
        if len(parts) > 1:
            return parts[1].strip()
    return raw_text.strip()


def is_segment_hallucination(segment_text: str) -> bool:
    """Return True when a vocal segment contains a known caption watermark."""
    segment_lower = segment_text.lower().strip()
    return any(phrase in segment_lower for phrase in SEGMENT_HALLUCINATION_PHRASES)


def is_lyrics_hallucination(lyrics: str) -> bool:
    """Classify short or watermark-only Whisper output as instrumental hallucination."""
    lyrics_lower = lyrics.lower().strip()
    word_count = len(lyrics.split())
    line_count = len([line for line in lyrics.split("\n") if line.strip()])
    is_exact = lyrics_lower in LYRICS_HALLUCINATION_PATTERNS
    has_phrase = any(phrase in lyrics_lower for phrase in LYRICS_HALLUCINATION_PATTERNS)
    return (
        is_exact
        or word_count < 3
        or (word_count < 10 and has_phrase)
        or (line_count == 1 and has_phrase)
    )


def collect_music_inputs(
    audio_files: list[Path],
    *,
    continue_on_error: bool,
    console: Any,
) -> tuple[list[Path], list[MusicResult]]:
    """Expand files and folders, skipping intermediate `_vocals` and `_16k_mono` artifacts."""
    results: list[MusicResult] = []
    files_to_process: list[Path] = []
    for path in audio_files:
        if not path.exists():
            console.print(f"[yellow]Warning: Path not found: {path}[/yellow]")
            results.append({"file": path.name, "status": "failed", "error": "Path not found"})
            if not continue_on_error:
                raise typer.Exit(1)
            continue

        if path.is_dir():
            dir_files = [
                candidate
                for candidate in path.iterdir()
                if candidate.suffix.lower() in SUPPORTED_MUSIC_EXTENSIONS
                and not candidate.stem.endswith("_vocals")
                and not candidate.stem.endswith("_16k_mono")
            ]
            if not dir_files:
                console.print(f"[yellow]Warning: No supported audio files in: {path}[/yellow]")
                results.append(
                    {
                        "file": path.name,
                        "status": "failed",
                        "error": "No supported audio files found",
                    }
                )
                if not continue_on_error:
                    raise typer.Exit(1)
            files_to_process.extend(dir_files)
        else:
            if not path.stem.endswith("_vocals") and not path.stem.endswith("_16k_mono"):
                files_to_process.append(path)

    return files_to_process, results


def cleanup_music_intermediates(
    *,
    audio_path: Path,
    terminal_result: MusicResult,
    transient_outputs: list[Path],
    vocals_path: Path | None,
    slice_dir: Path | None,
    session: TranscriptionSessionType | None,
    logger: Any,
) -> list[str]:
    """Remove disposable intermediate audio/transcript files while preserving final outputs."""
    cleanup_errors: list[str] = []
    final_paths = {audio_path}
    terminal_lyrics = terminal_result.get("lyrics")
    if terminal_lyrics is not None:
        final_paths.add(terminal_lyrics)

    cleanup_candidates = list(transient_outputs)
    if session is not None and session.audio_file is not None:
        cleanup_candidates.append(session.audio_file)
    if vocals_path is not None:
        cleanup_candidates.append(vocals_path)

    seen_cleanup_paths: set[Path] = set()
    for cleanup_path in cleanup_candidates:
        if cleanup_path in final_paths or cleanup_path in seen_cleanup_paths:
            continue
        seen_cleanup_paths.add(cleanup_path)
        try:
            if cleanup_path.exists() or cleanup_path.is_symlink():
                cleanup_path.unlink()
                logger.debug("Cleaned up intermediate file: %s", cleanup_path.name)
                if session is not None:
                    session.add_cleaned_file(cleanup_path)
        except OSError as cleanup_error:
            cleanup_errors.append(f"Cleanup failed: {cleanup_error}")

    if slice_dir is not None:
        try:
            if slice_dir.exists():
                shutil.rmtree(slice_dir)
                if session is not None:
                    for created_path in session.files_created:
                        if created_path.is_relative_to(slice_dir):
                            session.add_cleaned_file(created_path)
        except OSError as cleanup_error:
            cleanup_errors.append(f"Cleanup failed: {cleanup_error}")

    return cleanup_errors


def _is_instrumental_error(error: BaseException) -> bool:
    # str() adds context such as file paths, and a folder may be named "Instrumental".
    text = str(getattr(error, "message", None) or error)
    return "no speech detected" in text.lower()


def run_music_command(request: MusicCommandRequest, deps: MusicCommandDeps) -> None:
    """Execute the `scribe music` workflow behind an explicit typed boundary."""
    logger = get_logger(__name__)
    console = deps.console
    incomplete_run = False

    try:
        config = deps.load_config(request.openrouter_max_spend)

        if request.model:
            config.default_model = request.model
        if request.quality is not None:
            config.transcription_quality = request.quality
        apply_review_options(config, request.verification, request.verification_model)
        if request.language:
            from scribe.utils.validation import validate_language_code

            try:
                validated_lang = (
                    None
                    if request.language.strip().lower() == "auto"
                    else validate_language_code(request.language)
                )
                config.default_language = validated_lang
                if validated_lang is None:
                    config.auto_detect_language = True
            except Exception:
                console.print(f"[red]Invalid language code: {request.language}[/red]")
                raise typer.Exit(1)

        files_to_process, results = collect_music_inputs(
            request.audio_files,
            continue_on_error=request.continue_on_error,
            console=console,
        )

        if not files_to_process:
            console.print("[red]No audio files to process[/red]")
            raise typer.Exit(1)

        console.print()
        console.print(f"[bold cyan]Processing {len(files_to_process)} audio file(s)[/bold cyan]")
        console.print()

        # Defer transcriber initialization until a track passes non-music/VAD checks.
        transcriber: TranscriberType | None = None

        for idx, audio_path in enumerate(files_to_process, 1):
            track_name = audio_path.stem
            vocals_path: Path | None = None
            vocal_segments: list[dict[str, float]] | None = None
            slice_dir: Path | None = None
            sliced_paths: list[Path] | None = None
            transient_outputs: list[Path] = []
            segment_failure_count = 0
            session: TranscriptionSessionType | None = None
            result_start = len(results)
            music_metadata: dict[str, Any] = {}

            try:
                logger = deps.setup_logging(track_name, config.log_folder)
                session = deps.session_factory(track_name)
                session.log_file = deps.get_current_log_file()
                session.add_file(audio_path, "source")

                from scribe.utils.audio import format_duration, get_audio_duration

                duration = get_audio_duration(audio_path)
                if not duration:
                    raise ValueError(
                        "Could not read audio duration (invalid or unsupported audio file)"
                    )
                duration_str = format_duration(duration)

                console.print(
                    f"[bold]File {idx}/{len(files_to_process)}:[/bold] {audio_path.name} "
                    f"[dim]({duration_str})[/dim]"
                )

                # Step 1: Analyze music content and extract metadata
                console.print("  [dim]Analyzing music...[/dim]", end="")
                try:
                    from scribe.utils.music_detection import MusicDetector

                    detector = MusicDetector()
                    music_analysis = detector.analyze_music(audio_path)
                    music_metadata = music_analysis.get("metadata", {})

                    if not music_analysis["is_music"]:
                        not_music_reason = str(music_analysis.get("reason") or "Not music")
                        console.print(" [red]not music[/red]")
                        console.print(f"  [dim]{escape(not_music_reason)}[/dim]")
                        console.print()
                        results.append(
                            {
                                "file": audio_path.name,
                                "status": "failed",
                                "error": f"Not music: {not_music_reason}",
                            }
                        )
                        if not request.continue_on_error:
                            break
                        continue

                    tempo = music_metadata.get("tempo")
                    key = music_metadata.get("key", "?")

                    info_parts = []
                    if isinstance(tempo, int | float) and tempo > 0:
                        info_parts.append(f"[green]{tempo:.0f} BPM[/green]")
                    if key and key != "Unknown":
                        info_parts.append(f"[dim]{key}[/dim]")

                    if info_parts:
                        console.print(f" {' '.join(info_parts)}")
                    else:
                        console.print(" [green]ok[/green]")
                except Exception as exc:
                    logger.debug(f"Music analysis failed: {exc}")
                    console.print(" [yellow]skipped[/yellow]")

                # Step 2: Separate vocals from instruments
                console.print("  [dim]Separating vocals...[/dim]", end="")
                try:
                    from scribe.utils.source_separation import separate_vocals

                    vocals_path = separate_vocals(audio_path)
                    console.print(" [green]done[/green]")
                except Exception as exc:
                    console.print(" [yellow]skipped[/yellow]")
                    logger.warning(f"Vocal separation failed, using original audio: {exc}")
                    vocals_path = audio_path

                # Step 3: Detect vocal segments using VAD
                console.print("  [dim]Detecting vocals...[/dim]", end="")
                try:
                    from scribe.utils.vad import detect_vocal_segments

                    vocal_segments = detect_vocal_segments(vocals_path)
                except Exception as exc:
                    console.print(" [yellow]unavailable, using full audio[/yellow]")
                    logger.warning(f"VAD failed, will transcribe full audio: {exc}")
                    vocal_segments = None
                else:
                    if not vocal_segments:
                        console.print(" [yellow]none found[/yellow]")
                        raise TranscriptionError("No speech detected in audio (instrumental track)")
                    console.print(f" [green]found {len(vocal_segments)}[/green]")

                # Step 4: Slice audio by vocal segments
                console.print("  [dim]Slicing audio...[/dim]", end="")
                if vocal_segments is None:
                    console.print(" [yellow]full audio fallback[/yellow]")
                    sliced_paths = None
                else:
                    try:
                        from scribe.utils.audio_slicer import slice_audio_by_segments

                        slice_dir = Path(tempfile.mkdtemp(prefix="vocal_slices_"))
                        sliced_paths = slice_audio_by_segments(
                            vocals_path, vocal_segments, slice_dir
                        )
                        console.print(f" [green]{len(sliced_paths)} slices[/green]")
                    except Exception as exc:
                        logger.warning(f"Audio slicing failed, will transcribe full audio: {exc}")
                        console.print(" [yellow]full audio fallback[/yellow]")
                        sliced_paths = None

                # Step 5: Transcribe segments
                if transcriber is None:
                    transcriber = deps.transcriber_factory(config)
                console.print("  [dim]Transcribing...[/dim]", end="")
                try:
                    all_lyrics: list[str] = []

                    if sliced_paths:
                        for i, slice_path in enumerate(sliced_paths):
                            try:
                                segment_transcript = transcriber.transcribe(
                                    slice_path,
                                    method=request.method,
                                    music_mode=True,
                                    session=session,
                                )
                                segment_transcript = require_music_transcript_output(
                                    segment_transcript,
                                    context=f"Segment {i + 1} transcription",
                                )
                                transient_outputs.append(segment_transcript)

                                with open(segment_transcript, encoding="utf-8") as handle:
                                    segment_text = extract_transcript_body(handle.read())

                                if segment_text and not is_segment_hallucination(segment_text):
                                    all_lyrics.append(segment_text)
                            except Exception as exc:
                                segment_failure_count += 1
                                logger.warning(
                                    f"Segment {i + 1}/{len(sliced_paths)} transcription failed: {exc}"
                                )
                                continue

                        lyrics = "\n\n".join(all_lyrics)
                        if segment_failure_count == len(sliced_paths):
                            raise TranscriptionError(
                                f"Transcription failed for all {len(sliced_paths)} vocal segments"
                            )
                        if segment_failure_count and not lyrics.strip():
                            raise TranscriptionError(
                                "No usable lyrics remained after "
                                f"{segment_failure_count} vocal segment failures"
                            )
                    else:
                        transcript_path = transcriber.transcribe(
                            vocals_path,
                            method=request.method,
                            music_mode=True,
                            session=session,
                        )
                        transcript_path = require_music_transcript_output(
                            transcript_path,
                            context="Full-track transcription",
                        )
                        transient_outputs.append(transcript_path)

                        with open(transcript_path, encoding="utf-8") as handle:
                            lyrics = extract_transcript_body(handle.read())

                    if segment_failure_count:
                        console.print(
                            f" [yellow]partial ({segment_failure_count} segment failures)[/yellow]"
                        )
                    else:
                        console.print(" [green]done[/green]")

                    is_hallucination = is_lyrics_hallucination(lyrics)
                    if is_hallucination and segment_failure_count:
                        raise TranscriptionError(
                            "No usable lyrics remained after "
                            f"{segment_failure_count} vocal segment failures"
                        )

                    if is_hallucination:
                        logger.debug(
                            f"Detected hallucination: '{lyrics[:50]}...' ({len(lyrics.split())} words)"
                        )
                        lyrics = "[Instrumental - No Speech Detected]"

                    lyrics_path = write_music_lyrics(audio_path, music_metadata, lyrics)

                    if lyrics == "[Instrumental - No Speech Detected]":
                        console.print(f"  [yellow]INST[/yellow] Instrumental: {lyrics_path.name}")
                        results.append(
                            {
                                "file": audio_path.name,
                                "status": "instrumental",
                                "lyrics": lyrics_path,
                            }
                        )
                    elif segment_failure_count:
                        partial_reason = (
                            f"{segment_failure_count} of {len(sliced_paths or [])} "
                            "vocal segments failed"
                        )
                        console.print(f"  [yellow]PARTIAL[/yellow] Lyrics: {lyrics_path.name}")
                        console.print(f"  [dim]{partial_reason}[/dim]")
                        results.append(
                            {
                                "file": audio_path.name,
                                "status": "partial",
                                "lyrics": lyrics_path,
                                "error": partial_reason,
                            }
                        )
                    else:
                        console.print(f"  [green]OK[/green] Lyrics: {lyrics_path.name}")
                        results.append(
                            {"file": audio_path.name, "status": "success", "lyrics": lyrics_path}
                        )

                    console.print()

                except TranscriptionError as exc:
                    if _is_instrumental_error(exc):
                        console.print("  [dim]Cleaning up...[/dim]", end="")
                        console.print(" [green]done[/green]")
                        lyrics_path = write_instrumental_marker(audio_path, music_metadata)
                        console.print(f"  [yellow]INST[/yellow] Instrumental: {lyrics_path.name}")
                        console.print()
                        results.append(
                            {
                                "file": audio_path.name,
                                "status": "instrumental",
                                "lyrics": lyrics_path,
                            }
                        )
                    else:
                        raise

            except Exception as exc:
                if _is_instrumental_error(exc):
                    lyrics_path = write_instrumental_marker(audio_path, music_metadata)
                    console.print("  [yellow]INST[/yellow] Instrumental (no vocals detected)")
                    console.print()
                    results.append(
                        {
                            "file": audio_path.name,
                            "status": "instrumental",
                            "lyrics": lyrics_path,
                        }
                    )
                else:
                    logger.error(f"Failed to process {audio_path.name}: {exc}")
                    console.print(f"  [red]FAIL[/red] Failed: {exc}")
                    console.print()
                    results.append({"file": audio_path.name, "status": "failed", "error": str(exc)})

            finally:
                if len(results) == result_start:
                    results.append(
                        {
                            "file": audio_path.name,
                            "status": "failed",
                            "error": "Track ended without a terminal result",
                        }
                    )

                terminal_result = results[-1]
                cleanup_errors = cleanup_music_intermediates(
                    audio_path=audio_path,
                    terminal_result=terminal_result,
                    transient_outputs=transient_outputs,
                    vocals_path=vocals_path,
                    slice_dir=slice_dir,
                    session=session,
                    logger=logger,
                )

                for cleanup_issue in cleanup_errors:
                    add_music_issue(terminal_result, cleanup_issue)
                    logger.warning(cleanup_issue)
                    console.print(f"  [yellow]{escape(cleanup_issue)}[/yellow]")

                if session is not None:
                    deps.persist_music_session(session, terminal_result, config.output_folder)

            if not request.continue_on_error and terminal_result["status"] in {"partial", "failed"}:
                break

        console.print()
        console.print("[bold]Summary:[/bold]")
        success_count = sum(1 for r in results if r["status"] == "success")
        instrumental_count = sum(1 for r in results if r["status"] == "instrumental")
        partial_count = sum(1 for r in results if r["status"] == "partial")
        failed_count = sum(1 for r in results if r["status"] == "failed")

        console.print(f"  [green]With Lyrics:[/green] {success_count}")
        console.print(f"  [yellow]Instrumental:[/yellow] {instrumental_count}")
        console.print(f"  [yellow]Partial:[/yellow] {partial_count}")
        console.print(f"  [red]Failed:[/red] {failed_count}")
        console.print()

        if partial_count > 0 or failed_count > 0:
            console.print("[yellow]Incomplete files:[/yellow]")
            for result in results:
                if result["status"] in {"partial", "failed"}:
                    console.print(
                        f"  - {result['file']} ({result['status']}): "
                        f"{result.get('error', 'Unknown error')}"
                    )
            console.print()
        incomplete_run = partial_count > 0 or failed_count > 0

    except typer.Exit:
        raise
    except ScribeError as exc:
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except Exception as exc:
        deps.exit_on_cli_error(exc)
    if incomplete_run:
        raise typer.Exit(1)
