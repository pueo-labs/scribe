"""Typed command boundaries for `scribe transcribe`, `scribe url`, and `scribe batch`."""

from __future__ import annotations

import hashlib
import platform
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer
from rich.markup import escape
from rich.panel import Panel

from scribe.cli.artifacts import BatchResult
from scribe.cli.audio_workspace import AudioWorkspace, preserve_download_outputs
from scribe.cli.notes_progress import notes_progress
from scribe.cli.transcription_review import (
    apply_review_options,
    review_errors,
    review_requires_source,
)
from scribe.core.audio_tracks import combine_recording_tracks
from scribe.exceptions import ProcessError, ScribeError, TranscriptionError, ValidationError
from scribe.models.options import FileQuality, ModelSize, TranscriptionMethod, VerificationPolicy
from scribe.utils.theme import ScribeTheme
from scribe.utils.validation import sanitize_meeting_name, validate_language_code

if TYPE_CHECKING:
    from scribe.core.transcriber import Transcriber as TranscriberType
    from scribe.models.config import ScribeConfig as ScribeConfigType
    from scribe.models.session import TranscriptionSession as TranscriptionSessionType

SUPPORTED_COOKIE_BROWSERS: frozenset[str] = frozenset(
    {
        "brave",
        "chrome",
        "chromium",
        "edge",
        "firefox",
        "opera",
        "safari",
        "vivaldi",
    }
)


@dataclass(frozen=True, slots=True)
class TranscribeCommandRequest:
    """Validated user inputs for `scribe transcribe`."""

    audio_file: Path
    output_dir: Path | None = None
    method: TranscriptionMethod = "auto"
    openrouter_max_spend: float | None = None
    model: ModelSize | None = None
    quality: FileQuality | None = None
    verification: VerificationPolicy | None = None
    verification_model: ModelSize | None = None
    language: str | None = None
    no_docx: bool = False
    notes: bool | None = None
    keep_all: bool = False
    joke: bool | None = None
    meme: bool | None = None
    vocabulary: str | None = None
    output_format: str | None = None
    diarize: bool | None = None
    diarizer: str | None = None
    name_speakers: bool | None = None


@dataclass(frozen=True, slots=True)
class UrlCommandRequest:
    """Validated user inputs for `scribe url`."""

    source_url: str
    output_dir: Path | None = None
    method: TranscriptionMethod = "auto"
    openrouter_max_spend: float | None = None
    model: ModelSize | None = None
    quality: FileQuality | None = None
    verification: VerificationPolicy | None = None
    verification_model: ModelSize | None = None
    language: str | None = None
    no_docx: bool = False
    notes: bool | None = None
    keep_all: bool = False
    joke: bool | None = None
    meme: bool | None = None
    vocabulary: str | None = None
    keep_download: bool = False
    cookies: str | None = None
    output_format: str | None = None
    diarize: bool | None = None
    diarizer: str | None = None
    name_speakers: bool | None = None


@dataclass(frozen=True, slots=True)
class BatchCommandRequest:
    """Validated user inputs for `scribe batch`."""

    input_files: list[Path]
    output_dir: Path | None = None
    output_format: str | None = None
    method: TranscriptionMethod = "auto"
    openrouter_max_spend: float | None = None
    model: ModelSize | None = None
    quality: FileQuality | None = None
    verification: VerificationPolicy | None = None
    verification_model: ModelSize | None = None
    language: str | None = None
    no_docx: bool = False
    notes: bool | None = None
    joke: bool | None = None
    meme: bool | None = None
    vocabulary: str | None = None
    continue_on_error: bool = True
    diarize: bool | None = None
    diarizer: str | None = None
    name_speakers: bool | None = None


@dataclass(frozen=True, slots=True)
class TranscribeCommandDeps:
    """Explicit runtime collaborators for transcribe, url, and batch commands."""

    console: Any
    logger: Any
    show_banner: Callable[[Any], None]
    load_config: Callable[[float | None], ScribeConfigType]
    apply_diarization_options: Callable[
        [ScribeConfigType, bool | None, str | None, bool | None], None
    ]
    validate_file_path: Callable[[str], Path]
    setup_logging: Callable[[str, Path], Any]
    get_current_log_file: Callable[[], Path | None]
    session_factory: Callable[[str], TranscriptionSessionType]
    transcriber_factory: Callable[[ScribeConfigType], TranscriberType]
    skips_local_preconversion: Callable[[Any], bool]
    place_transcript_in_output_dir: Callable[[Path, Path, TranscriptionSessionType | None], Path]
    write_structured_outputs: Callable[
        [
            TranscriberType,
            Path,
            ScribeConfigType,
            str | None,
            TranscriptionSessionType | None,
        ],
        list[tuple[str, Path]],
    ]
    display_output_files: Callable[..., None]
    txt_to_docx: Callable[[Path], Path | None]
    generate_transcript_joke: Callable[..., Any]
    resolve_feature: Callable[[bool | None, bool], bool]
    persist_failed_session: Callable[
        [TranscriptionSessionType | None, Path | None, BaseException], Path | None
    ]
    persist_terminal_session_error: Callable[..., Path | None]
    exit_on_cli_error: Callable[..., NoReturn]
    get_logger: Callable[[str], Any]


def _machine_id() -> str:
    """Generate a stable non-cryptographic machine identifier for progress timing."""
    machine_info = f"{platform.node()}-{platform.processor()}"
    return hashlib.md5(machine_info.encode(), usedforsecurity=False).hexdigest()[:16]


def _apply_language_option(
    config: ScribeConfigType,
    language: str | None,
    *,
    console: Any,
    show_hint: bool = True,
) -> None:
    """Validate and apply `--language` to the active configuration."""
    if not language:
        return
    try:
        validated_lang = (
            None if language.strip().lower() == "auto" else validate_language_code(language)
        )
        config.default_language = validated_lang
        if validated_lang is None:
            config.auto_detect_language = True
    except ValidationError as exc:
        console.print(f"[red]Invalid language code: {escape(language)}[/red]")
        if show_hint:
            console.print(
                "[dim]Use 2-letter ISO 639-1 codes (e.g., 'en', 'es', 'fr', 'de', 'zh', 'ja')[/dim]"
            )
        raise typer.Exit(1) from exc


def _require_explicit_cloud_key(method: str, config: ScribeConfigType, console: Any) -> None:
    """Fail fast when an explicit cloud transcription method has no API key."""
    if method == "openai" and not config.openai_api_key:
        console.print(
            "[red]--method openai needs an OpenAI API key.[/red] "
            "Set OPENAI_API_KEY in your environment or .env, or run `scribe init`. "
            "For local transcription use --method local."
        )
        raise typer.Exit(1)
    if method == "openrouter" and not config.openrouter_api_key:
        console.print(
            "[red]--method openrouter needs an OpenRouter API key.[/red] "
            "Set OPENROUTER_API_KEY in your environment or .env, or run `scribe init`. "
            "For local transcription use --method local."
        )
        raise typer.Exit(1)


def _format_brief_duration(seconds: float | None) -> str:
    if not seconds or seconds <= 0:
        return ""
    mins = int(seconds / 60)
    if mins > 0:
        return f"{mins} min"
    return f"{max(1, round(seconds))}s"


def _load_optional_vocabulary(
    vocabulary: str | None,
    *,
    console: Any,
    trailing_blank: bool = True,
) -> Any | None:
    """Load an optional glossary or custom vocabulary file."""
    if not vocabulary:
        return None
    from scribe.utils.vocabulary import CustomVocabulary

    try:
        custom_vocab = CustomVocabulary.load(vocabulary)
        console.print(f"[cyan]Loaded {len(custom_vocab)} custom vocabulary terms[/cyan]")
        if trailing_blank:
            console.print()
        return custom_vocab
    except Exception as exc:
        console.print(f"[red]Failed to load vocabulary: {escape(str(exc))}[/red]")
        raise typer.Exit(1) from exc


def _validate_cookies_browser(cookies_browser: str | None, *, console: Any) -> str | None:
    """Validate an explicit browser name for yt-dlp cookie extraction."""
    if not cookies_browser:
        return None
    normalized = cookies_browser.lower()
    if normalized not in SUPPORTED_COOKIE_BROWSERS:
        console.print(
            f"[red]Unsupported --cookies value '{escape(cookies_browser)}'. "
            f"Choose one of: {', '.join(sorted(SUPPORTED_COOKIE_BROWSERS))}.[/red]"
        )
        raise typer.Exit(1)
    console.print(
        f"[{ScribeTheme.TEXT_MUTED}]Reading {normalized} cookies for the download "
        f"(grants the site access to that browser's session).[/{ScribeTheme.TEXT_MUTED}]"
    )
    return normalized


def _prepare_audio_for_method(
    *,
    audio_path: Path,
    chosen_method: TranscriptionMethod,
    transcriber: Any,
    config: ScribeConfigType,
    workspace: AudioWorkspace,
    deps: TranscribeCommandDeps,
    unified_progress: Any | None = None,
    show_ffmpeg_tip: bool = False,
    show_batch_progress: bool = False,
) -> Path:
    """Prepare local or cloud input media for the selected transcription backend."""
    console = deps.console
    source_path = audio_path
    try:
        audio_path = combine_recording_tracks(source_path, workspace.output_for, console)
    except ProcessError as exc:
        if unified_progress is None and show_batch_progress:
            raise
        console.print(f"[bold red]Conversion failed:[/bold red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    if chosen_method == "local":
        if unified_progress is not None:
            unified_progress.update_phase("preparing", 0.0)
        if deps.skips_local_preconversion(transcriber):
            if unified_progress is not None:
                unified_progress.update_phase("preparing", 1.0)
            return audio_path
        try:
            from scribe.core.converter import Converter

            converter = Converter()
            if unified_progress is not None:
                prepared = converter.convert_to_wav(
                    audio_path,
                    output_file=workspace.output_for(source_path, "_16k_mono.wav"),
                    show_progress=False,
                    progress_callback=lambda p: unified_progress.update_phase("preparing", p),
                    normalize=config.audio_frontend != "raw",
                )
                unified_progress.update_phase("preparing", 1.0)
                return prepared
            return converter.convert_to_wav(
                audio_path,
                output_file=workspace.output_for(source_path, "_16k_mono.wav"),
                show_progress=show_batch_progress,
                normalize=config.audio_frontend != "raw",
            )
        except ProcessError as exc:
            if unified_progress is None and show_batch_progress:
                raise
            console.print(f"[bold red]Conversion failed:[/bold red] {exc}")
            if show_ffmpeg_tip:
                console.print(
                    "[yellow]Tip: Check that ffmpeg is installed and the audio file is valid[/yellow]"
                )
            raise typer.Exit(1) from exc
        except Exception as exc:
            if unified_progress is None and show_batch_progress:
                raise
            console.print(f"[bold red]Unexpected conversion error:[/bold red] {exc}")
            raise typer.Exit(1) from exc

    if chosen_method == "openai":
        try:
            file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        except (FileNotFoundError, OSError) as exc:
            if unified_progress is None and show_batch_progress:
                raise
            console.print(f"[bold red]Error:[/bold red] Cannot access file: {audio_path}")
            raise typer.Exit(1) from exc

        if file_size_mb > 24:
            if unified_progress is None and show_batch_progress:
                console.print(f"[yellow]File is {file_size_mb:.0f}MB, compressing...[/yellow]")
            else:
                console.print(
                    f"[yellow]File is {file_size_mb:.0f}MB (OpenAI limit is 25MB)[/yellow]"
                )
                console.print("[cyan]Converting to compressed MP3...[/cyan]")
            try:
                from scribe.core.converter import Converter
                from scribe.core.openai_api import splits_long_audio

                converter = Converter()
                prepared = converter.convert_to_mp3(
                    audio_path,
                    output_file=workspace.output_for(source_path, "_converted.mp3"),
                    bitrate=48,
                )
                compressed_size_mb = prepared.stat().st_size / (1024 * 1024)
                if compressed_size_mb > 24 and not splits_long_audio(prepared):
                    raise TranscriptionError(
                        f"Compressed file is still too large ({compressed_size_mb:.1f}MB). "
                        "Use --method local for this recording."
                    )
                if unified_progress is not None:
                    console.print(f"Converted to MP3 ({compressed_size_mb:.1f}MB)")
            except ProcessError as exc:
                if unified_progress is None and show_batch_progress:
                    raise
                console.print(f"[bold red]Conversion failed:[/bold red] {exc}")
                if show_ffmpeg_tip:
                    console.print(
                        "[yellow]Tip: Check that ffmpeg is installed and the audio file is valid[/yellow]"
                    )
                raise typer.Exit(1) from exc
            except ScribeError:
                raise
            except Exception as exc:
                if unified_progress is None and show_batch_progress:
                    raise
                console.print(f"[bold red]Unexpected conversion error:[/bold red] {exc}")
                raise typer.Exit(1) from exc
        else:
            prepared = audio_path

        if unified_progress is not None:
            console.print()
        return prepared

    # OpenRouter owns normalization and bounded chunking directly.
    if unified_progress is not None:
        unified_progress.update_phase("preparing", 1.0)
    return audio_path


def _transcribe_with_progress(
    *,
    transcriber: TranscriberType,
    audio_file: Path,
    chosen_method: TranscriptionMethod,
    session: TranscriptionSessionType,
    custom_vocab: Any | None,
    unified_progress: Any,
) -> Path:
    """Run transcription while refreshing the unified progress indicator."""
    unified_progress.update_phase("transcribing", 0.0)
    transcription_done = threading.Event()

    def update_transcription_progress() -> None:
        while not transcription_done.is_set():
            unified_progress.refresh()
            time.sleep(unified_progress.frame_delay)

    progress_thread = threading.Thread(target=update_transcription_progress, daemon=True)
    progress_thread.start()
    try:
        transcript_path = transcriber.transcribe(
            audio_file,
            method=chosen_method,
            session=session,
            custom_vocabulary=custom_vocab,
        )
    finally:
        transcription_done.set()
        progress_thread.join(timeout=1.0)

    unified_progress.update_phase("transcribing", 1.0)
    return transcript_path


def _generate_derived_artifacts(
    *,
    transcript_path: Path,
    config: ScribeConfigType,
    session: TranscriptionSessionType,
    deps: TranscribeCommandDeps,
    active_logger: Any,
    no_docx: bool,
    will_generate_notes: bool,
    will_generate_joke: bool,
    will_generate_meme: bool,
    unified_progress: Any | None = None,
) -> tuple[Path | None, list[str]]:
    """Generate requested DOCX, notes, joke, and meme artifacts without losing the transcript."""
    if unified_progress is not None:
        unified_progress.update_phase("finishing", 0.0, "Creating DOCX")
    artifact_errors: list[str] = review_errors(session)

    if not no_docx:
        try:
            docx_path = deps.txt_to_docx(transcript_path)
            if docx_path is not None:
                session.add_file(docx_path, "docx")
        except Exception as exc:
            reason = f"DOCX generation failed: {exc}"
            artifact_errors.append(reason)
            active_logger.error(reason)

    notes_path: Path | None = None
    if will_generate_notes:
        if unified_progress is not None:
            unified_progress.update_phase("finishing", 0.2, "Generating notes")
        try:
            from scribe.utils.notes_generator import NotesGenerator

            if unified_progress is not None:
                notes_generator = NotesGenerator(
                    api_key=None,
                    model=config.notes_model,
                    provider_name=None,
                )
                notes_path = notes_generator.generate_notes(
                    transcript_path,
                    progress_callback=lambda phase: unified_progress.update_phase(
                        "finishing", 0.2, f"Notes: {phase}"
                    ),
                )
            else:
                notes_generator = NotesGenerator(api_key=None, model=config.notes_model)
                with notes_progress(deps.console) as report_phase:
                    notes_path = notes_generator.generate_notes(
                        transcript_path,
                        progress_callback=report_phase,
                    )
            session.add_file(notes_path, "notes")
        except Exception as exc:
            reason = f"Notes generation failed: {exc}"
            artifact_errors.append(reason)
            active_logger.error(reason)

    if will_generate_joke:
        if unified_progress is not None:
            unified_progress.update_phase("finishing", 0.6, "Generating joke")
        try:
            result = deps.generate_transcript_joke(transcript_path)
            if result:
                joke_text, comedy_style = result
                session.joke_data = {"text": joke_text, "style": comedy_style}
            else:
                artifact_errors.append("Joke generation returned no result")
        except Exception as exc:
            reason = f"Joke generation failed: {exc}"
            artifact_errors.append(reason)
            active_logger.error(reason)

    if will_generate_meme:
        from scribe.utils.meme_generator import generate_meeting_meme

        if unified_progress is not None:

            def meme_progress(attempt: int, max_attempts: int, score: float | None) -> None:
                if score is None:
                    unified_progress.update_phase(
                        "finishing", 0.8, f"Generating meme (attempt {attempt}/{max_attempts})"
                    )
                else:
                    unified_progress.update_phase(
                        "finishing",
                        0.8,
                        f"Refining meme (score: {score:.1f}/10, attempt {attempt}/{max_attempts})",
                    )

            unified_progress.update_phase("finishing", 0.8, "Generating meme")
            meme_kwargs: dict[str, Any] = {
                "output_dir": config.output_folder,
                "api_key": None,
                "progress_callback": meme_progress,
            }
        else:
            meme_kwargs = {
                "output_dir": config.output_folder,
                "api_key": None,
            }
        try:
            meme_result = generate_meeting_meme(transcript_path, **meme_kwargs)
            if meme_result:
                meme_path = (
                    meme_result["final_path"] if isinstance(meme_result, dict) else meme_result
                )
                session.add_file(meme_path, "meme")
            else:
                artifact_errors.append("Meme generation returned no result")
        except Exception as exc:
            reason = f"Meme generation failed: {exc}"
            artifact_errors.append(reason)
            active_logger.error(reason)

    return notes_path, artifact_errors


def _ensure_non_empty_transcript(transcript_path: Path | None) -> Path:
    """Confirm that transcription wrote a non-empty file before archiving it."""
    if not transcript_path or not transcript_path.exists():
        raise TranscriptionError("Transcription produced no output file")
    if transcript_path.stat().st_size < 10:
        raise TranscriptionError("Transcription output file is empty")
    return transcript_path


def run_transcribe_command(
    request: TranscribeCommandRequest,
    deps: TranscribeCommandDeps,
) -> None:
    """Execute `scribe transcribe` behind a typed command boundary."""
    console = deps.console
    unified_progress = None
    config: ScribeConfigType | None = None
    session: TranscriptionSessionType | None = None
    summary_saved = False
    incomplete_run = False
    workspace = AudioWorkspace()
    try:
        config = deps.load_config(request.openrouter_max_spend)

        if request.model:
            config.default_model = request.model
        if request.quality is not None:
            config.transcription_quality = request.quality
        apply_review_options(config, request.verification, request.verification_model)
        _apply_language_option(config, request.language, console=console, show_hint=True)
        if request.keep_all:
            config.keep_intermediate_files = True
        workspace.keep = config.keep_intermediate_files
        deps.apply_diarization_options(
            config, request.diarize, request.diarizer, request.name_speakers
        )
        if request.output_dir is not None:
            config.output_folder = request.output_dir.expanduser().resolve()

        # Fail fast on an explicit cloud request with no API key before any work starts.
        _require_explicit_cloud_key(request.method, config, console)

        custom_vocab = _load_optional_vocabulary(
            request.vocabulary, console=console, trailing_blank=True
        )

        audio_path = deps.validate_file_path(str(request.audio_file))

        meeting_name = request.audio_file.stem
        deps.setup_logging(meeting_name, config.log_folder)

        from scribe.utils.audio import get_audio_duration

        audio_duration = get_audio_duration(audio_path)
        duration_label = _format_brief_duration(audio_duration)

        will_generate_notes = deps.resolve_feature(request.notes, config.enable_notes)
        will_generate_joke = deps.resolve_feature(request.joke, config.enable_joke)
        will_generate_meme = deps.resolve_feature(request.meme, config.enable_meme)
        include_api_features = will_generate_notes or will_generate_joke or will_generate_meme

        outputs = ["transcript"]
        if will_generate_notes:
            outputs.append("notes")
        if will_generate_joke:
            outputs.append("joke")
        if will_generate_meme:
            outputs.append("meme")

        deps.show_banner(console)
        panel_lines = [
            f"[{ScribeTheme.TEXT_PRIMARY}]{escape(request.audio_file.name)}[/{ScribeTheme.TEXT_PRIMARY}]"
        ]
        details: list[str] = []
        if duration_label:
            details.append(duration_label)
        details.append(" | ".join(outputs))
        panel_lines.append(
            f"[{ScribeTheme.TEXT_MUTED}]{' | '.join(details)}[/{ScribeTheme.TEXT_MUTED}]"
        )
        console.print(
            Panel.fit("\n".join(panel_lines), border_style=ScribeTheme.PRIMARY_DIM, padding=(0, 1))
        )
        console.print()

        from scribe.utils.unified_progress import UnifiedProgress

        unified_progress = UnifiedProgress(
            audio_duration, machine_id=_machine_id(), include_api_features=include_api_features
        )
        unified_progress.start()

        session = deps.session_factory(meeting_name)
        session.log_file = deps.get_current_log_file()
        session.add_file(audio_path, "source")

        transcriber = deps.transcriber_factory(config)
        workspace.bind(transcriber)
        transcriber.review_phase_callback = lambda phase: unified_progress.update_phase(
            "transcribing", 0.0, phase
        )
        effective_method = config.default_method if request.method == "auto" else request.method
        chosen_method = transcriber.choose_method(effective_method)

        if effective_method == "auto" and chosen_method == "openai":
            gpu_reason = getattr(
                getattr(transcriber, "gpu_config", None), "reason", "local GPU not detected"
            )
            console.print(f"[yellow]Auto-selected OpenAI[/yellow] [dim]({gpu_reason})[/dim]")
            console.print(
                "[dim]Run `scribe info` if you expected local faster-whisper on your GPU.[/dim]"
            )
            console.print()

        prepared_audio = _prepare_audio_for_method(
            audio_path=audio_path,
            chosen_method=chosen_method,
            transcriber=transcriber,
            config=config,
            workspace=workspace,
            deps=deps,
            unified_progress=unified_progress,
            show_ffmpeg_tip=True,
        )

        transcript_path = _ensure_non_empty_transcript(
            _transcribe_with_progress(
                transcriber=transcriber,
                audio_file=prepared_audio,
                chosen_method=chosen_method,
                session=session,
                custom_vocab=custom_vocab,
                unified_progress=unified_progress,
            )
        )
        transcript_path = deps.place_transcript_in_output_dir(
            transcript_path, config.output_folder, session
        )
        structured_outputs = deps.write_structured_outputs(
            transcriber, transcript_path, config, request.output_format, session
        )

        notes_path, artifact_errors = _generate_derived_artifacts(
            transcript_path=transcript_path,
            config=config,
            session=session,
            deps=deps,
            active_logger=deps.logger,
            no_docx=request.no_docx,
            will_generate_notes=will_generate_notes,
            will_generate_joke=will_generate_joke,
            will_generate_meme=will_generate_meme,
            unified_progress=unified_progress,
        )

        if not request.keep_all:
            unified_progress.update_phase("finishing", 0.95, "Cleaning up")
            workspace.finish(session, None)

        unified_progress.update_phase("finishing", 1.0)

        error_message = "; ".join(artifact_errors) or None
        session.complete(
            success=not artifact_errors,
            error_message=error_message,
            outcome="partial" if artifact_errors else "success",
        )
        session.save_summary(config.output_folder)
        summary_saved = True
        unified_progress.complete(partial=bool(artifact_errors))
        console.print()

        if hasattr(session, "joke_data") and session.joke_data:
            console.print(f"[bold cyan]Joke:[/bold cyan] {escape(session.joke_data['text'])}")
            console.print()

        console.print()
        if artifact_errors:
            console.print("[bold yellow]Transcription Partial[/bold yellow]")
            console.print("[yellow]Incomplete requested outputs:[/yellow]")
            for reason in artifact_errors:
                console.print(f"  - {escape(reason)}")
        else:
            console.print("[bold green]Transcription Complete![/bold green]")
        console.print()
        console.print("[bold cyan]Output Files:[/bold cyan]")
        console.print()

        deps.display_output_files(
            transcript_path,
            docx_path=session.docx_file if not request.no_docx else None,
            structured_outputs=structured_outputs,
            notes_path=notes_path,
            meme_path=session.meme_file,
        )
        console.print()

        incomplete_run = bool(artifact_errors)

    except ScribeError as exc:
        deps.persist_terminal_session_error(
            session, config.output_folder if config else None, exc, summary_saved=summary_saved
        )
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except typer.Exit as exc:
        deps.persist_terminal_session_error(
            session, config.output_folder if config else None, exc, summary_saved=summary_saved
        )
        if exc.__cause__ is not None:
            deps.exit_on_cli_error(
                exc.__cause__, log_unexpected=not isinstance(exc.__cause__, ScribeError)
            )
        raise
    except Exception as exc:
        deps.persist_terminal_session_error(
            session, config.output_folder if config else None, exc, summary_saved=summary_saved
        )
        deps.exit_on_cli_error(exc)
    finally:
        if unified_progress is not None:
            if session is None or session.outcome in {"in_progress", "failed"}:
                unified_progress.fail()
            else:
                unified_progress.stop()
        workspace.finish(session, config.output_folder if config else None)

    if incomplete_run:
        raise typer.Exit(1)


def run_url_command(
    request: UrlCommandRequest,
    deps: TranscribeCommandDeps,
) -> None:
    """Execute `scribe url` behind a typed command boundary."""
    console = deps.console
    unified_progress = None
    downloaded_file: Path | None = None
    downloader: Any | None = None
    config: ScribeConfigType | None = None
    session: TranscriptionSessionType | None = None
    summary_saved = False
    incomplete_run = False
    workspace = AudioWorkspace()
    archive_pending = False
    try:
        from scribe.core.downloader import URLDownloader
        from scribe.utils.network import safe_url_for_logs
        from scribe.utils.validation import validate_media_url

        validated_url = validate_media_url(request.source_url)
        display_url = safe_url_for_logs(validated_url)

        config = deps.load_config(request.openrouter_max_spend)
        if request.output_dir is not None:
            config.output_folder = request.output_dir.expanduser().resolve()
        if request.model:
            config.default_model = request.model
        if request.quality is not None:
            config.transcription_quality = request.quality
        apply_review_options(config, request.verification, request.verification_model)
        deps.apply_diarization_options(
            config, request.diarize, request.diarizer, request.name_speakers
        )
        _apply_language_option(config, request.language, console=console, show_hint=True)
        if request.keep_all:
            config.keep_intermediate_files = True
        workspace.keep = config.keep_intermediate_files
        if request.keep_download:
            config.keep_downloads = True

        # Fail fast before downloading media if an explicit cloud provider lacks a key.
        _require_explicit_cloud_key(request.method, config, console)

        custom_vocab = _load_optional_vocabulary(
            request.vocabulary, console=console, trailing_blank=True
        )

        deps.setup_logging("url_download", config.log_folder)

        deps.show_banner(console)
        console.print(
            Panel.fit(
                "\n".join(
                    [
                        f"[{ScribeTheme.TEXT_PRIMARY}]downloading...[/{ScribeTheme.TEXT_PRIMARY}]",
                        f"[{ScribeTheme.TEXT_MUTED}]{display_url}[/{ScribeTheme.TEXT_MUTED}]",
                    ]
                ),
                border_style=ScribeTheme.PRIMARY_DIM,
                padding=(0, 1),
            )
        )
        console.print()

        download_dir = config.download_folder
        cookies_browser = _validate_cookies_browser(
            request.cookies or config.cookies_from_browser, console=console
        )
        downloader = URLDownloader(
            output_dir=download_dir,
            audio_only=config.download_audio_only,
            timeout=config.download_timeout,
            max_file_size_gb=config.max_file_size_gb,
            cookies_from_browser=cookies_browser,
        )

        with console.status(f"[{ScribeTheme.PRIMARY}]Downloading...[/{ScribeTheme.PRIMARY}]"):
            result = downloader.download(validated_url)

        downloaded_file = result.file_path
        meeting_name = sanitize_meeting_name(result.title)

        duration_label = _format_brief_duration(result.duration)
        duration_str = f" ({duration_label})" if duration_label else ""

        console.print(f"[green]Downloaded:[/green] {escape(result.title)}{duration_str}")
        console.print(f"[dim]File: {escape(str(downloaded_file))}[/dim]")
        console.print()

        audio_path = downloaded_file
        deps.setup_logging(meeting_name, config.log_folder)

        from scribe.utils.audio import get_audio_duration

        audio_duration = result.duration or get_audio_duration(audio_path)
        panel_duration_label = _format_brief_duration(audio_duration)

        will_generate_notes = deps.resolve_feature(request.notes, config.enable_notes)
        will_generate_joke = deps.resolve_feature(request.joke, config.enable_joke)
        will_generate_meme = deps.resolve_feature(request.meme, config.enable_meme)
        include_api_features = will_generate_notes or will_generate_joke or will_generate_meme

        outputs = ["transcript"]
        if will_generate_notes:
            outputs.append("notes")
        if will_generate_joke:
            outputs.append("joke")
        if will_generate_meme:
            outputs.append("meme")

        panel_lines = [
            f"[{ScribeTheme.TEXT_PRIMARY}]{escape(result.title)}[/{ScribeTheme.TEXT_PRIMARY}]"
        ]
        details: list[str] = []
        if panel_duration_label:
            details.append(panel_duration_label)
        details.append(" | ".join(outputs))
        panel_lines.append(
            f"[{ScribeTheme.TEXT_MUTED}]{' | '.join(details)}[/{ScribeTheme.TEXT_MUTED}]"
        )
        console.print(
            Panel.fit("\n".join(panel_lines), border_style=ScribeTheme.PRIMARY_DIM, padding=(0, 1))
        )
        console.print()

        from scribe.utils.unified_progress import UnifiedProgress

        unified_progress = UnifiedProgress(
            audio_duration, machine_id=_machine_id(), include_api_features=include_api_features
        )
        unified_progress.start()

        session = deps.session_factory(meeting_name)
        session.log_file = deps.get_current_log_file()
        session.add_file(audio_path, "source")
        session.add_file(audio_path, "download")

        transcriber = deps.transcriber_factory(config)
        workspace.bind(transcriber)
        transcriber.review_phase_callback = lambda phase: unified_progress.update_phase(
            "transcribing", 0.0, phase
        )
        effective_method = config.default_method if request.method == "auto" else request.method
        chosen_method = transcriber.choose_method(effective_method)

        prepared_audio = _prepare_audio_for_method(
            audio_path=audio_path,
            chosen_method=chosen_method,
            transcriber=transcriber,
            config=config,
            workspace=workspace,
            deps=deps,
            unified_progress=unified_progress,
            show_ffmpeg_tip=False,
        )

        transcript_path = _ensure_non_empty_transcript(
            _transcribe_with_progress(
                transcriber=transcriber,
                audio_file=prepared_audio,
                chosen_method=chosen_method,
                session=session,
                custom_vocab=custom_vocab,
                unified_progress=unified_progress,
            )
        )

        archive_pending = True
        transcript_path = deps.place_transcript_in_output_dir(
            transcript_path, config.output_folder, session
        )
        archive_pending = False

        structured_outputs = deps.write_structured_outputs(
            transcriber, transcript_path, config, request.output_format, session
        )

        notes_path, artifact_errors = _generate_derived_artifacts(
            transcript_path=transcript_path,
            config=config,
            session=session,
            deps=deps,
            active_logger=deps.logger,
            no_docx=request.no_docx,
            will_generate_notes=will_generate_notes,
            will_generate_joke=will_generate_joke,
            will_generate_meme=will_generate_meme,
            unified_progress=unified_progress,
        )

        if not request.keep_all:
            unified_progress.update_phase("finishing", 0.95, "Cleaning up")
            workspace.finish(session, None)

        unified_progress.update_phase("finishing", 1.0)

        error_message = "; ".join(artifact_errors) or None
        session.complete(
            success=not artifact_errors,
            error_message=error_message,
            outcome="partial" if artifact_errors else "success",
        )
        session.save_summary(config.output_folder)
        summary_saved = True
        unified_progress.complete(partial=bool(artifact_errors))
        console.print()

        if hasattr(session, "joke_data") and session.joke_data:
            console.print(f"[bold cyan]Joke:[/bold cyan] {escape(session.joke_data['text'])}")
            console.print()

        console.print()
        if artifact_errors:
            console.print("[bold yellow]Transcription Partial[/bold yellow]")
            console.print("[yellow]Incomplete requested outputs:[/yellow]")
            for reason in artifact_errors:
                console.print(f"  - {escape(reason)}")
        else:
            console.print("[bold green]Transcription Complete![/bold green]")
        if review_requires_source(session):
            console.print(
                "[yellow]Source audio retained for acoustic review; compare the timed report with the recording.[/yellow]"
            )
        console.print(f"[dim]Source: {validated_url}[/dim]")
        console.print()
        console.print("[bold cyan]Output Files:[/bold cyan]")
        console.print()

        deps.display_output_files(
            transcript_path,
            docx_path=session.docx_file if not request.no_docx else None,
            structured_outputs=structured_outputs,
            notes_path=notes_path,
            meme_path=session.meme_file,
        )
        console.print()

        incomplete_run = bool(artifact_errors)

    except ScribeError as exc:
        deps.persist_terminal_session_error(
            session, config.output_folder if config else None, exc, summary_saved=summary_saved
        )
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except typer.Exit as exc:
        deps.persist_terminal_session_error(
            session, config.output_folder if config else None, exc, summary_saved=summary_saved
        )
        if exc.__cause__ is not None:
            deps.exit_on_cli_error(
                exc.__cause__, log_unexpected=not isinstance(exc.__cause__, ScribeError)
            )
        raise
    except Exception as exc:
        deps.persist_terminal_session_error(
            session, config.output_folder if config else None, exc, summary_saved=summary_saved
        )
        deps.exit_on_cli_error(exc)
    finally:
        if unified_progress is not None:
            if session is None or session.outcome in {"in_progress", "failed"}:
                unified_progress.fail()
            else:
                unified_progress.stop()
        workspace.finish(session, config.output_folder if config else None)

        recoverable_download_output = preserve_download_outputs(session, downloaded_file)
        if archive_pending or recoverable_download_output or review_requires_source(session):
            console.print(
                "[yellow]Downloaded media and recoverable transcription outputs were retained. "
                "See the session summary for their paths.[/yellow]"
            )
        elif config is not None and not config.keep_downloads:
            try:
                if downloaded_file and downloaded_file.exists():
                    downloaded_file.unlink()
                    if session is not None:
                        session.add_cleaned_file(downloaded_file)
                    deps.logger.info(f"Cleaned up downloaded file: {downloaded_file}")
                if downloader is not None:
                    downloader.cleanup_owned_output_dir()
            except Exception as cleanup_err:
                deps.logger.warning(f"Could not clean up download: {cleanup_err}")
            else:
                if session is not None and session.end_time is not None:
                    try:
                        session.save_summary(config.output_folder)
                    except Exception as summary_err:
                        deps.logger.warning(
                            "Could not refresh session summary after URL cleanup: %s",
                            summary_err,
                        )

    if incomplete_run:
        raise typer.Exit(1)


def run_batch_command(
    request: BatchCommandRequest,
    deps: TranscribeCommandDeps,
) -> None:
    """Execute `scribe batch` behind a typed command boundary."""
    console = deps.console
    incomplete_run = False
    try:
        config = deps.load_config(request.openrouter_max_spend)
        if request.output_dir is not None:
            config.output_folder = request.output_dir.expanduser().resolve()
        if request.model:
            config.default_model = request.model
        if request.quality is not None:
            config.transcription_quality = request.quality
        apply_review_options(config, request.verification, request.verification_model)
        deps.apply_diarization_options(
            config, request.diarize, request.diarizer, request.name_speakers
        )
        _apply_language_option(config, request.language, console=console, show_hint=True)
        _require_explicit_cloud_key(request.method, config, console)

        custom_vocab = _load_optional_vocabulary(
            request.vocabulary, console=console, trailing_blank=False
        )

        results: list[BatchResult] = []
        valid_files: list[Path] = []
        for audio_file in request.input_files:
            if not audio_file.exists():
                console.print(
                    f"[yellow]Warning: File not found: {escape(str(audio_file))}[/yellow]",
                    soft_wrap=True,
                )
                results.append(
                    {"file": audio_file.name, "status": "failed", "error": "File not found"}
                )
                if not request.continue_on_error:
                    raise typer.Exit(1)
            else:
                valid_files.append(audio_file)

        if valid_files:
            deps.show_banner(console)
            console.print(
                Panel.fit(
                    f"[white]{len(valid_files)} file(s)[/white]",
                    border_style="cyan",
                    padding=(0, 1),
                )
            )
            console.print()

        will_generate_notes = deps.resolve_feature(request.notes, config.enable_notes)
        will_generate_joke = deps.resolve_feature(request.joke, config.enable_joke)
        will_generate_meme = deps.resolve_feature(request.meme, config.enable_meme)

        for idx, audio_file in enumerate(valid_files, 1):
            active_logger = deps.get_logger(__name__)
            session: TranscriptionSessionType | None = None
            workspace = AudioWorkspace(keep=config.keep_intermediate_files)
            console.print(
                f"[bold cyan]File {idx}/{len(valid_files)}:[/bold cyan] {escape(audio_file.name)}"
            )
            console.print()

            try:
                audio_path = deps.validate_file_path(str(audio_file))
                meeting_name = audio_file.stem
                active_logger = deps.setup_logging(meeting_name, config.log_folder)

                session = deps.session_factory(meeting_name)
                session.log_file = deps.get_current_log_file()
                session.add_file(audio_path, "source")

                transcriber = deps.transcriber_factory(config)
                workspace.bind(transcriber)
                transcriber.review_phase_callback = lambda phase: console.print(
                    f"[dim]{escape(phase)}[/dim]"
                )
                effective_method = (
                    config.default_method if request.method == "auto" else request.method
                )
                chosen_method = transcriber.choose_method(effective_method)

                audio_file_converted = _prepare_audio_for_method(
                    audio_path=audio_path,
                    chosen_method=chosen_method,
                    transcriber=transcriber,
                    config=config,
                    workspace=workspace,
                    deps=deps,
                    unified_progress=None,
                    show_ffmpeg_tip=False,
                    show_batch_progress=True,
                )

                transcript_path = _ensure_non_empty_transcript(
                    transcriber.transcribe(
                        audio_file_converted,
                        method=chosen_method,
                        session=session,
                        custom_vocabulary=custom_vocab,
                    )
                )
                transcript_path = deps.place_transcript_in_output_dir(
                    transcript_path, config.output_folder, session
                )
                deps.write_structured_outputs(
                    transcriber, transcript_path, config, request.output_format, session
                )

                _, artifact_errors = _generate_derived_artifacts(
                    transcript_path=transcript_path,
                    config=config,
                    session=session,
                    deps=deps,
                    active_logger=active_logger,
                    no_docx=request.no_docx,
                    will_generate_notes=will_generate_notes,
                    will_generate_joke=will_generate_joke,
                    will_generate_meme=will_generate_meme,
                    unified_progress=None,
                )

                workspace.finish(session, None)

                error_message = "; ".join(artifact_errors) or None
                session.complete(
                    success=not artifact_errors,
                    error_message=error_message,
                    outcome="partial" if artifact_errors else "success",
                )
                session.save_summary(config.output_folder)

                if artifact_errors:
                    results.append(
                        {
                            "file": audio_file.name,
                            "status": "partial",
                            "transcript": transcript_path,
                            "error": error_message or "Requested artifact was not generated",
                        }
                    )
                    console.print(f"[yellow]! Partial: {escape(audio_file.name)}[/yellow]")
                    for artifact_error in artifact_errors:
                        console.print(f"[dim]  {escape(artifact_error)}[/dim]")
                else:
                    results.append(
                        {
                            "file": audio_file.name,
                            "status": "success",
                            "transcript": transcript_path,
                        }
                    )
                    console.print(f"[green]+ Completed: {escape(audio_file.name)}[/green]")
                console.print()

            except Exception as exc:
                active_logger.error(f"Failed to process {audio_file}: {exc}")
                deps.persist_failed_session(session, config.output_folder, exc)
                results.append({"file": audio_file.name, "status": "failed", "error": str(exc)})
                console.print(f"[red]x Failed: {escape(audio_file.name)}[/red]")
                console.print(f"[dim]Error: {escape(str(exc))}[/dim]")
                console.print()

                if not request.continue_on_error:
                    break
            finally:
                workspace.finish(session, config.output_folder)

        console.print("-" * 60)
        console.print()
        console.print("[bold cyan]Batch Summary:[/bold cyan]")

        success_count = sum(1 for r in results if r["status"] == "success")
        partial_count = sum(1 for r in results if r["status"] == "partial")
        failed_count = sum(1 for r in results if r["status"] == "failed")

        console.print(f"  [green]+ Successful:[/green] {success_count}")
        console.print(f"  [yellow]! Partial:[/yellow] {partial_count}")
        console.print(f"  [red]x Failed:[/red] {failed_count}")
        console.print(f"  [dim]Output folder:[/dim] {escape(str(config.output_folder))}")
        console.print()

        if partial_count > 0 or failed_count > 0:
            console.print("[yellow]Incomplete files:[/yellow]")
            for batch_result in results:
                if batch_result["status"] in {"partial", "failed"}:
                    console.print(
                        f"  - {escape(str(batch_result['file']))} "
                        f"({escape(str(batch_result['status']))}): "
                        f"{escape(str(batch_result.get('error', 'Unknown error')))}"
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
