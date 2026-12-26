"""Typed command boundary for `scribe record` and `scribe rec`."""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import typer
from rich.markup import escape
from rich.table import Table

from scribe.cli.audio_workspace import AudioWorkspace
from scribe.cli.notes_progress import notes_progress
from scribe.cli.transcription_review import apply_review_options, review_errors
from scribe.core.audio_tracks import combine_recording_tracks
from scribe.exceptions import ProcessError, ScribeError, TranscriptionError
from scribe.models.options import FileQuality, ModelSize, TranscriptionMethod, VerificationPolicy
from scribe.utils.theme import ScribeTheme, file_uri
from scribe.utils.validation import sanitize_meeting_name

if TYPE_CHECKING:
    from scribe.core.transcriber import Transcriber as TranscriberType
    from scribe.models.config import ScribeConfig as ScribeConfigType
    from scribe.models.session import TranscriptionSession as TranscriptionSessionType


@dataclass(frozen=True, slots=True)
class RecordCommandRequest:
    """Validated user inputs for a `scribe record` / `scribe rec` invocation."""

    name: str | None = None
    check: bool = False
    auto_transcribe: bool = True
    method: TranscriptionMethod = "auto"
    openrouter_max_spend: float | None = None
    model: ModelSize | None = None
    quality: FileQuality | None = None
    verification: VerificationPolicy | None = None
    verification_model: ModelSize | None = None
    notes: bool | None = None
    joke: bool | None = None
    meme: bool | None = None


@dataclass(frozen=True, slots=True)
class RecordCommandDeps:
    """Explicit runtime collaborators for recording and post-recording workflows."""

    console: Any
    show_banner: Callable[[Any], None]
    config_factory: Callable[[], ScribeConfigType]
    load_config: Callable[[float | None], ScribeConfigType]
    setup_logging: Callable[[str, Path], Any]
    get_current_log_file: Callable[[], Path | None]
    session_factory: Callable[[str], TranscriptionSessionType]
    recorder_factory: Callable[[ScribeConfigType], Any]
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
    txt_to_docx: Callable[[Path], Path | None]
    generate_transcript_joke: Callable[..., Any]
    resolve_feature: Callable[[bool | None, bool], bool]
    notify_saved_summary: Callable[[Path], None]
    persist_terminal_session_error: Callable[..., Path | None]
    exit_on_cli_error: Callable[..., NoReturn]
    run_obs_preflight: Callable[[], int]


def run_obs_preflight_command(
    *,
    console: Any,
    config_factory: Callable[[], ScribeConfigType],
    recorder_factory: Callable[[ScribeConfigType], Any],
) -> int:
    """Run a read-only OBS WebSocket preflight for Quick Record."""
    from scribe.core.recording_media import low_recording_space_warning

    config = config_factory()
    recorder = recorder_factory(config)
    result = recorder.check_obs_preflight()

    status_style = {"pass": "green", "warn": "yellow", "fail": "red"}.get(result.status, "white")
    console.print("[bold cyan]OBS preflight[/bold cyan]")
    console.print(f"[{status_style}]{result.status.upper()}[/{status_style}] {result.message}")
    if result.endpoint:
        console.print(f"[dim]endpoint: {result.endpoint}[/dim]")
    if result.recording_active is not None:
        console.print(f"[dim]recording active: {result.recording_active}[/dim]")
    if result.details:
        console.print()
        for detail in result.details:
            console.print(f"[dim]- {escape(detail)}[/dim]")
    if result.fix_suggestion:
        console.print()
        console.print(f"[yellow]{escape(result.fix_suggestion)}[/yellow]")
    space_warning = low_recording_space_warning(config.output_folder)
    if space_warning is not None:
        console.print()
        console.print(f"[bold yellow]{escape(space_warning)}[/bold yellow]")
    return 0 if result.ok else 1


def _pause_for_windows_shortcut() -> None:
    """Keep dedicated Windows shortcut launcher windows open so results stay readable."""
    if sys.platform == "win32" and os.environ.get("SCRIBE_FROM_SHORTCUT"):
        with suppress(EOFError, KeyboardInterrupt):
            input("\n[Shortcut launcher] Press Enter to close this window...")


def _prepare_recording_audio(
    *,
    recording_path: Path,
    chosen_method: str,
    config: ScribeConfigType,
    transcriber: TranscriberType,
    workspace: AudioWorkspace,
    skips_local_preconversion: Callable[[Any], bool],
    console: Any,
) -> Path:
    """Prepare the recorded media file according to the selected transcription method."""
    source_path = recording_path
    try:
        recording_path = combine_recording_tracks(source_path, workspace.output_for, console)
    except ProcessError as exc:
        raise TranscriptionError(f"Recording conversion failed: {exc}") from exc
    if chosen_method == "local":
        if skips_local_preconversion(transcriber):
            console.print()
            console.print("[cyan]Transcribing locally...[/cyan]")
            return recording_path

        try:
            from scribe.core.converter import Converter

            converter = Converter()
            audio_file = converter.convert_to_wav(
                recording_path,
                output_file=workspace.output_for(source_path, "_16k_mono.wav"),
                normalize=config.audio_frontend != "raw",
            )
            console.print()
            console.print("[cyan]Transcribing locally...[/cyan]")
            return audio_file
        except ProcessError as exc:
            console.print(
                "[yellow]Tip: Check that ffmpeg is installed and the recording file is valid[/yellow]"
            )
            raise TranscriptionError(f"Recording conversion failed: {exc}") from exc
        except Exception as exc:
            raise TranscriptionError(f"Recording conversion failed: {exc}") from exc

    if chosen_method == "openai":
        try:
            file_size_mb = recording_path.stat().st_size / (1024 * 1024)
        except (FileNotFoundError, OSError) as exc:
            raise TranscriptionError(f"Cannot access recording file: {recording_path}") from exc

        if file_size_mb > 24:
            console.print(f"[yellow]File is {file_size_mb:.0f}MB (OpenAI limit is 25MB)[/yellow]")
            console.print("[cyan]Converting to compressed MP3...[/cyan]")
            try:
                from scribe.core.converter import Converter
                from scribe.core.openai_api import splits_long_audio

                converter = Converter()
                audio_file = converter.convert_to_mp3(
                    recording_path,
                    output_file=workspace.output_for(source_path, "_converted.mp3"),
                    bitrate=48,
                )
                compressed_size_mb = audio_file.stat().st_size / (1024 * 1024)
                if compressed_size_mb > 24 and not splits_long_audio(audio_file):
                    console.print(
                        "[yellow]Tip: Try using local GPU transcription for very long recordings[/yellow]"
                    )
                    raise TranscriptionError(
                        f"Compressed recording is still too large ({compressed_size_mb:.1f}MB)"
                    )
                console.print(f"Converted to MP3 ({compressed_size_mb:.1f}MB)")
            except ProcessError as exc:
                console.print(
                    "[yellow]Tip: Check that ffmpeg is installed and the recording file is valid[/yellow]"
                )
                raise TranscriptionError(f"Recording conversion failed: {exc}") from exc
            except Exception as exc:
                if isinstance(exc, TranscriptionError):
                    raise
                raise TranscriptionError(f"Recording conversion failed: {exc}") from exc
        else:
            audio_file = recording_path

        console.print()
        console.print("[cyan]Transcribing with OpenAI API...[/cyan]")
        return audio_file

    console.print()
    console.print("[cyan]Transcribing with OpenRouter...[/cyan]")
    return recording_path


def run_record_command(request: RecordCommandRequest, deps: RecordCommandDeps) -> None:
    """Execute `scribe record` behind an explicit typed boundary."""
    if request.check:
        raise typer.Exit(deps.run_obs_preflight())

    console = deps.console
    session: TranscriptionSessionType | None = None
    session_output_dir: Path | None = None
    summary_saved = False
    incomplete_run = False
    workspace = AudioWorkspace()

    try:
        config = deps.load_config(request.openrouter_max_spend)
        if request.model is not None:
            config.default_model = request.model
        if request.quality is not None:
            config.transcription_quality = request.quality
        apply_review_options(config, request.verification, request.verification_model)

        session_output_dir = config.output_folder
        workspace.keep = config.keep_intermediate_files

        deps.show_banner(console)

        from scribe.cli.consent import ensure_recording_consent

        if not ensure_recording_consent(console):
            raise typer.Exit(0)

        settings_table = Table(title="Recording Settings", show_header=False, box=None)
        settings_table.add_column("Setting", style=ScribeTheme.PRIMARY, no_wrap=True)
        settings_table.add_column("Value", style=ScribeTheme.TEXT_PRIMARY)

        settings_table.add_row("Output Folder", str(config.output_folder))
        settings_table.add_row(
            "Transcription", "Enabled (auto)" if request.auto_transcribe else "Disabled"
        )
        settings_table.add_row("Max Recording", f"{config.max_recording_hours:.1f}h")
        if request.auto_transcribe:
            settings_table.add_row("Method", request.method.upper())
            settings_table.add_row("Model", config.default_model)
            settings_table.add_row("Language", config.default_language or "auto")
            if request.method == "openrouter":
                settings_table.add_row(
                    "OpenRouter Guard", f"${config.openrouter_max_spend_usd:.2f} reported cost"
                )

        console.print(settings_table)
        console.print()

        meeting_name = request.name
        if not meeting_name:
            console.print("[dim]Press Ctrl+C to cancel[/dim]")
            meeting_name = typer.prompt("Meeting name", default="Meeting")

        meeting_name = sanitize_meeting_name(meeting_name)

        logger = deps.setup_logging(meeting_name, config.log_folder)

        session = deps.session_factory(meeting_name)
        session.log_file = deps.get_current_log_file()

        console.print(f"\n[cyan]Meeting:[/cyan] [white]{meeting_name}[/white]\n")

        recorder = deps.recorder_factory(config)
        recording_path = recorder.record(meeting_name)
        session.add_file(recording_path, "source")
        session.add_file(recording_path, "recording")

        console.print("\n[bold green]Media capture complete[/bold green]")
        console.print(f"File: {recording_path}\n")

        if not request.auto_transcribe:
            session.complete(success=True)
            summary_path = session.save_summary(config.output_folder)
            summary_saved = True
            deps.notify_saved_summary(summary_path)
            _pause_for_windows_shortcut()
            return

        console.print("[cyan]Starting automatic transcription...[/cyan]\n")
        artifact_errors: list[str] = review_errors(session)

        transcriber = deps.transcriber_factory(config)
        workspace.bind(transcriber)
        transcriber.review_phase_callback = lambda phase: console.print(
            f"[dim]{escape(phase)}[/dim]"
        )
        effective_method = config.default_method if request.method == "auto" else request.method
        chosen_method = transcriber.choose_method(effective_method)

        audio_file = _prepare_recording_audio(
            recording_path=recording_path,
            chosen_method=chosen_method,
            config=config,
            transcriber=transcriber,
            workspace=workspace,
            skips_local_preconversion=deps.skips_local_preconversion,
            console=console,
        )

        transcript_path = transcriber.transcribe(audio_file, method=chosen_method, session=session)
        if not transcript_path:
            raise TranscriptionError("Recording transcription produced no output file")
        if session.transcript_file != transcript_path:
            session.add_file(transcript_path, "transcript")
        transcript_path = deps.place_transcript_in_output_dir(
            transcript_path, config.output_folder, session
        )

        structured_outputs = (
            deps.write_structured_outputs(transcriber, transcript_path, config, None, session) or []
        )
        artifact_errors.extend(review_errors(session))

        try:
            docx_path = deps.txt_to_docx(transcript_path)
            if not docx_path:
                raise RuntimeError("no output file was returned")
            session.add_file(docx_path, "docx")
        except Exception as exc:
            reason = f"DOCX generation failed: {exc}"
            artifact_errors.append(reason)
            console.print(f"[yellow]{escape(reason)}[/yellow]")

        notes_path = None
        notes_requested = deps.resolve_feature(request.notes, config.enable_notes)
        if notes_requested:
            console.print("[cyan]Generating meeting notes...[/cyan]")
            try:
                from scribe.utils.notes_generator import NotesGenerator

                notes_generator = NotesGenerator(
                    api_key=None,
                    model=config.notes_model,
                    provider_name=None,
                )
                with notes_progress(console) as report_phase:
                    notes_path = notes_generator.generate_notes(
                        transcript_path, progress_callback=report_phase
                    )
                if not notes_path:
                    raise RuntimeError("no output file was returned")
                session.add_file(notes_path, "notes")
            except Exception as exc:
                reason = f"Notes generation failed: {exc}"
                artifact_errors.append(reason)
                logger.error(reason)
                console.print(f"[yellow]{escape(reason)}[/yellow]")

        try:
            workspace.finish(session, None)
        except Exception as exc:
            reason = f"Intermediate cleanup failed: {exc}"
            artifact_errors.append(reason)
            logger.warning(reason)
            console.print(f"[yellow]{escape(reason)}[/yellow]")

        joke_requested = deps.resolve_feature(request.joke, config.enable_joke)
        meme_requested = deps.resolve_feature(request.meme, config.enable_meme)
        logger.info("Humor flags: joke=%s meme=%s", joke_requested, meme_requested)

        if joke_requested:
            try:
                from scribe.utils.spinner import show_spinner

                with show_spinner("Generating joke"):
                    result = deps.generate_transcript_joke(transcript_path)
                if result:
                    from scribe.utils.joke_generator import ARCHETYPE_DISPLAY_NAMES

                    joke_text, comedy_style = result
                    style_display = ARCHETYPE_DISPLAY_NAMES.get(
                        comedy_style, comedy_style.replace("_", " ").title()
                    )
                    console.print()
                    console.print(f"[bold cyan]{style_display}:[/bold cyan]")
                    console.print(f"[white]{escape(joke_text)}[/white]")
                    console.print()
                    session.joke_data = {"text": joke_text, "style": comedy_style}
                else:
                    reason = "Joke generation returned no result"
                    artifact_errors.append(reason)
                    logger.warning(reason)
                    console.print(f"[yellow]{escape(reason)}[/yellow]")
            except Exception as exc:
                reason = f"Joke generation failed: {exc}"
                artifact_errors.append(reason)
                logger.error(reason)
                console.print(f"[yellow]{escape(reason)}[/yellow]")

        if meme_requested:
            try:
                from scribe.utils.meme_generator import generate_meeting_meme
                from scribe.utils.spinner import show_spinner

                with show_spinner("Generating meme") as spinner:
                    meme_result = generate_meeting_meme(
                        transcript_path,
                        output_dir=config.output_folder,
                        api_key=None,
                    )
                    if meme_result and meme_result.get("final_path"):
                        spinner.complete()
                    else:
                        spinner.error("Meme generation failed")
                if meme_result and meme_result.get("final_path"):
                    meme_path = meme_result["final_path"]
                    logger.info("Meme generated")
                    console.print()
                    session.add_file(meme_path, "meme")
                else:
                    reason = "Meme generation returned no result"
                    artifact_errors.append(reason)
                    logger.warning(reason)
                    console.print(f"[yellow]{escape(reason)}[/yellow]")
            except Exception as exc:
                reason = f"Meme generation failed: {exc}"
                artifact_errors.append(reason)
                logger.error(reason)
                console.print(f"[yellow]{escape(reason)}[/yellow]")

        error_message = "; ".join(artifact_errors) if artifact_errors else None
        session.complete(
            success=not artifact_errors,
            error_message=error_message,
            outcome="partial" if artifact_errors else "success",
        )
        summary_path = session.save_summary(config.output_folder)
        summary_saved = True
        incomplete_run = bool(artifact_errors)

        console.print()
        if incomplete_run:
            console.print("[bold yellow]Recording & Transcription Partial[/bold yellow]")
            console.print("[yellow]Incomplete requested outputs:[/yellow]")
            for reason in artifact_errors:
                console.print(f"  - {escape(reason)}")
        else:
            console.print("[bold green]Recording & Transcription Complete[/bold green]")
        deps.notify_saved_summary(summary_path)
        console.print()

        console.print("[bold cyan]Output:[/bold cyan]")
        console.print()

        def format_file_link(label: str, path: Path) -> str:
            return f"  {label:<11} [link={file_uri(path)}]{escape(str(path))}[/link]"

        console.print(format_file_link("Transcript:", transcript_path))
        if session.docx_file:
            console.print(format_file_link("Document:", session.docx_file))
        for label, structured_path in structured_outputs:
            console.print(format_file_link(f"{label}:", structured_path))
        if notes_path:
            console.print(format_file_link("Notes:", notes_path))
        console.print(format_file_link("Recording:", recording_path))
        if session.meme_file:
            console.print(format_file_link("Meme:", session.meme_file))
        console.print()

        _pause_for_windows_shortcut()

    except typer.Exit:
        raise
    except ScribeError as exc:
        deps.persist_terminal_session_error(
            session, session_output_dir, exc, summary_saved=summary_saved
        )
        deps.exit_on_cli_error(exc, log_unexpected=False)
    except Exception as exc:
        deps.persist_terminal_session_error(
            session, session_output_dir, exc, summary_saved=summary_saved
        )
        deps.exit_on_cli_error(exc)
    finally:
        workspace.finish(session, session_output_dir)
    if incomplete_run:
        raise typer.Exit(1)
