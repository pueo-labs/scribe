"""
Main CLI interface for Scribe using Typer.

This module provides the command-line interface with commands for
transcription, recording, and system information.
"""

from __future__ import annotations

import math
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer
from rich.markup import escape

from scribe import __version__
from scribe.cli.dependencies import (
    GPUConfig,
    OBSRecorder,
    ScribeConfig,
    Transcriber,
    TranscriptionSession,
    generate_transcript_joke,
    txt_to_docx,
)
from scribe.cli.errors import exit_on_cli_error
from scribe.cli.root_help import root_help_text
from scribe.cli.voice_session import voice_app
from scribe.exceptions import ScribeError
from scribe.models.options import FileQuality, ModelSize, TranscriptionMethod, VerificationPolicy
from scribe.utils.logging import console, get_current_log_file, get_logger, setup_logging
from scribe.utils.ollama_models import DEFAULT_OLLAMA_MODEL
from scribe.utils.validation import validate_file_path

if TYPE_CHECKING:
    from scribe.core.transcriber import Transcriber as TranscriberType
    from scribe.models.config import ScribeConfig as ScribeConfigType
    from scribe.models.session import (
        TranscriptionSession as TranscriptionSessionType,
    )

# Suppress TorchAudio MP3 warnings
warnings.filterwarnings("ignore", message=".*MPEG_LAYER_III.*")

logger = get_logger(__name__)

_TRANSCRIPTION_METHOD_HELP = (
    "Method: auto/local $0 local (GPU or CPU); openai/openrouter paid cloud (opt-in)"
)
_OPENROUTER_MAX_SPEND_HELP = (
    "OpenRouter reported-cost guard per input file in USD; defaults to config ($5). "
    "Set a provider key limit for an absolute cap."
)


def _validate_openrouter_max_spend(value: float | None) -> float | None:
    """Reject unusable per-run OpenRouter spend guards during CLI parsing."""
    if value is not None and (not math.isfinite(value) or not 0 < value <= 1000):
        raise typer.BadParameter("must be finite and greater than 0, up to 1000")
    return value


def _validate_output_format(value: str | None) -> str | None:
    """Reject unknown --format names up front before any audio work starts."""
    if value is None:
        return None
    from scribe.utils.transcript_writers import validate_output_formats

    try:
        validate_output_formats(value)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return value


def _load_transcription_config(openrouter_max_spend: float | None) -> ScribeConfigType:
    """Load validated configuration with an optional per-run spend override."""
    if openrouter_max_spend is None:
        return ScribeConfig()
    return ScribeConfig(openrouter_max_spend_usd=openrouter_max_spend)


from scribe.cli.artifacts import MusicResult
from scribe.cli.artifacts import (
    display_output_files as _display_output_files_impl,
)
from scribe.cli.artifacts import (
    notify_saved_summary as _notify_saved_summary_impl,
)
from scribe.cli.artifacts import (
    persist_failed_session as _persist_failed_session_impl,
)
from scribe.cli.artifacts import (
    persist_music_session as _persist_music_session_impl,
)
from scribe.cli.artifacts import (
    persist_terminal_session_error as _persist_terminal_session_error_impl,
)
from scribe.cli.artifacts import (
    place_transcript_in_output_dir as _place_transcript_in_output_dir_impl,
)
from scribe.cli.artifacts import (
    warn_saved_outcome_error as _warn_saved_outcome_error_impl,
)
from scribe.cli.artifacts import (
    write_structured_outputs as _write_structured_outputs_impl,
)


def _place_transcript_in_output_dir(
    transcript_path: Path,
    output_dir: Path,
    session: TranscriptionSessionType | None,
) -> Path:
    """Atomically archive a transcript in the resolved output directory."""
    return _place_transcript_in_output_dir_impl(transcript_path, output_dir, session, logger=logger)


def _write_structured_outputs(
    transcriber: TranscriberType,
    transcript_path: Path,
    config: ScribeConfigType,
    format_override: str | None,
    session: TranscriptionSessionType | None = None,
) -> list[tuple[str, Path]]:
    """Write each format independently and record failures alongside saved artifacts."""
    return _write_structured_outputs_impl(
        transcriber,
        transcript_path,
        config,
        format_override,
        session,
        console=console,
        logger=logger,
    )


def _display_output_files(
    transcript_path: Path | None,
    *,
    docx_path: Path | None,
    structured_outputs: list[tuple[str, Path]],
    notes_path: Path | None,
    meme_path: Path | None,
) -> None:
    """Print every saved transcript, document, structured output, notes, and meme file."""
    _display_output_files_impl(
        console,
        transcript_path,
        docx_path=docx_path,
        structured_outputs=structured_outputs,
        notes_path=notes_path,
        meme_path=meme_path,
    )


def _show_command_banner(console: Any) -> None:
    """Commands start on their own content. The wordmark is not shown here."""
    del console


def _resolve_feature(override: bool | None, config_default: bool) -> bool:
    """Resolve whether a paid AI feature should run for this invocation.

    Each of the notes/joke/meme features is a tri-state per-run flag
    (``--notes/--no-notes`` etc.): ``None`` means "no per-run flag was given,
    fall back to the config default"; ``True``/``False`` are an explicit
    per-run override that wins over the config. This is the single source of
    truth so the display panel and the generation step can never disagree.
    """
    return config_default if override is None else override


def _persist_failed_session(
    session: TranscriptionSessionType | None,
    output_dir: Path | None,
    error: BaseException,
) -> Path | None:
    """Persist a started failed session without masking the original command error."""
    return _persist_failed_session_impl(session, output_dir, error, console=console, logger=logger)


def _notify_saved_summary(summary_path: Path, label: str = "Session summary") -> None:
    """Show a saved evidence path without allowing terminal failure to change its outcome."""
    _notify_saved_summary_impl(summary_path, console=console, logger=logger, label=label)


def _warn_saved_outcome_error(error: BaseException) -> None:
    """Log a post-save command error through the module logger without masking it."""
    _warn_saved_outcome_error_impl(error, logger=logger)


def _persist_terminal_session_error(
    session: TranscriptionSessionType | None,
    output_dir: Path | None,
    error: BaseException,
    *,
    summary_saved: bool,
) -> Path | None:
    """Persist a failure unless a durable terminal outcome already exists."""
    return _persist_terminal_session_error_impl(
        session,
        output_dir,
        error,
        summary_saved=summary_saved,
        console=console,
        logger=logger,
    )


def _persist_music_session(
    session: TranscriptionSessionType,
    result: MusicResult,
    output_dir: Path,
) -> Path | None:
    """Persist one terminal track result without hiding summary-write failures."""
    return _persist_music_session_impl(session, result, output_dir, console=console, logger=logger)


def _skips_local_preconversion(transcriber: Any) -> bool:
    """True when a real Transcriber reads original media directly in bounded max mode."""
    checker = getattr(transcriber, "_uses_bounded_faster_whisper", None)
    return callable(checker) and checker() is True


# Custom help formatter that's minimal and clean
class CleanGroup(typer.core.TyperGroup):
    """Custom group with minimal, elite-tier help formatting."""

    def format_help(self, _: Any, __: Any) -> None:
        """Show start-here help. The wordmark appears only for a bare invocation."""
        from rich.console import Console

        from scribe.utils.banner import show_banner
        from scribe.utils.terminal_ui import get_terminal_ui_config

        help_console = Console(no_color=not get_terminal_ui_config().use_color)
        if len(sys.argv) <= 1:
            show_banner(help_console)
            help_console.print()
        for line in root_help_text(__version__).splitlines():
            help_console.print(line, style="default", highlight=False)


app = typer.Typer(
    name="scribe",
    cls=CleanGroup,
    add_completion=False,  # Remove shell completion clutter
    # Click's plain formatter keeps redirected help ASCII-only and preserves
    # complete long option names in narrow Windows shells.
    rich_markup_mode=None,
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)

app.add_typer(voice_app, name="voice")


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"scribe {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        None,
        "--version",
        "-V",
        is_eager=True,
        callback=_version_callback,
        help="Show the Scribe version and exit",
    ),
) -> None:
    """Scribe: local-first speech transcription, notes, and humor."""
    from scribe.models.config import ignored_env_file

    if (ignored := ignored_env_file()) is not None:
        typer.echo(
            f"Note: {ignored} is not used. Set SCRIBE_ENV_FILE to its path if you trust it.",
            err=True,
        )


def _apply_diarization_options(
    config: ScribeConfigType,
    diarize: bool | None,
    diarizer: str | None,
    name_speakers: bool | None = None,
) -> None:
    """Apply --diarize/--diarizer/--name-speakers, rejecting unknown backend names."""
    from scribe.core.diarization.registry import DIARIZER_CHOICES, NONE, normalize_diarizer

    if name_speakers is not None:
        config.name_speakers = name_speakers
    if diarize is not None:
        config.enable_speaker_diarization = diarize
    elif name_speakers is True:
        config.enable_speaker_diarization = True
    if diarizer is None:
        return
    name = normalize_diarizer(diarizer)
    if name not in DIARIZER_CHOICES:
        console.print(
            f"[red]Unknown --diarizer '{escape(diarizer)}'.[/red] "
            f"Choose one of: {', '.join(DIARIZER_CHOICES)}."
        )
        raise typer.Exit(1)
    config.diarization_backend = name
    if diarize is None:
        config.enable_speaker_diarization = name != NONE


def _build_transcribe_deps() -> Any:
    """Assemble runtime collaborators for transcribe, url, and batch commands."""
    from scribe.cli.transcribe_cmd import TranscribeCommandDeps

    return TranscribeCommandDeps(
        console=console,
        logger=logger,
        show_banner=_show_command_banner,
        load_config=_load_transcription_config,
        apply_diarization_options=_apply_diarization_options,
        validate_file_path=validate_file_path,
        setup_logging=setup_logging,
        get_current_log_file=get_current_log_file,
        session_factory=TranscriptionSession.create,
        transcriber_factory=Transcriber,
        skips_local_preconversion=_skips_local_preconversion,
        place_transcript_in_output_dir=_place_transcript_in_output_dir,
        write_structured_outputs=_write_structured_outputs,
        display_output_files=_display_output_files,
        txt_to_docx=txt_to_docx,
        generate_transcript_joke=generate_transcript_joke,
        resolve_feature=_resolve_feature,
        persist_failed_session=_persist_failed_session,
        persist_terminal_session_error=_persist_terminal_session_error,
        exit_on_cli_error=exit_on_cli_error,
        get_logger=get_logger,
    )


@app.command(name="transcribe")
def transcribe_command(
    audio_file: Path = typer.Argument(
        ..., help="Path to audio/video file to transcribe", exists=True
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Write output here instead of the configured folder"
    ),
    method: TranscriptionMethod = typer.Option(
        "auto",
        "--method",
        "-m",
        help=_TRANSCRIPTION_METHOD_HELP,
    ),
    openrouter_max_spend: float | None = typer.Option(
        None,
        "--max-spend",
        "--openrouter-max-spend",
        callback=_validate_openrouter_max_spend,
        help=_OPENROUTER_MAX_SPEND_HELP,
    ),
    model: ModelSize | None = typer.Option(
        None, "--model", help="Whisper model size (overrides config default)"
    ),
    quality: FileQuality | None = typer.Option(
        None,
        "--quality",
        help="File profile: max=full large-v3 plus local review (default), accurate=one pass, balanced=turbo, fast=small; explicit --model wins",
    ),
    verification: VerificationPolicy | None = typer.Option(
        None,
        "--verification",
        help="Local acoustic review: required, best-effort, or off; overrides quality",
    ),
    verification_model: ModelSize | None = typer.Option(
        None,
        "--verification-model",
        help="Already cached local secondary checkpoint; never downloads implicitly",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help="Language (auto detects; a name or ISO code forces that language)",
    ),
    no_docx: bool = typer.Option(False, "--no-docx", help="Skip DOCX document generation"),
    notes: bool | None = typer.Option(
        None,
        "--notes/--no-notes",
        show_default=False,
        help="Generate notes this run (local Ollama by default; cloud requires explicit provider config)",
    ),
    keep_all: bool = typer.Option(
        False, "--keep-all", help="Keep all intermediate files (don't cleanup)"
    ),
    joke: bool | None = typer.Option(
        None,
        "--joke/--no-joke",
        show_default=False,
        help="Generate a joke this run (paid text API); overrides the config default",
    ),
    meme: bool | None = typer.Option(
        None,
        "--meme/--no-meme",
        show_default=False,
        help="Generate a meme this run (paid image API); overrides the config default",
    ),
    vocabulary: str | None = typer.Option(
        None,
        "--vocabulary",
        "--vocab",
        help="Glossary name (e.g. finance, tech) or a .txt/.json file for domain terms",
    ),
    output_format: str | None = typer.Option(
        None,
        "--format",
        callback=_validate_output_format,
        help="Structured outputs alongside the .txt: json,vtt,srt,md (default: json)",
    ),
    diarize: bool | None = typer.Option(
        None,
        "--diarize/--no-diarize",
        help="Label speakers locally (needs scribe[diarize-nemotron], or scribe[diarize] with HF_TOKEN)",
    ),
    diarizer: str | None = typer.Option(
        None,
        "--diarizer",
        help="Speaker diarization backend: auto, nemotron, pyannote, mlx, or none (implies --diarize unless none)",
    ),
    name_speakers: bool | None = typer.Option(
        None,
        "--name-speakers/--no-name-speakers",
        help="Suggest real speaker names with a language model (local Ollama by default)",
    ),
) -> None:
    """
    Transcribe an audio or video file.

    Examples:

      scribe transcribe meeting.mp4

      scribe transcribe interview.wav --method local --model large-v3

      scribe transcribe podcast.mp3 --method openai --language spanish

      scribe transcribe meeting.mp4 --method openrouter --openrouter-max-spend 5

      scribe transcribe meeting.mp4 --notes        # add notes this run (off by default)

      scribe transcribe technical.mp4 --vocabulary terms.txt
    """
    from scribe.cli.transcribe_cmd import TranscribeCommandRequest, run_transcribe_command

    run_transcribe_command(
        TranscribeCommandRequest(
            audio_file=audio_file,
            output_dir=output_dir,
            method=method,
            openrouter_max_spend=openrouter_max_spend,
            model=model,
            quality=quality,
            verification=verification,
            verification_model=verification_model,
            language=language,
            no_docx=no_docx,
            notes=notes,
            keep_all=keep_all,
            joke=joke,
            meme=meme,
            vocabulary=vocabulary,
            output_format=output_format,
            diarize=diarize,
            diarizer=diarizer,
            name_speakers=name_speakers,
        ),
        _build_transcribe_deps(),
    )


@app.command(name="url")
def url_command(
    source_url: str = typer.Argument(
        ..., help="URL to download and transcribe (YouTube, Vimeo, direct links, etc.)"
    ),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Output directory (overrides configuration)"
    ),
    method: TranscriptionMethod = typer.Option(
        "auto",
        "--method",
        "-m",
        help=_TRANSCRIPTION_METHOD_HELP,
    ),
    openrouter_max_spend: float | None = typer.Option(
        None,
        "--max-spend",
        "--openrouter-max-spend",
        callback=_validate_openrouter_max_spend,
        help=_OPENROUTER_MAX_SPEND_HELP,
    ),
    model: ModelSize | None = typer.Option(
        None, "--model", help="Whisper model size (overrides config default)"
    ),
    quality: FileQuality | None = typer.Option(
        None,
        "--quality",
        help="File profile: max=full large-v3 plus local review (default), accurate=one pass, balanced=turbo, fast=small; explicit --model wins",
    ),
    verification: VerificationPolicy | None = typer.Option(
        None,
        "--verification",
        help="Local acoustic review: required, best-effort, or off; overrides quality",
    ),
    verification_model: ModelSize | None = typer.Option(
        None,
        "--verification-model",
        help="Already cached local secondary checkpoint; never downloads implicitly",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help="Language (auto detects; a name or ISO code forces that language)",
    ),
    no_docx: bool = typer.Option(False, "--no-docx", help="Skip DOCX document generation"),
    notes: bool | None = typer.Option(
        None,
        "--notes/--no-notes",
        show_default=False,
        help="Generate notes this run (local Ollama by default; cloud requires explicit provider config)",
    ),
    keep_all: bool = typer.Option(
        False, "--keep-all", help="Keep all intermediate files (don't cleanup)"
    ),
    joke: bool | None = typer.Option(
        None,
        "--joke/--no-joke",
        show_default=False,
        help="Generate a joke this run (paid text API); overrides the config default",
    ),
    meme: bool | None = typer.Option(
        None,
        "--meme/--no-meme",
        show_default=False,
        help="Generate a meme this run (paid image API); overrides the config default",
    ),
    vocabulary: str | None = typer.Option(
        None,
        "--vocabulary",
        "--vocab",
        help="Glossary name (e.g. finance, tech) or a .txt/.json file for domain terms",
    ),
    keep_download: bool = typer.Option(
        False,
        "--keep-download",
        help="Keep the downloaded file; acoustic disagreements or incomplete review also retain it",
    ),
    cookies: str | None = typer.Option(
        None,
        "--cookies",
        help="Browser to extract cookies from (chrome, firefox, edge) - fixes YouTube 403 errors",
    ),
    output_format: str | None = typer.Option(
        None,
        "--format",
        callback=_validate_output_format,
        help="Structured outputs alongside the .txt: json,vtt,srt,md (default: json)",
    ),
    diarize: bool | None = typer.Option(
        None,
        "--diarize/--no-diarize",
        help="Label speakers locally (needs scribe[diarize-nemotron], or scribe[diarize] with HF_TOKEN)",
    ),
    diarizer: str | None = typer.Option(
        None,
        "--diarizer",
        help="Speaker diarization backend: auto, nemotron, pyannote, mlx, or none (implies --diarize unless none)",
    ),
    name_speakers: bool | None = typer.Option(
        None,
        "--name-speakers/--no-name-speakers",
        help="Suggest real speaker names with a language model (local Ollama by default)",
    ),
) -> None:
    """
    Download and transcribe audio/video from a URL.

    Supports YouTube, Vimeo, Twitter/X, direct media links, and 1000+ sites via yt-dlp.

    Examples:

      scribe url https://www.youtube.com/watch?v=dQw4w9WgXcQ

      scribe url https://vimeo.com/123456789 --method local

      scribe url https://example.com/podcast.mp3 --language es

      scribe url https://youtu.be/abc123 --notes        # add notes this run (off by default)

      scribe url https://youtube.com/watch?v=xyz --keep-download
    """
    from scribe.cli.transcribe_cmd import UrlCommandRequest, run_url_command

    run_url_command(
        UrlCommandRequest(
            source_url=source_url,
            output_dir=output_dir,
            method=method,
            openrouter_max_spend=openrouter_max_spend,
            model=model,
            quality=quality,
            verification=verification,
            verification_model=verification_model,
            language=language,
            no_docx=no_docx,
            notes=notes,
            keep_all=keep_all,
            joke=joke,
            meme=meme,
            vocabulary=vocabulary,
            keep_download=keep_download,
            cookies=cookies,
            output_format=output_format,
            diarize=diarize,
            diarizer=diarizer,
            name_speakers=name_speakers,
        ),
        _build_transcribe_deps(),
    )


def _run_obs_preflight() -> int:
    """Run a read-only OBS WebSocket preflight for Quick Record."""
    from scribe.cli.record_cmd import run_obs_preflight_command

    return run_obs_preflight_command(
        console=console,
        config_factory=ScribeConfig,
        recorder_factory=OBSRecorder,
    )


@app.command()
def record(
    name: str | None = typer.Option(None, "--name", "-n", help="Meeting name for the recording"),
    check: bool = typer.Option(
        False,
        "--check",
        help="Run a read-only OBS preflight for Quick Record, then exit",
    ),
    auto_transcribe: bool = typer.Option(
        True,
        "--auto-transcribe/--no-auto-transcribe",
        help="Automatically transcribe after recording (default: True)",
    ),
    method: TranscriptionMethod = typer.Option(
        "auto", "--method", "-m", help=_TRANSCRIPTION_METHOD_HELP
    ),
    openrouter_max_spend: float | None = typer.Option(
        None,
        "--max-spend",
        "--openrouter-max-spend",
        callback=_validate_openrouter_max_spend,
        help=_OPENROUTER_MAX_SPEND_HELP,
    ),
    model: ModelSize | None = typer.Option(None, "--model", help="Primary Whisper model override"),
    quality: FileQuality | None = typer.Option(
        None, "--quality", help="File profile: max, accurate (one pass), balanced, fast"
    ),
    verification: VerificationPolicy | None = typer.Option(
        None, "--verification", help="Local acoustic review: required, best-effort, off"
    ),
    verification_model: ModelSize | None = typer.Option(
        None, "--verification-model", help="Already cached local secondary checkpoint"
    ),
    notes: bool | None = typer.Option(
        None,
        "--notes/--no-notes",
        show_default=False,
        help="Generate notes after recording (local Ollama by default; cloud requires explicit provider config)",
    ),
    joke: bool | None = typer.Option(
        None,
        "--joke/--no-joke",
        show_default=False,
        help="Generate a joke after recording (paid text API); overrides the config default",
    ),
    meme: bool | None = typer.Option(
        None,
        "--meme/--no-meme",
        show_default=False,
        help="Generate a meme after recording (paid image API); overrides the config default",
    ),
) -> None:
    """
    Record audio/video using OBS Studio.

    Quick start: Just run 'scribe record' and enter the meeting name when prompted.
    Recording will start immediately and auto-transcribe when done.

    This command integrates with OBS Studio to record meetings and
    automatically transcribe them when recording stops.

    Examples:

      # Interactive mode (prompts for name)
      scribe record

      # With meeting name
      scribe record --name "Board Meeting"

      # Record without auto-transcription
      scribe record --name "Interview" --no-auto-transcribe

      # Record and also generate notes this run (extras are off by default)
      scribe record --name "Interview" --notes
    """
    from scribe.cli.record_cmd import RecordCommandDeps, RecordCommandRequest, run_record_command

    run_record_command(
        RecordCommandRequest(
            name=name,
            check=check,
            auto_transcribe=auto_transcribe,
            method=method,
            openrouter_max_spend=openrouter_max_spend,
            model=model,
            quality=quality,
            verification=verification,
            verification_model=verification_model,
            notes=notes,
            joke=joke,
            meme=meme,
        ),
        RecordCommandDeps(
            console=console,
            show_banner=_show_command_banner,
            config_factory=ScribeConfig,
            load_config=_load_transcription_config,
            setup_logging=setup_logging,
            get_current_log_file=get_current_log_file,
            session_factory=TranscriptionSession.create,
            recorder_factory=OBSRecorder,
            transcriber_factory=Transcriber,
            skips_local_preconversion=_skips_local_preconversion,
            place_transcript_in_output_dir=_place_transcript_in_output_dir,
            write_structured_outputs=_write_structured_outputs,
            txt_to_docx=txt_to_docx,
            generate_transcript_joke=generate_transcript_joke,
            resolve_feature=_resolve_feature,
            notify_saved_summary=_notify_saved_summary,
            persist_terminal_session_error=_persist_terminal_session_error,
            exit_on_cli_error=exit_on_cli_error,
            run_obs_preflight=_run_obs_preflight,
        ),
    )


@app.command(name="batch")
def batch_transcribe(
    input_files: list[Path] = typer.Argument(..., help="Audio/video files to transcribe"),
    output_dir: Path | None = typer.Option(
        None, "--output-dir", "-o", help="Output directory (overrides configuration)"
    ),
    output_format: str | None = typer.Option(
        None,
        "--format",
        callback=_validate_output_format,
        help="Additional output formats: json,vtt,srt,md (comma-separated)",
    ),
    method: TranscriptionMethod = typer.Option(
        "auto",
        "--method",
        "-m",
        help=_TRANSCRIPTION_METHOD_HELP,
    ),
    openrouter_max_spend: float | None = typer.Option(
        None,
        "--max-spend",
        "--openrouter-max-spend",
        callback=_validate_openrouter_max_spend,
        help=_OPENROUTER_MAX_SPEND_HELP,
    ),
    model: ModelSize | None = typer.Option(None, "--model", help="Whisper model size"),
    quality: FileQuality | None = typer.Option(
        None,
        "--quality",
        help="File profile: max=full large-v3 plus local review (default), accurate=one pass, balanced=turbo, fast=small; explicit --model wins",
    ),
    verification: VerificationPolicy | None = typer.Option(
        None,
        "--verification",
        help="Local acoustic review: required, best-effort, or off; overrides quality",
    ),
    verification_model: ModelSize | None = typer.Option(
        None,
        "--verification-model",
        help="Already cached local secondary checkpoint; never downloads implicitly",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help="Language (auto detects; a name or ISO code forces that language)",
    ),
    no_docx: bool = typer.Option(False, "--no-docx", help="Skip DOCX generation"),
    notes: bool | None = typer.Option(
        None,
        "--notes/--no-notes",
        show_default=False,
        help="Generate notes for each file (local Ollama by default; cloud requires explicit provider config)",
    ),
    joke: bool | None = typer.Option(
        None,
        "--joke/--no-joke",
        show_default=False,
        help="Generate a joke for each file (paid text API); overrides the config default",
    ),
    meme: bool | None = typer.Option(
        None,
        "--meme/--no-meme",
        show_default=False,
        help="Generate a meme for each file (paid image API); overrides the config default",
    ),
    vocabulary: str | None = typer.Option(
        None,
        "--vocabulary",
        "--vocab",
        help="Glossary name (e.g. finance, tech) or a .txt/.json file for domain terms",
    ),
    continue_on_error: bool = typer.Option(
        True,
        "--continue-on-error/--stop-on-error",
        help="Continue after failures; incomplete runs exit nonzero",
    ),
    diarize: bool | None = typer.Option(
        None,
        "--diarize/--no-diarize",
        help="Label speakers locally (needs scribe[diarize-nemotron], or scribe[diarize] with HF_TOKEN)",
    ),
    diarizer: str | None = typer.Option(
        None,
        "--diarizer",
        help="Speaker diarization backend: auto, nemotron, pyannote, mlx, or none (implies --diarize unless none)",
    ),
    name_speakers: bool | None = typer.Option(
        None,
        "--name-speakers/--no-name-speakers",
        help="Suggest real speaker names with a language model (local Ollama by default)",
    ),
) -> None:
    """
    Batch transcribe multiple audio/video files.

    Process multiple recordings in one command. Each file is transcribed
    independently with its own output files.

    Examples:

      scribe batch meeting1.mp4 meeting2.mp4 meeting3.mp4

      scribe batch *.mp4 --method local

      scribe batch file1.wav file2.wav --vocabulary terms.txt

      scribe batch *.mp3 --notes        # add notes to every file (off by default)
    """
    from scribe.cli.transcribe_cmd import BatchCommandRequest, run_batch_command

    run_batch_command(
        BatchCommandRequest(
            input_files=input_files,
            output_dir=output_dir,
            output_format=output_format,
            method=method,
            openrouter_max_spend=openrouter_max_spend,
            model=model,
            quality=quality,
            verification=verification,
            verification_model=verification_model,
            language=language,
            no_docx=no_docx,
            notes=notes,
            joke=joke,
            meme=meme,
            vocabulary=vocabulary,
            continue_on_error=continue_on_error,
            diarize=diarize,
            diarizer=diarizer,
            name_speakers=name_speakers,
        ),
        _build_transcribe_deps(),
    )


@app.command(name="music")
def music_transcribe(
    audio_files: list[Path] = typer.Argument(
        ..., help="Path to music/audio file(s) or folder to transcribe"
    ),
    method: TranscriptionMethod = typer.Option(
        "auto",
        "--method",
        "-m",
        help=_TRANSCRIPTION_METHOD_HELP,
    ),
    openrouter_max_spend: float | None = typer.Option(
        None,
        "--max-spend",
        "--openrouter-max-spend",
        callback=_validate_openrouter_max_spend,
        help=_OPENROUTER_MAX_SPEND_HELP,
    ),
    model: ModelSize | None = typer.Option(None, "--model", help="Whisper model size"),
    quality: FileQuality | None = typer.Option(
        None,
        "--quality",
        help="File profile: max=full large-v3 plus local review (default), accurate=one pass, balanced=turbo, fast=small; explicit --model wins",
    ),
    verification: VerificationPolicy | None = typer.Option(
        None,
        "--verification",
        help="Local acoustic review: required, best-effort, or off; overrides quality",
    ),
    verification_model: ModelSize | None = typer.Option(
        None,
        "--verification-model",
        help="Already cached local secondary checkpoint; never downloads implicitly",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help="Language (auto detects; a name or ISO code forces that language)",
    ),
    continue_on_error: bool = typer.Option(
        True,
        "--continue-on-error/--stop-on-error",
        help="Continue after failures; incomplete runs exit nonzero",
    ),
) -> None:
    """
    Transcribe music/lyrics with clean formatting.

    Supports single files, multiple files, wildcards, or folders.

    Optimized for music transcription with:
    - Clean lyrics-only output (no timestamps)
    - Graceful handling of instrumental tracks
    - No jokes, memes, or meeting notes by default
    - Simple TXT output format
    - Lyrics files saved next to original MP3s

    Examples:

      scribe music song.mp3

      scribe music album/*.flac --method local

      scribe music folder/

      scribe music track1.mp3 track2.mp3 track3.mp3
    """
    from scribe.cli.music_cmd import MusicCommandDeps, MusicCommandRequest, run_music_command

    run_music_command(
        MusicCommandRequest(
            audio_files=audio_files,
            method=method,
            openrouter_max_spend=openrouter_max_spend,
            model=model,
            quality=quality,
            verification=verification,
            verification_model=verification_model,
            language=language,
            continue_on_error=continue_on_error,
        ),
        MusicCommandDeps(
            console=console,
            load_config=_load_transcription_config,
            setup_logging=setup_logging,
            get_current_log_file=get_current_log_file,
            session_factory=TranscriptionSession.create,
            transcriber_factory=Transcriber,
            persist_music_session=_persist_music_session,
            exit_on_cli_error=exit_on_cli_error,
        ),
    )


@app.command(name="rec")
def rec_shortcut(
    name: str | None = typer.Argument(None, help="Meeting name (optional)"),
    check: bool = typer.Option(
        False,
        "--check",
        help="Run a read-only OBS preflight for Quick Record, then exit",
    ),
    method: TranscriptionMethod = typer.Option(
        "auto", "--method", "-m", help=_TRANSCRIPTION_METHOD_HELP
    ),
    model: ModelSize | None = typer.Option(None, "--model", help="Primary Whisper model override"),
    quality: FileQuality | None = typer.Option(
        None, "--quality", help="File profile: max, accurate (one pass), balanced, fast"
    ),
    verification: VerificationPolicy | None = typer.Option(
        None, "--verification", help="Local acoustic review: required, best-effort, off"
    ),
    verification_model: ModelSize | None = typer.Option(
        None, "--verification-model", help="Already cached local secondary checkpoint"
    ),
    openrouter_max_spend: float | None = typer.Option(
        None,
        "--max-spend",
        "--openrouter-max-spend",
        callback=_validate_openrouter_max_spend,
        help=_OPENROUTER_MAX_SPEND_HELP,
    ),
) -> None:
    """
    Quick record shortcut - starts recording immediately.

    Ultra-fast recording: 'scribe rec' or 'scribe rec "Meeting Name"'

    This is a shortcut for 'scribe record' with auto-transcribe enabled.
    If no name is provided, you'll be prompted to enter one.

    Examples:

      # Fastest - prompts for name
      scribe rec

      # With name as argument
      scribe rec "Team Standup"
      scribe rec Board-Meeting
    """
    # Call the record command directly with auto-transcribe enabled
    record(
        name=name,
        check=check,
        auto_transcribe=True,
        method=method,
        model=model,
        quality=quality,
        verification=verification,
        verification_model=verification_model,
        openrouter_max_spend=openrouter_max_spend,
        # None = respect the user's config defaults for the paid AI extras
        # (off unless they opted in), rather than forcing them on.
        notes=None,
        joke=None,
        meme=None,
    )


@app.command()
def joke(
    transcript_file: Path = typer.Argument(
        ..., help="Path to transcript file (.txt, .md, .docx)", exists=True
    ),
    spice: int | None = typer.Option(
        None, "--spice", help="Humor intensity 0-10 (0=off, 5=default, 10=spicy)"
    ),
    archetype: str | None = typer.Option(
        None,
        "--archetype",
        help="Force specific comedy archetype (translator, trickster, fool_scholar, etc.)",
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="AI provider to use (openai, xai, gemini, anthropic)"
    ),
    bakeoff: bool = typer.Option(
        None,
        "--bakeoff/--no-bakeoff",
        help="Run joke bake-off across all providers (default: from env SCRIBE_ENABLE_JOKE_BAKEOFF)",
    ),
) -> None:
    """
    Generate an agentic AI joke about a transcript.

    Analyzes the transcript and generates context-aware humor using
    sophisticated comedy archetypes designed for post-meeting cognitive
    decompression.

    Example: scribe joke transcript.txt
    """
    from scribe.cli.extras_cmd import ExtrasCommandDeps, run_joke_command

    run_joke_command(
        transcript_file,
        spice=spice,
        archetype=archetype,
        provider=provider,
        bakeoff=bakeoff,
        deps=ExtrasCommandDeps(
            console=console,
            show_banner=_show_command_banner,
            config_factory=ScribeConfig,
            generate_transcript_joke=generate_transcript_joke,
            exit_on_cli_error=exit_on_cli_error,
        ),
    )


@app.command()
def meme(
    transcript_file: Path = typer.Argument(
        ..., help="Path to transcript file (.txt, .md, .docx)", exists=True
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Output path for meme (default: same directory as transcript)"
    ),
    spice: int | None = typer.Option(
        None, "--spice", help="Humor intensity 0-10 (0=off, 5=default, 10=spicy)"
    ),
    show_reasoning: bool = typer.Option(
        False,
        "--show-reasoning",
        "-r",
        help="Display the concept provider's returned reasoning summary",
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="Concept provider to use (openai, xai, gemini, anthropic)",
    ),
    bakeoff: bool = typer.Option(
        None,
        "--bakeoff/--no-bakeoff",
        help="Run concept bake-off across all providers (default: from env SCRIBE_ENABLE_MEME_BAKEOFF)",
    ),
) -> None:
    """
    Generate a meme from a meeting transcript.

    Uses the selected AI provider to create a meme concept, then uses the
    configured image provider to render it. This sends transcript content to
    those providers.

    Example: scribe meme transcript.txt
    Example: scribe meme transcript.txt --output ./memes/meeting.png
    Example: scribe meme transcript.txt --show-reasoning
    """
    from scribe.cli.extras_cmd import ExtrasCommandDeps, run_meme_command

    run_meme_command(
        transcript_file,
        output=output,
        spice=spice,
        show_reasoning=show_reasoning,
        provider=provider,
        bakeoff=bakeoff,
        deps=ExtrasCommandDeps(
            console=console,
            show_banner=_show_command_banner,
            config_factory=ScribeConfig,
            generate_transcript_joke=generate_transcript_joke,
            exit_on_cli_error=exit_on_cli_error,
        ),
    )


@app.command()
def notes(
    transcript_file: Path = typer.Argument(
        ..., help="Path to transcript file (.txt, .md, .docx)", exists=True
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Output path for notes (default: same directory as transcript)"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Model to use (default: provider's notes default)"
    ),
    provider: str | None = typer.Option(
        None,
        "--provider",
        help="Notes provider (default: local Ollama; cloud requires explicit selection)",
    ),
    compare: str | None = typer.Option(
        None,
        "--compare",
        help=(
            "Compare providers instead of generating. Use a preset ('smart', 'local', "
            f"'all') or a list like 'openai,ollama:{DEFAULT_OLLAMA_MODEL}'. Tip: `scribe compare` is "
            "the shorter way to do this."
        ),
    ),
    judge: str | None = typer.Option(
        None,
        "--judge",
        help="Judge for --compare: 'auto' (default), 'none', or e.g. 'openai'.",
    ),
    evidence: bool = typer.Option(
        False,
        "--evidence",
        help="Attach checked source quotes to decisions and next steps, and save them as JSON",
    ),
) -> None:
    """
    Generate transcript notes with local Ollama by default ($0 provider cost).

    Requests a prose summary and relevant, transcript-supported sections.
    Review generated claims against the source. A header date is not an event date.
    Cloud use requires --provider or an explicitly configured notes provider.

    \b
    Examples:
      scribe notes transcript.txt
      scribe notes transcript.txt --output ./notes/reading.md

    \b
    Explicit cloud use (paid, sends transcript):
      scribe notes transcript.txt --provider openai
      scribe notes transcript.txt --compare openai,ollama --judge openai
    """
    from scribe.cli.extras_cmd import ExtrasCommandDeps, run_notes_command

    run_notes_command(
        transcript_file,
        output=output,
        model=model,
        provider=provider,
        compare=compare,
        judge=judge,
        evidence=evidence,
        deps=ExtrasCommandDeps(
            console=console,
            show_banner=_show_command_banner,
            config_factory=ScribeConfig,
            generate_transcript_joke=generate_transcript_joke,
            exit_on_cli_error=exit_on_cli_error,
        ),
        comparison_runner=_run_notes_comparison,
    )


def _run_notes_comparison(
    transcript_file: Path, providers_arg: str | None, judge_arg: str | None
) -> None:
    """Shared comparison runner for `scribe compare` and `scribe notes --compare`."""
    from scribe.cli.extras_cmd import run_notes_comparison

    run_notes_comparison(transcript_file, providers_arg, judge_arg, console=console)


@app.command()
def compare(
    transcript_file: Path = typer.Argument(
        ..., help="Transcript to compare on (.txt, .md, .docx)", exists=True
    ),
    providers: str = typer.Argument(
        "smart",
        help=(
            "What to compare: 'smart' (your cloud default vs the best local model), "
            "'local' (every installed Ollama model, free/offline), 'all' (every "
            "provider you have), or an explicit list like 'openai,ollama:gemma4:26b'."
        ),
    ),
    judge: str = typer.Option(
        "auto",
        "--judge",
        help="Judge provider: 'auto' (a cloud model you have), 'none', or e.g. 'openai'.",
    ),
) -> None:
    """
    Compare note-generation providers on cost, latency, and shape.

    Shape is schema compliance of a single-call extraction probe, not factual
    quality and not the production notes pipeline. An optional judge reports
    faithfulness separately. A missing judge is not assessed.

    Examples:
        scribe compare meeting.md                 # smart: cloud vs best local, auto-judged
        scribe compare meeting.md local           # every local model, free and offline
        scribe compare meeting.md all             # everything you have keys/models for
        scribe compare meeting.md openai,ollama:gemma4:26b --judge openai
    """
    from scribe.cli.extras_cmd import ExtrasCommandDeps, run_compare_command

    run_compare_command(
        transcript_file,
        providers=providers,
        judge=judge,
        deps=ExtrasCommandDeps(
            console=console,
            show_banner=_show_command_banner,
            config_factory=ScribeConfig,
            generate_transcript_joke=generate_transcript_joke,
            exit_on_cli_error=exit_on_cli_error,
        ),
        comparison_runner=_run_notes_comparison,
    )


@app.command()
def info() -> None:
    """Show system information, local backends, and effective configuration."""
    from scribe.cli.system import show_info

    try:
        show_info(console, __version__, ScribeConfig(), GPUConfig.detect())
    except ScribeError as error:
        exit_on_cli_error(error, log_unexpected=False)
    except Exception as error:
        exit_on_cli_error(error)


@app.command()
def doctor(
    live: bool = typer.Option(
        False,
        "--live",
        help="Opt in to live provider API checks for configured keys.",
    ),
) -> None:
    """Run system diagnostics with actionable local-readiness guidance."""
    from scribe.cli.system import run_doctor

    run_doctor(console, __version__, live, logger)


@app.command(name="health")
def health_check(
    provider: str | None = typer.Option(
        None, "--provider", "-p", help="Check specific provider (openai, xai, anthropic, gemini)"
    ),
    force: bool = typer.Option(
        False, "--force", "-f", help="Force fresh health check (ignore cache)"
    ),
) -> None:
    """Check connectivity and response status for configured AI providers."""
    from scribe.cli.system import run_health_check

    run_health_check(console, provider, force, logger)


@app.command(name="support-bundle")
def support_bundle(
    output: Path | None = typer.Option(
        None,
        "--output",
        "-o",
        help="Output directory for support bundle (default: current directory)",
    ),
) -> None:
    """Generate a redacted local support bundle for troubleshooting."""
    from scribe.cli.system import create_support_bundle

    try:
        create_support_bundle(console, output)
    except ScribeError as error:
        exit_on_cli_error(error, log_unexpected=False)
    except Exception as error:
        exit_on_cli_error(
            error,
            recovery_hint=(
                "Check the error above and output-directory permissions. "
                "If a log path is shown, inspect it, then retry."
            ),
        )


@app.command()
def version(
    json_output: bool = typer.Option(
        False,
        "--json",
        help="Emit version and installation metadata as JSON",
    ),
) -> None:
    """Show version and installation metadata."""
    from scribe.cli.update import run_version_command

    run_version_command(as_json=json_output)


@app.command()
def update(
    check: bool = typer.Option(
        False,
        "--check",
        help="Check GitHub for a newer stable release without installing (exit 0=current, 10=update available, 1=error)",
    ),
    to: str | None = typer.Option(
        None,
        "--to",
        help="Install or roll back to an explicit release tag (for example v2.13.5)",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt (required when running non-interactively)",
    ),
    torch_backend: str = typer.Option(
        "auto",
        "--torch-backend",
        help="PyTorch backend passed to uv tool install (default: auto)",
    ),
    python_version: str | None = typer.Option(
        None,
        "--python",
        help="Python version pin passed to uv tool install (defaults to receipt or active Python)",
    ),
) -> None:
    """Check for or install a tagged Scribe release from GitHub."""
    from scribe.cli.update import run_update_command

    run_update_command(
        check_only=check,
        to_version=to,
        yes=yes,
        torch_backend=torch_backend,
        python_version=python_version,
    )


@app.command(name="help")
def help_command() -> None:
    """Show help information."""
    import click

    ctx = click.get_current_context()
    help_text = ctx.parent.get_help() if ctx.parent else ctx.get_help()
    if help_text:
        click.echo(help_text)


@app.command()
def clean(
    input_file: Path = typer.Argument(..., help="Path to audio/video file to clean", exists=True),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Output path (default: input_cleaned.ext)"
    ),
    threshold: str = typer.Option(
        "-50dB", "--threshold", "-t", help="Silence threshold (e.g., -50dB, -40dB)"
    ),
    duration: float = typer.Option(
        2.0, "--duration", "-d", help="Minimum silence duration to remove (seconds)"
    ),
    analyze_only: bool = typer.Option(
        False, "--analyze", "-a", help="Only analyze silence, don't remove it"
    ),
    trim_to: str | None = typer.Option(
        None,
        "--trim",
        help="Trim to specific time (e.g., '01:42:00' for 1h 42m, or '6120' for seconds)",
    ),
) -> None:
    """Remove silence from media, analyze it, or trim it to a duration."""
    from scribe.cli.media import clean_media

    try:
        _show_command_banner(console)
        clean_media(
            console,
            input_file,
            output,
            threshold,
            duration,
            analyze_only,
            trim_to,
        )
    except typer.Exit:
        raise
    except ScribeError as error:
        exit_on_cli_error(error, log_unexpected=False)
    except (FileNotFoundError, RuntimeError) as error:
        console.print(f"[bold red]Error:[/bold red] {escape(str(error))}")
        raise typer.Exit(1) from error
    except Exception as error:
        exit_on_cli_error(error)


@app.command(name="init")
def init_command(
    force: bool = typer.Option(
        False, "--force", "-f", help="Overwrite existing config without prompting"
    ),
) -> None:
    """
    Run the first-run setup wizard.

    Writes the user config file with your output folder, transcription method,
    default features (notes/joke/meme), and AI vendor preference. Env vars and
    CLI flags continue to override these values.
    """
    from scribe.cli.init import run_wizard
    from scribe.utils.banner import show_banner

    show_banner(console)
    run_wizard(console=console, force=force)


@app.command(name="shortcut")
def shortcut_command(
    desktop: bool | None = typer.Option(
        None,
        "--desktop/--no-desktop",
        help="Also place a launcher on the Desktop (otherwise you're asked)",
    ),
    remove: bool = typer.Option(False, "--remove", help="Remove installed launchers"),
) -> None:
    """
    Install a 'Quick Record' launcher in your OS app menu (Windows/macOS/Linux).

    Creates a native, double-clickable shortcut that runs `scribe rec`, the
    cross-platform replacement for a hand-made batch file. Use --remove to undo.

    Examples:

      scribe shortcut             # install to the app menu (offers a Desktop copy)
      scribe shortcut --desktop   # also drop one on the Desktop
      scribe shortcut --remove    # remove installed launchers
    """
    from scribe.cli.shortcut import run_shortcut

    run_shortcut(console=console, desktop=desktop, remove=remove)


@app.command(name="query")
def query_command(
    text: str | None = typer.Argument(None, help="Text to search for in transcript segments"),
    speaker: str | None = typer.Option(None, "--speaker", help="Filter by speaker label"),
    folder: Path | None = typer.Option(
        None, "--folder", help="Folder to search (default: your configured output folder)"
    ),
    limit: int = typer.Option(50, "--limit", help="Maximum matches to show"),
    since: datetime | None = typer.Option(
        None, "--since", formats=["%Y-%m-%d"], help="Only recordings from this date on"
    ),
    until: datetime | None = typer.Option(
        None, "--until", formats=["%Y-%m-%d"], help="Only recordings up to this date"
    ),
    context: int = typer.Option(
        0, "--context", min=0, max=20, help="Lines to show before and after each match"
    ),
    json_output: bool = typer.Option(False, "--json", help="Print results as JSON"),
) -> None:
    """
    Search across your structured (.json) transcripts.

    Finds the moments that hold every word, in any order. Put double quotes
    around words that must appear exactly as typed. If no moment holds every
    word, the closest matches are shown and labelled.

    Examples:

    \b
      scribe query "budget approval"
      scribe query "budget" --speaker SPEAKER_01 --since 2026-01-01
      scribe query "budget" --context 2
      scribe query "budget" --json
    """
    from scribe.cli.query import SearchResult, find_moments, result_document, run_query

    folder_path = folder or ScribeConfig().output_folder
    first = since.date() if since else None
    last = until.date() if until else None
    if first and last and first > last:
        raise typer.BadParameter("--since must not be later than --until")
    if json_output:
        import json

        if folder_path.is_dir():
            result = find_moments(folder_path, text, speaker, limit, first, last, context)
        else:
            typer.echo(f"Output folder not found: {folder_path}", err=True)
            result = SearchResult("none", [])
        typer.echo(json.dumps(result_document(folder_path, text, result)))
        return
    run_query(
        console=console,
        folder=folder_path,
        text=text,
        speaker=speaker,
        limit=limit,
        since=first,
        until=last,
        context=context,
    )


@app.command(name="vocab")
def vocab_command(
    name: str | None = typer.Argument(
        None, help="Glossary to show (name or .txt/.json path); omit to list all"
    ),
    edited: Path | None = typer.Argument(None, help="With `learn`: the transcript you corrected"),
    against: Path | None = typer.Option(
        None, "--against", help="With `learn`: Scribe's original transcript (JSON or text)"
    ),
    to: str = typer.Option("learned", "--to", help="With `learn`: your glossary to add terms to"),
    min_count: int = typer.Option(
        2, "--min-count", min=1, help="With `learn`: fixes needed before a term is proposed"
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="With `learn`: accept every entry that has no caution"
    ),
) -> None:
    """
    List glossaries, show one glossary's terms, or learn terms from a corrected transcript.

    Glossaries bias transcription toward your domain terms and rewrite known
    misrecognitions to the canonical form. Use one with `--vocab <name>` on
    transcribe/url/batch. User vocabulary follows XDG data paths on Linux.

    `scribe vocab learn EDITED --against ORIGINAL` proposes the names and terms you
    fixed by hand. Nothing is saved until you accept it, and nothing leaves this machine.
    """
    from scribe.cli.extras_cmd import run_vocab_command, run_vocab_learn_command

    if edited is not None or against is not None:
        if name != "learn" or edited is None or against is None:
            console.print("[red]Use: scribe vocab learn EDITED --against ORIGINAL[/red]")
            raise typer.Exit(2)
        run_vocab_learn_command(
            edited, against, to, min_count=min_count, assume_yes=yes, console=console
        )
        return
    run_vocab_command(name, console=console)


@app.command(name="listen")
def listen_command(
    mode: str = typer.Option(
        "toggle",
        "--mode",
        help="toggle (tap F9 on/off, default), hold (push-to-talk), or continuous",
    ),
    inject: str = typer.Option(
        "paste", "--inject", help="How to insert text: paste (clipboard) or type (keystrokes)"
    ),
    model: str | None = typer.Option(
        None, "--model", help="Whisper model for dictation (default: small on GPU, base on CPU)"
    ),
    language: str | None = typer.Option(
        None, "--language", "-l", help="Spoken language (ISO 639-1); auto-detect if omitted"
    ),
) -> None:
    """
    Dictate: speak and have your words inserted into the focused window.

    A real-time mode separate from the batch pipeline. Default is tap-to-toggle:
    tap F9 to start, tap again to insert; Esc quits. Use --mode hold for
    push-to-talk or --mode continuous for always-listening. Needs a microphone and
    the voice extra (install with the scribe[voice] extra).
    """
    from scribe.cli.voice import run_listen

    raise typer.Exit(run_listen(console, model=model, language=language, mode=mode, inject=inject))


@app.command(name="say")
def say_command(
    file: Path | None = typer.Argument(
        None, help="Transcript or notes file to read aloud", exists=True
    ),
    selection: bool = typer.Option(
        False, "--selection", "-s", help="Read the currently selected text aloud"
    ),
    clipboard: bool = typer.Option(False, "--clipboard", help="Read the clipboard contents aloud"),
    rate: int | None = typer.Option(None, "--rate", help="Speech rate in words per minute"),
    voice: str | None = typer.Option(None, "--voice", help="Voice name or id substring to use"),
    speed: float | None = typer.Option(
        None, "--speed", help="Playback speed multiplier, e.g. 1.2 (0.5-2.0)"
    ),
) -> None:
    """
    Read a file, the current selection, or the clipboard aloud with a local voice.

    Examples: `scribe say notes.md`, `scribe say --selection`, `scribe say --speed 1.2`.
    Esc stops playback. Needs the voice extra (install with the scribe[voice] extra).
    """
    from scribe.cli.voice import run_say

    raise typer.Exit(
        run_say(
            console,
            file,
            rate=rate,
            voice=voice,
            speed=speed,
            use_selection=selection,
            use_clipboard=clipboard,
        )
    )


@app.command(name="tray")
def tray_command(
    check: bool = typer.Option(
        False,
        "--check",
        help="Validate voice/tray dependencies and settings, then exit",
    ),
    setup: bool = typer.Option(
        False,
        "--setup",
        help="Download the dictation model and set up a read-aloud voice, then exit",
    ),
    startup: str | None = typer.Option(
        None,
        "--startup",
        help="Run the tray at login: install | remove | status",
    ),
    no_tray: bool = typer.Option(
        False,
        "--no-tray",
        help="Run resident hotkeys in the terminal without a tray icon",
    ),
    profile: str | None = typer.Option(
        None,
        "--profile",
        help="Voice STT profile: fast, balanced, or accurate",
    ),
    activation: str | None = typer.Option(
        None,
        "--activation",
        help="Hotkey style: toggle (tap on/off, default) or hold (push-to-talk)",
    ),
    dictate_hotkey: str | None = typer.Option(
        None,
        "--dictate-hotkey",
        help="Dictation hotkey or chord (default: f9)",
    ),
    read_hotkey: str | None = typer.Option(
        None,
        "--read-hotkey",
        help="Read selected text hotkey or chord (default: f8)",
    ),
    inject: str | None = typer.Option(
        None,
        "--inject",
        help="How to insert dictated text: paste or type",
    ),
    model: str | None = typer.Option(
        None,
        "--model",
        help="Whisper model override for tray dictation",
    ),
    language: str | None = typer.Option(
        None,
        "--language",
        "-l",
        help="Spoken language (ISO 639-1); auto-detect if omitted",
    ),
    preload: bool | None = typer.Option(
        None,
        "--preload/--no-preload",
        help="Warm the STT model at startup so the first dictation is instant (default: on)",
    ),
    speed: float | None = typer.Option(
        None,
        "--speed",
        help="Read-aloud speed multiplier, e.g. 1.2 (0.5-2.0)",
    ),
) -> None:
    """
    Run the resident voice tray utility.

    Tap the dictation hotkey to start speaking into the focused field, then tap
    it again to stop. Press the read hotkey to read selected text aloud. The
    configurable hold mode remains available. This is a separate opt-in voice
    surface behind the tray optional extra.
    """
    from scribe.voice.settings import resolve_tray_settings
    from scribe.voice.tray import _configure_resident_logging, run_tray, run_tray_check

    if startup is not None:
        from scribe.voice.startup import run_tray_startup

        raise typer.Exit(run_tray_startup(console, startup))

    if setup:
        from scribe.voice.setup import run_voice_setup

        raise typer.Exit(run_voice_setup(console, interactive=True, profile=profile))

    try:
        settings = resolve_tray_settings(
            profile=profile,
            activation=activation,
            dictate_hotkey=dictate_hotkey,
            read_hotkey=read_hotkey,
            inject=inject,
            model=model,
            language=language,
            preload=preload,
            speed=speed,
        )
    except ValueError as e:
        if not check:
            import logging

            log_path = _configure_resident_logging(console)
            logging.getLogger("scribe.voice.tray").error(
                "Resident voice settings rejected before startup: %s", e
            )
            if log_path is not None:
                console.print(f"[dim]Resident voice log: {log_path}[/dim]")
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e

    if check:
        raise typer.Exit(run_tray_check(console, settings, include_tray=not no_tray))
    raise typer.Exit(run_tray(console, settings, no_tray=no_tray))


def main() -> None:
    """Main entry point with smart command detection."""
    import sys

    # Handle --banner flag (show banner and exit)
    if "--banner" in sys.argv:
        from rich.console import Console as BannerConsole

        from scribe.utils.banner import show_banner
        from scribe.utils.terminal_ui import get_terminal_ui_config

        c = BannerConsole(no_color=not get_terminal_ui_config().use_color)
        show_banner(c)
        return

    # If first argument looks like a file path, inject 'transcribe' command
    if len(sys.argv) > 1:
        first_arg = sys.argv[1]
        # Derive the command set from what is actually registered so this never
        # drifts as commands are added or renamed. Commands declared with a bare
        # @app.command() have name=None and take their name from the function, so
        # include the callback name (and its hyphenated form) too.
        known_commands: set[str] = {"--help", "-h", "--version", "--banner"}
        for cmd in app.registered_commands:
            if cmd.name:
                known_commands.add(cmd.name)
            if cmd.callback is not None:
                known_commands.add(cmd.callback.__name__)
                known_commands.add(cmd.callback.__name__.replace("_", "-"))
        for group in getattr(app, "registered_groups", ()):
            group_name = getattr(group, "name", None)
            if group_name:
                known_commands.add(group_name)
        if first_arg not in known_commands and not first_arg.startswith("-"):
            # Check if it looks like a file path
            if (
                "." in first_arg
                or "/" in first_arg
                or "\\" in first_arg
                or Path(first_arg).exists()
            ):
                # Insert 'transcribe' command
                sys.argv.insert(1, "transcribe")

    # First-run setup: prompt to create the platform user config if missing.
    # Skipped for init/diagnostics/version/help/banner and when stdin is not a TTY.
    skip_for = {
        "init",
        "shortcut",
        "doctor",
        "info",
        "version",
        "--help",
        "-h",
        "--version",
        "-V",
        "--banner",
        "help",
    }
    if len(sys.argv) <= 1 or sys.argv[1] not in skip_for:
        try:
            from scribe.cli.init import maybe_prompt_first_run

            maybe_prompt_first_run(console=console)
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Setup skipped.[/dim]")

    try:
        app()
    except (KeyboardInterrupt, EOFError):
        import sys

        console.print("\n[dim]Cancelled by user.[/dim]")
        sys.exit(130)


if __name__ == "__main__":
    main()
