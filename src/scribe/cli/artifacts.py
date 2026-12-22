"""Artifact placement, structured output rendering, and session-outcome persistence.

Extracted from ``scribe.cli.main`` behind typed boundaries so terminal output
coordination, failure-summary preservation, and music output formatting can be
fault-tested independently of Typer command wiring.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict
from uuid import uuid4

import typer
from rich.console import Console
from rich.markup import escape

from scribe.cli.transcription_review import review_errors
from scribe.exceptions import TranscriptionError
from scribe.models.session import SessionOutcome
from scribe.utils.safe_write import atomic_write
from scribe.utils.theme import file_uri

if TYPE_CHECKING:
    from scribe.core.transcriber import Transcriber
    from scribe.models.config import ScribeConfig
    from scribe.models.session import TranscriptionSession


class BatchResult(TypedDict, total=False):
    """Per-file outcome tracked by ``scribe batch``."""

    file: str
    status: str
    transcript: Path
    error: str


class MusicResult(TypedDict, total=False):
    """Per-track outcome tracked by ``scribe music``."""

    file: str
    status: str
    lyrics: Path
    error: str
    summary: Path


def place_transcript_in_output_dir(
    transcript_path: Path,
    output_dir: Path,
    session: TranscriptionSession | None,
    *,
    logger: logging.Logger,
) -> Path:
    """Atomically archive a transcript in the resolved output directory."""
    from scribe.utils.safe_write import safe_copy

    source = transcript_path.resolve()
    name = transcript_path.name
    if not name or name in {".", ".."} or Path(name).name != name:
        raise TranscriptionError("Transcript output path escaped the requested output directory")

    output_dir.mkdir(parents=True, exist_ok=True)
    resolved_output = output_dir.resolve()
    target = (resolved_output / name).resolve()
    if not target.is_relative_to(resolved_output):
        raise TranscriptionError("Transcript output path escaped the requested output directory")
    if source == target:
        return transcript_path
    # Reserve the whole artifact stem. Existing sidecars also make a stem busy,
    # and exclusive creation prevents concurrent runs claiming the same name.
    while True:
        stem = target.stem
        if any(
            path.name.startswith((f"{stem}.", f"{stem}_")) for path in resolved_output.iterdir()
        ):
            target = (
                resolved_output
                / f"{transcript_path.stem}_{uuid4().hex[:8]}{transcript_path.suffix}"
            )
            continue
        try:
            with target.open("xb"):
                pass
            break
        except FileExistsError:
            target = (
                resolved_output
                / f"{transcript_path.stem}_{uuid4().hex[:8]}{transcript_path.suffix}"
            )

    try:
        safe_copy(source, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    try:
        source.unlink()
        if session is not None:
            session.add_moved_file(source, target)
    except OSError as exc:
        logger.warning("Copied transcript to output directory but could not remove source: %s", exc)

    if session is not None:
        session.transcript_file = target
        session.files_created = [
            target if path == transcript_path else path for path in session.files_created
        ]
    return target


def write_structured_outputs(
    transcriber: Transcriber,
    transcript_path: Path,
    config: ScribeConfig,
    format_override: str | None,
    session: TranscriptionSession | None,
    *,
    console: Console,
    logger: logging.Logger,
) -> list[tuple[str, Path]]:
    """Write each format independently and record failures alongside saved artifacts."""
    from scribe.cli.transcription_review import show_review_summary
    from scribe.models.transcript import Transcript
    from scribe.utils.transcript_writers import write_formats

    show_review_summary(console, transcriber)
    raw = format_override if format_override is not None else config.output_formats
    formats = dict.fromkeys(item.strip().lower() for item in str(raw).split(","))
    transcript = transcriber.last_transcript
    written: list[tuple[str, Path]] = []
    for fmt in formats:
        if fmt in {"", "txt"}:
            continue
        if not isinstance(transcript, Transcript) and format_override is None:
            # Legacy text-only backends can use the default output configuration.
            continue
        try:
            if not isinstance(transcript, Transcript):
                raise ValueError("backend returned only plain text")
            paths = write_formats(transcript, transcript_path, [fmt])
            if not paths:
                raise ValueError("unknown format, choose json, vtt, srt or md")
            for path in paths:
                written.append((fmt, path))
                if session is not None:
                    session.add_file(path, fmt)
        except (OSError, TypeError, ValueError, KeyError) as exc:
            reason = f"Could not write {fmt.upper()} transcript: {exc}"
            logger.warning(reason)
            if session is not None:
                session.artifact_errors.append(reason)
    return written


def display_output_files(
    console: Console,
    transcript_path: Path | None,
    *,
    docx_path: Path | None,
    structured_outputs: list[tuple[str, Path]],
    notes_path: Path | None,
    meme_path: Path | None,
) -> None:
    """Print every saved transcript, document, structured output, notes, and meme file."""
    from scribe.utils.transcript_writers import STRUCTURED_FORMAT_LABELS

    rows: list[tuple[str, Path]] = []
    if transcript_path:
        rows.append(("Transcript", transcript_path))
    if docx_path:
        rows.append(("Document", docx_path))
    for fmt, path in structured_outputs:
        label = STRUCTURED_FORMAT_LABELS.get(fmt, fmt.upper())
        rows.append((label, path))
    if notes_path:
        rows.append(("Notes", notes_path))
    if meme_path:
        rows.append(("Meme", meme_path))

    for label, path in rows:
        padded = f"{label}:".ljust(11)
        console.print(
            f"  [green]-[/green] [white]{padded}[/white] [link={file_uri(path)}]{path}[/link]",
            soft_wrap=True,
        )


def failure_message(error: BaseException) -> str:
    """Return the most useful nonempty message from a terminal command error."""
    if isinstance(error, typer.Exit):
        if error.__cause__ is None:
            return f"Command exited with status {error.exit_code}"
        candidate: BaseException = error.__cause__
    else:
        candidate = error
    message = str(candidate).strip()
    if message:
        return message
    exit_code = getattr(error, "exit_code", None)
    return (
        f"Command exited with status {exit_code}" if exit_code is not None else type(error).__name__
    )


def _is_partial_error(error: BaseException) -> bool:
    """Return True when an exception represents a preserved partial transcription outcome."""
    candidate: BaseException | None = error.__cause__ if isinstance(error, typer.Exit) else error
    while candidate is not None:
        if (
            isinstance(candidate, TranscriptionError)
            and candidate.context.get("outcome") == "partial"
        ):
            return True
        candidate = candidate.__cause__
    return False


def persist_failed_session(
    session: TranscriptionSession | None,
    output_dir: Path | None,
    error: BaseException,
    *,
    console: Console,
    logger: logging.Logger,
) -> Path | None:
    """Persist a started failed or partial session without masking the original command error."""
    if session is None or output_dir is None:
        return None
    outcome: SessionOutcome = "partial" if _is_partial_error(error) else "failed"
    label = "Partial summary" if outcome == "partial" else "Failure summary"
    try:
        session.complete(success=False, error_message=failure_message(error), outcome=outcome)
        summary_path = session.save_summary(output_dir)
    except Exception as persistence_error:
        issue = f"{label} could not be saved: {failure_message(persistence_error)}"
        with suppress(Exception):
            logger.warning(
                "Could not persist failed session summary: %s", persistence_error, exc_info=True
            )
        with suppress(Exception):
            console.print(f"[bold red]{escape(issue)}[/bold red]", soft_wrap=True)
        return None

    try:
        console.print(f"{label}: {escape(str(summary_path))}", soft_wrap=True)
    except Exception as notification_error:
        with suppress(Exception):
            logger.warning(
                "%s was saved to %s but could not be shown: %s",
                label,
                summary_path,
                notification_error,
            )
    return summary_path


def notify_saved_summary(
    summary_path: Path,
    *,
    console: Console,
    logger: logging.Logger,
    label: str = "Session summary",
) -> None:
    """Show a saved evidence path without allowing terminal failure to change its outcome."""
    try:
        console.print(f"{label}: {escape(str(summary_path))}", soft_wrap=True)
    except Exception as notification_error:
        with suppress(Exception):
            logger.warning(
                "%s was saved to %s but could not be shown: %s",
                label,
                summary_path,
                notification_error,
            )


def warn_saved_outcome_error(error: BaseException, *, logger: logging.Logger) -> None:
    """Log a post-save command error through the module logger without masking it."""
    with suppress(Exception):
        logger.warning("Session outcome was already saved before a later error: %s", error)


def persist_terminal_session_error(
    session: TranscriptionSession | None,
    output_dir: Path | None,
    error: BaseException,
    *,
    summary_saved: bool,
    console: Console,
    logger: logging.Logger,
) -> Path | None:
    """Persist a failure unless a durable terminal outcome already exists."""
    if summary_saved:
        warn_saved_outcome_error(error, logger=logger)
        return None
    return persist_failed_session(session, output_dir, error, console=console, logger=logger)


def add_music_issue(result: MusicResult, message: str) -> None:
    """Make a track result incomplete while preserving its primary failure."""
    current_error = result.get("error", "").strip()
    if message not in current_error:
        result["error"] = f"{current_error}; {message}" if current_error else message
    if result.get("status") in {"success", "instrumental"}:
        result["status"] = "partial"


def persist_music_session(
    session: TranscriptionSession,
    result: MusicResult,
    output_dir: Path,
    *,
    console: Console,
    logger: logging.Logger,
) -> Path | None:
    """Persist one terminal track result without hiding summary-write failures."""
    lyrics_path = result.get("lyrics")
    if lyrics_path is not None and session.transcript_file != lyrics_path:
        session.add_file(lyrics_path, "transcript")

    for issue in review_errors(session):
        add_music_issue(result, issue)
    status = result.get("status", "failed")
    outcome_by_status: dict[str, SessionOutcome] = {
        "success": "success",
        "instrumental": "instrumental",
        "partial": "partial",
        "failed": "failed",
    }
    outcome = outcome_by_status.get(status, "failed")
    error_message = result.get("error")
    session.complete(
        success=status in {"success", "instrumental"},
        error_message=error_message,
        outcome=outcome,
    )
    try:
        summary_path = session.save_summary(output_dir)
    except Exception as error:
        issue = f"Session summary could not be saved: {failure_message(error)}"
        add_music_issue(result, issue)
        failed_outcome = outcome_by_status.get(result.get("status", "failed"), "failed")
        session.complete(
            success=False,
            error_message=result.get("error"),
            outcome=failed_outcome,
        )
        with suppress(Exception):
            logger.error(issue, exc_info=True)
        with suppress(Exception):
            console.print(f"  [yellow]{escape(issue)}[/yellow]")
        return None

    result["summary"] = summary_path
    label = "Failure summary" if status == "failed" else "Evidence"
    try:
        console.print(f"  {label}: {escape(str(summary_path))}", soft_wrap=True)
    except Exception as notification_error:
        with suppress(Exception):
            logger.warning(
                "Music session summary was saved to %s but could not be shown: %s",
                summary_path,
                notification_error,
            )
    return summary_path


def write_music_lyrics(audio_path: Path, metadata: dict[str, Any], lyrics: str) -> Path:
    """Write lyrics beside the track, keeping an earlier file that may hold corrections."""
    lines = [f"Track: {audio_path.stem}"]
    duration_formatted = metadata.get("duration_formatted")
    if duration_formatted:
        lines.append(f"Duration: {duration_formatted}")
    tempo = metadata.get("tempo")
    if isinstance(tempo, int | float) and tempo > 0:
        lines.append(f"Tempo: {tempo:.0f} BPM")
    key = metadata.get("key")
    if isinstance(key, str) and key and key != "Unknown":
        lines.append(f"Key: {key}")
    if lyrics == "[Instrumental - No Speech Detected]":
        genre_hints = metadata.get("genre_hints")
        if isinstance(genre_hints, list) and genre_hints:
            lines.append(f"Style: {', '.join(str(hint) for hint in genre_hints)}")
    lines.extend(["", lyrics])

    lyrics_path = audio_path.parent / f"{audio_path.stem}_lyrics.txt"
    lyrics_path.parent.mkdir(parents=True, exist_ok=True)
    if lyrics_path.exists() and not lyrics_path.is_symlink():
        lyrics_path = lyrics_path.with_stem(f"{lyrics_path.stem}_{uuid4().hex[:8]}")
    atomic_write(lyrics_path, "\n".join(lines) + "\n", encoding="utf-8")
    return lyrics_path


def write_instrumental_marker(audio_path: Path, metadata: dict[str, Any]) -> Path:
    """Write the same truthful marker for every confirmed instrumental path."""
    return write_music_lyrics(
        audio_path,
        metadata,
        "[Instrumental - No Speech Detected]",
    )


def require_music_transcript_output(
    transcript_path: Path | None,
    *,
    context: str,
) -> Path:
    """Reject missing transcriber output before it reaches readers or cleanup."""
    if transcript_path is None:
        raise TranscriptionError(f"{context} produced no transcript output")

    output_path = Path(transcript_path)
    if not output_path.is_file():
        raise TranscriptionError(f"{context} did not create transcript output: {output_path}")
    return output_path
