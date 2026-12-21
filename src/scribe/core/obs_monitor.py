"""OBS live recording monitor, status line renderer, and safe-stop coordinator."""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from rich.panel import Panel

from scribe.core.obs_websocket import OBS_SOCKET_ERRORS, numeric_status_value
from scribe.core.recording_policy import (
    format_recording_elapsed,
    recording_limit_seconds,
    step_recording_duration_limit,
)

RECORDING_STATUS_CLEAR_WIDTH = 80
RECORDING_STALL_WARNING_SECONDS = 15.0


@dataclass(frozen=True)
class RecordingStopResult:
    """Outcome reported by the live recording monitor."""

    output_path: str | None = None
    unexpected_stop: bool = False
    # True when OBS never acknowledged the stop, so the end of the file is unverified.
    stop_unconfirmed: bool = False


def format_recording_status(
    elapsed_seconds: float,
    command: str = "",
    *,
    include_prompt: bool,
) -> str:
    """Build one complete status line so timer redraws preserve typed input."""
    minutes = int(max(0.0, elapsed_seconds) // 60)
    seconds = int(max(0.0, elapsed_seconds) % 60)
    status = f"Recording: {minutes:02d}:{seconds:02d}"
    if include_prompt:
        return f"{status}  |  Stop [s/stop, Enter]: {command}"
    return status


def write_recording_status(
    elapsed_seconds: float,
    *,
    include_prompt: bool,
    terminal_input_lock: threading.Lock,
    stop_input_buffer: list[str],
    stdout: Any | None = None,
) -> None:
    """Redraw the complete recording status without splitting timer and input."""
    out = sys.stdout if stdout is None else stdout
    with terminal_input_lock:
        command = "".join(stop_input_buffer)
        line = format_recording_status(
            elapsed_seconds,
            command,
            include_prompt=include_prompt,
        )
        out.write(f"\r{line}")
        out.flush()


def clear_recording_status(
    *,
    terminal_input_lock: threading.Lock,
    stdout: Any | None = None,
) -> None:
    """Clear the complete timer and command line before normal output."""
    out = sys.stdout if stdout is None else stdout
    with terminal_input_lock:
        out.write("\r" + " " * RECORDING_STATUS_CLEAR_WIDTH + "\r")
        out.flush()


def check_recording_duration_limit(
    elapsed_seconds: float,
    stop_event: threading.Event,
    warning_issued: bool,
    auto_stop_announced: bool,
    *,
    max_recording_hours: float,
    recording_warning_fraction: float,
    console: Any,
    logger: logging.Logger,
) -> tuple[bool, bool]:
    """Warn near the cap and auto-stop when the configured recording limit is reached."""
    warning_fraction = min(1.0, max(0.1, float(recording_warning_fraction)))
    step = step_recording_duration_limit(
        elapsed_seconds,
        max_hours=max_recording_hours,
        warning_fraction=warning_fraction,
        warning_issued=warning_issued,
        auto_stop_announced=auto_stop_announced,
    )
    limit_seconds = recording_limit_seconds(max_recording_hours)

    if step.emit_warning:
        console.print(
            "[yellow]Recording is nearing the configured limit "
            f"({format_recording_elapsed(elapsed_seconds)} elapsed, "
            f"max {max_recording_hours:.1f}h)[/yellow]"
        )
        logger.warning(
            "Recording nearing configured limit: "
            f"elapsed={elapsed_seconds:.1f}s, max={limit_seconds:.1f}s"
        )

    if step.emit_auto_stop:
        stop_event.set()
        console.print(
            "[yellow]Maximum recording duration reached "
            f"({max_recording_hours:.1f}h) - stopping automatically[/yellow]"
        )
        logger.warning(
            "Auto-stopping recording at configured limit: "
            f"elapsed={elapsed_seconds:.1f}s, max={limit_seconds:.1f}s"
        )

    return step.warning_issued, step.auto_stop_announced


def _issue_safe_stop_record(
    client: Any,
    *,
    reconnect_fn: Callable[[], Any | None],
    clear_status_fn: Callable[[], None],
    console: Any,
    logger: logging.Logger,
) -> tuple[Any, str | None, bool]:
    """Send StopRecord once, retrying through a fresh WebSocket client if needed.

    Returns the client in use, the reported output path, and whether OBS accepted
    the request.
    """
    clear_status_fn()
    console.print("[cyan]Stopping recording...[/cyan]")
    logger.info("Stopping recording...")
    output_path: str | None = None
    accepted = False
    try:
        response = client.stop_record()
        accepted = True
        value = getattr(response, "output_path", None)
        if isinstance(value, str) and value:
            output_path = value
    except Exception as exc:
        logger.warning(f"Stop command failed: {exc}")
        new_client = reconnect_fn()
        if new_client is not None:
            with suppress(Exception):
                client.disconnect()
            client = new_client
            try:
                response = client.stop_record()
                accepted = True
                value = getattr(response, "output_path", None)
                if isinstance(value, str) and value:
                    output_path = value
            except OBS_SOCKET_ERRORS:
                logger.warning("Stop failed after reconnect too")
    return client, output_path, accepted


def wait_for_stop_with_input(
    client: Any,
    stop_event: threading.Event,
    *,
    reconnect_fn: Callable[[], Any | None],
    check_duration_limit_fn: Callable[[float, threading.Event, bool, bool], tuple[bool, bool]],
    write_status_fn: Callable[[float, bool], None],
    clear_status_fn: Callable[[], None],
    console: Any,
    logger: logging.Logger,
    time_fn: Callable[[], float] = time.time,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    deadman_seconds: float = 30.0,
    max_consecutive_errors: int = 10,
    stall_warning_seconds: float = RECORDING_STALL_WARNING_SECONDS,
) -> RecordingStopResult:
    """Monitor an active OBS WebSocket recording until stopped, stalled, or timed out."""
    initial_client = client

    def disconnect_replacement() -> None:
        if client is not initial_client:
            with suppress(Exception):
                client.disconnect()

    has_tty = bool(sys.stdin and sys.stdin.isatty())
    inline_command = bool(has_tty and sys.platform == "win32")
    live_status = bool(has_tty and inline_command)

    if has_tty:
        console.print()
        console.print(
            Panel.fit(
                "[bold green]RECORDING IN PROGRESS[/bold green]\n\n"
                "[white]Type s or stop, then press Enter[/white]\n"
                "[dim]Ctrl+C also stops safely[/dim]",
                border_style="green",
                padding=(1, 2),
            )
        )
        console.print()
    else:
        console.print("[yellow]No interactive terminal - press Ctrl-C to stop recording[/yellow]")

    start_time = time_fn()
    last_active = True
    last_update = -1
    consecutive_errors = 0
    stop_requested_at: float | None = None
    warning_issued = False
    auto_stop_announced = False
    stopped_output_path: str | None = None
    last_output_bytes: int | float | None = None
    last_output_progress_at = monotonic_fn()
    stall_warning_issued = False

    write_status_fn(0.0, inline_command)
    if has_tty and not inline_command:
        sys.stdout.write("\nStop [s/stop, Enter]: ")
        sys.stdout.flush()

    stop_requested = False
    stop_accepted = False
    # Set while OBS is unreachable, so a capture that ended in that gap is not
    # mistaken for one that ran until the stop request.
    contact_lost = False

    while True:
        status = None
        try:
            status = client.get_record_status()
            active = getattr(status, "output_active", False)
            consecutive_errors = 0
            if active:
                contact_lost = False
        except OBS_SOCKET_ERRORS:
            consecutive_errors += 1
            if consecutive_errors >= max_consecutive_errors:
                clear_status_fn()
                console.print("[yellow]Connection lost - reconnecting...[/yellow]")
                new_client = reconnect_fn()
                if new_client:
                    with suppress(Exception):
                        client.disconnect()
                    client = new_client
                    console.print("[green]Reconnected to OBS[/green]")
                    consecutive_errors = 0
                else:
                    console.print("[red]Could not reconnect to OBS[/red]")
                    contact_lost = True
                    consecutive_errors = 0
                    if stop_requested:
                        console.print(
                            "[yellow]Assuming recording stopped (connection lost)[/yellow]"
                        )
                        disconnect_replacement()
                        return RecordingStopResult(
                            stopped_output_path, stop_unconfirmed=not stop_accepted
                        )
            active = last_active

        output_bytes = (
            numeric_status_value(status, "output_bytes") if active and status is not None else None
        )
        if output_bytes is not None:
            if last_output_bytes is None or output_bytes > last_output_bytes:
                last_output_progress_at = monotonic_fn()
                stall_warning_issued = False
            elif (
                not stop_requested
                and not stall_warning_issued
                and monotonic_fn() - last_output_progress_at >= stall_warning_seconds
            ):
                clear_status_fn()
                console.print(
                    "[bold red]Recording warning: OBS is active, but its output byte "
                    "counter has stopped advancing. Check OBS and available disk "
                    "space immediately.[/bold red]"
                )
                logger.error("OBS recording output byte counter stalled")
                stall_warning_issued = True
            last_output_bytes = output_bytes

        if stop_event.is_set() and active and not stop_requested:
            stop_requested = True
            stop_requested_at = time_fn()
            client, reported, stop_accepted = _issue_safe_stop_record(
                client,
                reconnect_fn=reconnect_fn,
                clear_status_fn=clear_status_fn,
                console=console,
                logger=logger,
            )
            if stop_accepted:
                # OBS accepts a stop only while recording, so the gap lost nothing.
                contact_lost = False
            if reported:
                stopped_output_path = reported

        if stop_requested and stop_requested_at is not None:
            if time_fn() - stop_requested_at > deadman_seconds:
                clear_status_fn()
                console.print(
                    "[yellow]OBS did not confirm stop within "
                    f"{int(deadman_seconds)}s - proceeding anyway[/yellow]"
                )
                logger.warning("Deadman timer expired waiting for OBS to confirm stop")
                disconnect_replacement()
                return RecordingStopResult(stopped_output_path, stop_unconfirmed=not stop_accepted)

        if not active and last_active:
            clear_status_fn()
            unexpected_stop = contact_lost or (not stop_requested and not stop_event.is_set())
            if unexpected_stop:
                console.print(
                    "[bold red]OBS stopped recording unexpectedly. Scribe will "
                    "preserve the partial file and report this session as "
                    "incomplete.[/bold red]"
                )
                logger.error("OBS stopped recording before a Scribe stop request")
            else:
                console.print("[green]Recording stopped[/green]")
                logger.info("Recording stopped")
            disconnect_replacement()
            return RecordingStopResult(stopped_output_path, unexpected_stop)

        elapsed_seconds = max(0.0, time_fn() - start_time)
        warning_issued, auto_stop_announced = check_duration_limit_fn(
            elapsed_seconds,
            stop_event,
            warning_issued,
            auto_stop_announced,
        )

        if stop_event.is_set() and active and not stop_requested:
            stop_requested = True
            stop_requested_at = time_fn()
            client, reported, stop_accepted = _issue_safe_stop_record(
                client,
                reconnect_fn=reconnect_fn,
                clear_status_fn=clear_status_fn,
                console=console,
                logger=logger,
            )
            if reported:
                stopped_output_path = reported

        if active and live_status and int(elapsed_seconds) > last_update:
            last_update = int(elapsed_seconds)
            write_status_fn(elapsed_seconds, inline_command)

        last_active = active
        sleep_fn(0.5)


def wait_for_stop_cli(
    stop_event: threading.Event,
    client: Any | None,
    *,
    check_duration_limit_fn: Callable[[float, threading.Event, bool, bool], tuple[bool, bool]],
    write_status_fn: Callable[[float, bool], None],
    clear_status_fn: Callable[[], None],
    console: Any,
    logger: logging.Logger,
    time_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str | None:
    """Wait for stop in CLI fallback mode and stop via WebSocket only when available."""
    has_tty = bool(sys.stdin and sys.stdin.isatty())
    inline_command = bool(has_tty and sys.platform == "win32")
    live_status = bool(has_tty and inline_command)

    if has_tty:
        console.print()
        console.print(
            Panel.fit(
                "[bold white on red]  RECORDING  [/bold white on red]\n\n"
                "[yellow]Type s or stop, then press Enter[/yellow]\n"
                "[dim]Ctrl+C also stops safely[/dim]",
                border_style="red",
                padding=(1, 2),
            )
        )
        console.print()

    start_time = time_fn()
    last_update = -1
    warning_issued = False
    auto_stop_announced = False

    write_status_fn(0.0, inline_command)
    if has_tty and not inline_command:
        sys.stdout.write("\nStop [s/stop, Enter]: ")
        sys.stdout.flush()

    while not stop_event.is_set():
        elapsed = max(0.0, time_fn() - start_time)
        warning_issued, auto_stop_announced = check_duration_limit_fn(
            elapsed,
            stop_event,
            warning_issued,
            auto_stop_announced,
        )
        if live_status and int(elapsed) > last_update:
            last_update = int(elapsed)
            write_status_fn(elapsed, inline_command)
        sleep_fn(0.2)

    clear_status_fn()

    if client is not None:
        console.print("[cyan]Stopping recording through OBS WebSocket...[/cyan]")
        logger.info("Stopping CLI-started recording through OBS WebSocket")
        try:
            response = client.stop_record()
        except Exception as exc:
            console.print(
                "[yellow]OBS did not accept the safe stop request. Stop recording "
                "manually; Scribe will not terminate OBS.[/yellow]"
            )
            logger.warning("Could not stop emergency capture through WebSocket: %s", exc)
            return None
        value = getattr(response, "output_path", None)
        return value if isinstance(value, str) and value else None

    console.print(
        "[yellow]Stop recording in OBS now. Scribe will wait for the file to "
        "finish and will not terminate OBS or touch a live file.[/yellow]"
    )
    logger.warning("Manual OBS stop required because WebSocket control is unavailable")
    return None
