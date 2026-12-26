"""
OBS Studio recording integration (migrated from working record.py).

This module provides OBS WebSocket integration for automated recording
with fallback to CLI control, delegating lifecycle, WebSocket discovery,
live monitoring, and media finalization to typed core modules.
"""

import logging
import os  # Preserved for monkeypatches targeting scribe.core.recorder.os.path
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from rich.markup import escape

from scribe.core.obs_lifecycle import (
    clean_obs_crash_sentinel as _clean_obs_crash_sentinel_impl,
)
from scribe.core.obs_lifecycle import (
    is_obs_auth_error as _is_obs_auth_error_impl,
)
from scribe.core.obs_lifecycle import (
    launch_obs as _launch_obs_impl,
)
from scribe.core.obs_lifecycle import (
    listen_readline as _listen_readline_impl,
)
from scribe.core.obs_lifecycle import (
    listen_windows as _listen_windows_impl,
)
from scribe.core.obs_lifecycle import (
    obs_config_dir as _obs_config_dir_impl,
)
from scribe.core.obs_lifecycle import (
    obs_process_running as _obs_process_running_impl,
)
from scribe.core.obs_lifecycle import (
    obs_recording_process_running as _obs_recording_process_running_impl,
)
from scribe.core.obs_lifecycle import (
    port_listening as _port_listening_impl,
)
from scribe.core.obs_lifecycle import (
    start_stop_listener as _start_stop_listener_impl,
)
from scribe.core.obs_monitor import (
    RECORDING_STALL_WARNING_SECONDS as _RECORDING_STALL_WARNING_SECONDS,
)
from scribe.core.obs_monitor import (
    RECORDING_STATUS_CLEAR_WIDTH as _RECORDING_STATUS_CLEAR_WIDTH,
)
from scribe.core.obs_monitor import (
    RecordingStopResult,
)
from scribe.core.obs_monitor import (
    check_recording_duration_limit as _check_recording_duration_limit_impl,
)
from scribe.core.obs_monitor import (
    clear_recording_status as _clear_recording_status_impl,
)
from scribe.core.obs_monitor import (
    format_recording_status as _format_recording_status_impl,
)
from scribe.core.obs_monitor import (
    wait_for_stop_cli as _wait_for_stop_cli_impl,
)
from scribe.core.obs_monitor import (
    wait_for_stop_with_input as _wait_for_stop_with_input_impl,
)
from scribe.core.obs_monitor import (
    write_recording_status as _write_recording_status_impl,
)
from scribe.core.obs_websocket import (
    OBS_SOCKET_ERRORS as _OBS_SOCKET_ERRORS,
)
from scribe.core.obs_websocket import (
    RECORDING_START_TIMEOUT_SECONDS as _RECORDING_START_TIMEOUT_SECONDS,
)
from scribe.core.obs_websocket import (
    OBSPreflightResult,
)
from scribe.core.obs_websocket import (
    candidate_obs_hosts as _candidate_obs_hosts_impl,
)
from scribe.core.obs_websocket import (
    candidate_obs_ports as _candidate_obs_ports_impl,
)
from scribe.core.obs_websocket import (
    check_obs_preflight as _check_obs_preflight_impl,
)
from scribe.core.obs_websocket import (
    get_effective_record_dir as _get_effective_record_dir_impl,
)
from scribe.core.obs_websocket import (
    numeric_status_value as _numeric_status_value_impl,
)
from scribe.core.obs_websocket import (
    obs_password_fix_suggestion as _obs_password_fix_suggestion_impl,
)
from scribe.core.obs_websocket import (
    obs_port_fix_suggestion as _obs_port_fix_suggestion_impl,
)
from scribe.core.obs_websocket import (
    reconnect_obs_client as _reconnect_obs_client_impl,
)
from scribe.core.obs_websocket import (
    set_record_dir_if_possible as _set_record_dir_if_possible_impl,
)
from scribe.core.obs_websocket import (
    start_recording_if_needed as _start_recording_if_needed_impl,
)
from scribe.core.obs_websocket import (
    try_connect_to_running_obs as _try_connect_to_running_obs_impl,
)
from scribe.core.obs_websocket import (
    wait_for_obs_startup as _wait_for_obs_startup_impl,
)
from scribe.core.recording_media import (
    MediaIdentity,
    low_recording_space_warning,
    other_new_media,
    private_obs_fallback_dir,
    refresh_media_identity,
    split_recording_parts,
)
from scribe.core.recording_media import (
    confirm_recording_file_progress as _confirm_recording_file_progress_impl,
)
from scribe.core.recording_media import (
    discover_recorded_media as _discover_recorded_media_impl,
)
from scribe.core.recording_media import (
    ensure_dir_writable as _ensure_dir_writable_impl,
)
from scribe.core.recording_media import (
    finalize_recording_media as _finalize_recording_media_impl,
)
from scribe.core.recording_media import (
    newest_media_since as _newest_media_since_impl,
)
from scribe.core.recording_media import (
    normalized_media_path as _normalized_media_path_impl,
)
from scribe.core.recording_media import (
    recording_media_snapshot as _recording_media_snapshot_impl,
)
from scribe.core.recording_media import (
    remux_mkv_to_mp4 as _remux_mkv_to_mp4_impl,
)
from scribe.core.recording_media import (
    safe_recording_filename as _safe_recording_filename_impl,
)
from scribe.core.recording_media import (
    select_recording_media as _select_recording_media_impl,
)
from scribe.core.recording_media import (
    usable_reported_media as _usable_reported_media_impl,
)
from scribe.core.recording_media import (
    wait_until_file_finalized as _wait_until_file_finalized_impl,
)
from scribe.core.recording_policy import (
    OBSActiveRecordingError,
    OBSAuthenticationError,
    RecordingEvent,
    RecordingPhase,
    RecordingSessionTracker,
    format_recording_elapsed,
    recording_limit_seconds,
    recording_media_candidate_dirs,
    recording_warning_seconds,
    should_fallback_websocket_to_cli,
)
from scribe.exceptions import ProcessError
from scribe.models.config import ScribeConfig
from scribe.utils.logging import get_logger
from scribe.utils.obs_config import read_obs_websocket_config
from scribe.utils.platform import get_ffmpeg_path, get_obs_executable_path

logger = get_logger(__name__)

_RECORDING_FILE_PROOF_TIMEOUT_SECONDS = 15.0

obs_error: Any = None
obs_reqs: Any = None

# Try to import OBS WebSocket library
try:
    from obsws_python import error as _obs_error
    from obsws_python import reqs as _obs_reqs

    obs_error = _obs_error
    obs_reqs = _obs_reqs
    OBS_AVAILABLE = True

    # Silence obsws_python's root-propagating logger.exception() chatter for
    # scribe-handled startup retries and IPv6 probes.
    logging.getLogger("obsws_python").setLevel(logging.CRITICAL)
except ImportError:
    OBS_AVAILABLE = False
    logger.warning("obsws_python not installed. OBS integration will use CLI fallback only.")

__all__ = [
    "OBS_AVAILABLE",
    "_OBS_SOCKET_ERRORS",
    "_RECORDING_STALL_WARNING_SECONDS",
    "_RECORDING_START_TIMEOUT_SECONDS",
    "_RECORDING_STATUS_CLEAR_WIDTH",
    "OBSPreflightResult",
    "OBSRecorder",
    "RecordingStopResult",
]


class OBSRecorder:
    """
    OBS Studio recording integration with WebSocket and CLI fallback.

    Coordinates OBS connection, startup proof, live stop monitoring,
    MKV-to-MP4 remuxing, and atomic recording finalization.
    """

    def __init__(self, config: ScribeConfig) -> None:
        self.config = config
        self.obs_host = config.obs_host
        self.obs_port = config.obs_port
        self.obs_password = config.obs_password
        self.output_folder = config.output_folder
        self.max_recording_hours = config.max_recording_hours
        self.recording_warning_fraction = config.recording_warning_fraction
        self._session = RecordingSessionTracker()
        self._terminal_input_lock = threading.Lock()
        self._stop_input_buffer: list[str] = []

    def record(self, meeting_name: str) -> Path:
        """Start OBS recording and wait for completion."""
        logger.info(f"Starting OBS recording: {meeting_name}")
        self._session = RecordingSessionTracker()
        self._session.advance(RecordingEvent.BEGIN)

        try:
            self._ensure_dir_writable(self.output_folder)
        except (ProcessError, OSError) as exc:
            logger.warning(f"Cannot use configured output folder: {exc}")
            fallback = private_obs_fallback_dir()
            logger.warning(f"Falling back to: {fallback}")
            self.output_folder = self._ensure_dir_writable(fallback)
            if os.name == "posix":
                with suppress(OSError):
                    os.chmod(self.output_folder, 0o700)

        stop_event, restore_sigint = self._start_stop_listener()

        try:
            if OBS_AVAILABLE:
                return self._record_with_websocket(meeting_name, stop_event)
            logger.info("Using CLI fallback (obsws_python not available)")
            return self._record_with_cli(meeting_name, stop_event)
        except ProcessError:
            with suppress(ValueError):
                self._session.advance(RecordingEvent.CANCEL)
            raise
        except OSError as exc:
            logger.error("Recording failed (OS error): %s", exc)
            with suppress(ValueError):
                self._session.advance(RecordingEvent.CANCEL)
            raise ProcessError(
                f"OBS recording failed: {exc}",
                context={"meeting": meeting_name, "phase": self._session.phase.value},
            ) from exc
        except Exception as exc:
            logger.error(f"Recording failed: {exc}")
            with suppress(ValueError):
                self._session.advance(RecordingEvent.CANCEL)
            raise ProcessError(
                f"OBS recording failed: {exc}",
                context={"meeting": meeting_name, "phase": self._session.phase.value},
            ) from exc
        finally:
            restore_sigint()

    def _ensure_recording_session_started(self) -> None:
        """Begin the lifecycle when callers invoke websocket helpers directly."""
        if self._session.phase == RecordingPhase.IDLE:
            self._session.advance(RecordingEvent.BEGIN)

    def _record_with_websocket(self, meeting_name: str, stop_event: threading.Event) -> Path:
        """Record using OBS WebSocket, falling back to CLI only on connection failure."""
        self._ensure_recording_session_started()
        try:
            with self._connect_obs() as client:
                self._set_record_dir_if_possible(client, str(self.output_folder))
                eff_dir = self._get_effective_record_dir(client, str(self.output_folder))

                self._warn_if_low_disk_space(eff_dir)
                media_baseline = self._recording_media_snapshot(eff_dir)
                start_ts = time.time()
                self._start_recording_if_needed(client)
                self._session.advance(RecordingEvent.CONNECT_OK)

                confirmed_media = self._confirm_recording_file_progress(
                    eff_dir,
                    start_ts,
                    exclude=media_baseline,
                )
                if confirmed_media is None:
                    from scribe.utils.logging import console

                    console.print(
                        "[yellow]OBS output is advancing, but the recording file path "
                        "is not visible yet. Recording will continue while Scribe keeps "
                        "tracking it.[/yellow]"
                    )

                stop_result = self._wait_for_stop_with_input(client, stop_event)
                self._session.advance(RecordingEvent.STOP_REQUESTED)

                confirmed_path = confirmed_media[0] if confirmed_media is not None else None
                try:
                    media, ext, identity = self._select_recording_media(
                        reported_path=stop_result.output_path,
                        confirmed_path=confirmed_path,
                        primary_dir=eff_dir,
                        start_ts=start_ts,
                        exclude=media_baseline,
                    )
                except ProcessError:
                    with suppress(ValueError):
                        self._session.advance(RecordingEvent.MEDIA_MISSING)
                    raise
                self._session.advance(RecordingEvent.MEDIA_FOUND)

                parts = split_recording_parts(
                    media, confirmed_path, eff_dir, start_ts, media_baseline
                )
                if parts:
                    listed = "\n".join(f"  {part}" for part in parts)
                    raise ProcessError(
                        "OBS split this recording into several files, and Scribe handles one "
                        "file per recording. Every part was left where OBS saved it:\n"
                        f"{listed}\nTranscribe them with `scribe batch`. To get one file next "
                        "time, turn off Automatic File Splitting in OBS Settings -> Output -> "
                        "Recording."
                    )
                if others := other_new_media(media, eff_dir, start_ts, media_baseline):
                    from scribe.utils.logging import console

                    listed = "\n".join(f"  {escape(str(other))}" for other in others)
                    console.print(
                        "[yellow]Other new videos are in the recording folder. If OBS split this "
                        "recording, they are its other parts and are not in this "
                        f"transcript:[/yellow]\n{listed}"
                    )

                if not self._wait_until_file_finalized(media):
                    raise ProcessError(
                        "OBS did not finish the recording file, so Scribe left the "
                        f"live file untouched: {media}. Check OBS before processing it."
                    )
                final_path = self._finalize_recording(
                    media,
                    ext,
                    meeting_name,
                    start_ts,
                    identity=refresh_media_identity(identity),
                )
                if stop_result.stop_unconfirmed:
                    raise ProcessError(
                        "Scribe lost contact with OBS and could not confirm when the "
                        "recording ended, so it may be incomplete. The recording was "
                        f"preserved at: {final_path}"
                    )
                if stop_result.unexpected_stop:
                    raise ProcessError(
                        "OBS stopped recording unexpectedly before Scribe received a stop "
                        f"request. The partial recording was preserved at: {final_path}"
                    )
                self._session.advance(RecordingEvent.FINALIZED)
                return final_path

        except (OBSActiveRecordingError, OBSAuthenticationError) as exc:
            logger.debug(
                "OBS WebSocket %s: %s",
                "auth failed" if isinstance(exc, OBSAuthenticationError) else "busy",
                exc,
            )
            with suppress(ValueError):
                self._session.advance(
                    RecordingEvent.CONNECT_BUSY
                    if isinstance(exc, OBSActiveRecordingError)
                    else RecordingEvent.CONNECT_AUTH_FAIL
                )
            raise ProcessError(str(exc), context={"phase": self._session.phase.value}) from exc
        except ConnectionError as exc:
            if should_fallback_websocket_to_cli(exc) and not self._obs_process_running():
                logger.warning("WebSocket connection failed, falling back to CLI mode")
                return self._record_with_cli(meeting_name, stop_event)
            with suppress(ValueError):
                self._session.advance(RecordingEvent.CANCEL)
            raise ProcessError(
                f"OBS WebSocket connection failed: {exc}",
                context={"phase": self._session.phase.value},
            ) from exc

    @staticmethod
    def _warn_if_low_disk_space(directory: str | Path) -> None:
        """Warn before a recording starts on a drive that may fill during the meeting."""
        warning = low_recording_space_warning(directory)
        if warning is not None:
            from scribe.utils.logging import console

            console.print(f"[bold yellow]{escape(warning)}[/bold yellow]")
            logger.warning(warning)

    @staticmethod
    def _select_recording_media(
        *,
        reported_path: str | None,
        primary_dir: str | Path,
        start_ts: float,
        confirmed_path: str | None = None,
        exclude: set[str] | None = None,
    ) -> tuple[str, str, MediaIdentity]:
        """Choose the capture Scribe may move, or leave every file in place."""
        return _select_recording_media_impl(
            reported_path=reported_path,
            primary_dir=primary_dir,
            start_ts=start_ts,
            confirmed_path=confirmed_path,
            exclude=exclude,
        )

    @staticmethod
    def _usable_reported_media(path: str | None, start_ts: float) -> tuple[str, str] | None:
        """Return an OBS-reported output path when it is a fresh real file."""
        return _usable_reported_media_impl(path, start_ts)

    def _confirm_recording_file_progress(
        self,
        primary_dir: str,
        start_ts: float,
        *,
        timeout: float = _RECORDING_FILE_PROOF_TIMEOUT_SECONDS,
        stop_event: threading.Event | None = None,
        exclude: set[str] | None = None,
    ) -> tuple[str, str] | None:
        """Confirm that a fresh OBS media file exists and is growing."""
        return _confirm_recording_file_progress_impl(
            primary_dir,
            start_ts,
            timeout=timeout,
            stop_event=stop_event,
            exclude=exclude,
            newest_media_fn=self._newest_media_since,
            sleep_fn=time.sleep,
            monotonic_fn=time.monotonic,
            logger=logger,
        )

    @staticmethod
    def _normalized_media_path(path: str | Path) -> str:
        """Normalize a media path for stable cross-platform identity checks."""
        return _normalized_media_path_impl(path)

    def _recording_media_snapshot(self, primary_dir: str | Path) -> set[str]:
        """Snapshot existing MP4/MKV files so they cannot prove a new recording."""
        return _recording_media_snapshot_impl(primary_dir)

    def _discover_recorded_media(
        self,
        primary_dir: str,
        start_ts: float,
        *,
        max_attempts: int = 30,
        exclude: set[str] | None = None,
    ) -> tuple[str, str]:
        """Search adaptive candidate folders for media written after ``start_ts``."""
        return _discover_recorded_media_impl(
            primary_dir,
            start_ts,
            phase_value=self._session.phase.value,
            max_attempts=max_attempts,
            exclude=exclude,
            newest_media_fn=self._newest_media_since,
            sleep_fn=time.sleep,
            logger=logger,
        )

    def _record_with_cli(self, meeting_name: str, stop_event: threading.Event) -> Path:
        """Start emergency capture only when Scribe can stop it, or the user owns it."""
        from scribe.utils.logging import console

        self._ensure_recording_session_started()
        console.print("[yellow]Using CLI fallback mode[/yellow]")
        obs_exe = get_obs_executable_path()
        obs_running = self._obs_process_running()

        if self._obs_recording_process_running():
            raise ProcessError(
                "OBS appears to be recording already. Scribe left that recording "
                "untouched. Finish it manually before starting another session."
            )

        self._warn_if_low_disk_space(self.output_folder)
        media_baseline = self._recording_media_snapshot(self.output_folder)
        start_ts = time.time()
        if obs_running:
            raise ProcessError(
                "OBS is already running, but Scribe cannot guarantee a stop for "
                "another recording instance. That process was left untouched. "
                "Confirm it is not recording, close it, reopen OBS, and run "
                "`scribe rec --check`."
            )
        if obs_exe is not None:
            console.print("[cyan]Starting OBS emergency capture...[/cyan]")
            try:
                self._launch_obs(obs_exe, start_recording=True, allow_multi=False)
            except OSError as exc:
                raise ProcessError(f"Could not launch OBS emergency capture: {exc}") from exc
        else:
            console.print(
                "[yellow]OBS executable was not found. Open OBS and click Start "
                "Recording now; Scribe will verify the media file.[/yellow]"
            )

        console.print()
        console.print("[cyan]Waiting for proof that recording data is being written...[/cyan]")
        console.print("[dim]Looking for new media files in:[/dim]")

        candidate_dirs = recording_media_candidate_dirs(self.output_folder)
        for directory in candidate_dirs:
            if directory.exists():
                console.print(f"[dim]  - {directory}[/dim]")

        confirmed_media = self._confirm_recording_file_progress(
            str(self.output_folder),
            start_ts,
            timeout=30.0,
            stop_event=stop_event,
            exclude=media_baseline,
        )
        if stop_event.is_set() and confirmed_media is None:
            raise ProcessError("Recording cancelled before a file was detected")

        if confirmed_media is None:
            console.print()
            console.print("[bold red]ERROR: No recording file detected[/bold red]")
            console.print()
            console.print("[yellow]Possible causes:[/yellow]")
            console.print("  1. OBS is not actually recording (check OBS window)")
            console.print("  2. OBS is recording to a different folder")
            console.print("  3. OBS could not initialize its encoder or output file")
            console.print()
            console.print("[yellow]To fix:[/yellow]")
            console.print("  1. Open OBS Studio manually")
            console.print("  2. Click 'Start Recording' button")
            console.print("  3. Run 'scribe rec' again")
            console.print()
            raise ProcessError(
                "No media file appeared after starting recording. "
                "OBS may not be recording. Please check OBS window and start recording manually.",
                context={"phase": self._session.phase.value},
            )

        found_path, ext = confirmed_media
        recorded_path = Path(found_path)
        self._session.advance(RecordingEvent.USE_CLI_FALLBACK)

        console.print(f"[green]Recording confirmed: {recorded_path.name} is growing[/green]")
        console.print()

        control_client = None
        if OBS_AVAILABLE:
            try:
                candidate = self._try_connect_to_running_obs(
                    self._candidate_obs_hosts(), self._candidate_obs_ports()
                )
                if candidate is not None:
                    status = candidate.get_record_status()
                    if getattr(status, "output_active", False):
                        control_client = candidate
                    else:
                        with suppress(Exception):
                            candidate.disconnect()
            except OBSAuthenticationError:
                logger.warning("Emergency capture is active, but WebSocket authentication failed")

        try:
            stopped_path = self._wait_for_stop_cli(stop_event, control_client)
        finally:
            if control_client is not None:
                with suppress(Exception):
                    control_client.disconnect()
        self._session.advance(RecordingEvent.STOP_REQUESTED)

        console.print()
        console.print("[cyan]Waiting for OBS to finalize file...[/cyan]")
        console.print("[dim]This may take a few seconds...[/dim]")

        media, ext, identity = self._select_recording_media(
            reported_path=stopped_path,
            confirmed_path=found_path,
            primary_dir=str(self.output_folder),
            start_ts=start_ts,
            exclude=media_baseline,
        )
        recorded_path = Path(media)

        if not self._wait_until_file_finalized(str(recorded_path)):
            raise ProcessError(
                "The recording file is still growing, so Scribe left it in place "
                f"instead of moving a live file: {recorded_path}. Stop recording in "
                "OBS, then process that file directly."
            )

        self._session.advance(RecordingEvent.MEDIA_FOUND)
        final_path = self._finalize_recording(
            recorded_path,
            ext,
            meeting_name,
            start_ts,
            identity=refresh_media_identity(identity),
        )
        self._session.advance(RecordingEvent.FINALIZED)
        return final_path

    def check_obs_preflight(self, timeout: float = 0.75) -> OBSPreflightResult:
        """Fast, read-only OBS WebSocket preflight."""
        return _check_obs_preflight_impl(
            obs_host=self.obs_host,
            obs_port=self.obs_port,
            obs_password=self.obs_password,
            obs_available=OBS_AVAILABLE,
            obs_reqs_mod=obs_reqs,
            obs_error_mod=obs_error,
            hosts=self._candidate_obs_hosts(),
            ports=self._candidate_obs_ports(),
            obs_process_running_fn=self._obs_process_running,
            obs_recording_process_running_fn=self._obs_recording_process_running,
            read_obs_websocket_config_fn=read_obs_websocket_config,
            port_listening_fn=self._port_listening,
            timeout=timeout,
        )

    def _obs_port_fix_suggestion(self, obs_port: int) -> str:
        return _obs_port_fix_suggestion_impl(obs_port)

    @staticmethod
    def _obs_password_fix_suggestion(*, wrong: bool = False) -> str:
        return _obs_password_fix_suggestion_impl(wrong=wrong)

    @staticmethod
    def _is_obs_auth_error(error: Exception | str) -> bool:
        """Return True when OBS WebSocket rejected authentication."""
        return _is_obs_auth_error_impl(error)

    def _obs_process_running(self) -> bool:
        """Check whether an OBS process is currently running."""
        from scribe.utils.platform import is_windows

        return _obs_process_running_impl(is_windows_fn=is_windows, run_fn=subprocess.run)

    def _obs_recording_process_running(self) -> bool:
        """Check whether OBS has an active recording mux process."""
        from scribe.utils.platform import is_windows

        return _obs_recording_process_running_impl(is_windows_fn=is_windows, run_fn=subprocess.run)

    def _obs_config_dir(self) -> Path | None:
        """Return OBS Studio's per-user config directory for this platform."""
        from scribe.utils.platform import is_macos, is_windows

        return _obs_config_dir_impl(is_windows_fn=is_windows, is_macos_fn=is_macos)

    def _clean_obs_crash_sentinel(self) -> None:
        """Remove OBS crash/unclean-shutdown markers."""
        _clean_obs_crash_sentinel_impl(self._obs_config_dir(), logger=logger)

    def _launch_obs(
        self,
        obs_exe: Path,
        *,
        start_recording: bool = False,
        allow_multi: bool = False,
    ) -> None:
        """Launch OBS for the current platform."""
        from scribe.utils.platform import is_macos, is_windows

        _launch_obs_impl(
            obs_exe,
            start_recording=start_recording,
            allow_multi=allow_multi,
            is_macos_fn=is_macos,
            is_windows_fn=is_windows,
            popen_fn=subprocess.Popen,
        )

    def _try_connect_to_running_obs(self, hosts: list[str], ports: list[int]) -> Any | None:
        """Attempt to connect to already-running OBS instance."""
        return _try_connect_to_running_obs_impl(
            hosts=hosts,
            ports=ports,
            obs_password=self.obs_password,
            obs_reqs_mod=obs_reqs,
            obs_error_mod=obs_error,
            port_listening_fn=self._port_listening,
            sleep_fn=time.sleep,
            logger=logger,
        )

    def _wait_for_obs_startup(
        self, hosts: list[str], ports: list[int], max_wait_seconds: int
    ) -> Any | None:
        """Wait for OBS to start and attempt connection with retry."""
        return _wait_for_obs_startup_impl(
            hosts=hosts,
            ports=ports,
            max_wait_seconds=max_wait_seconds,
            obs_password=self.obs_password,
            obs_reqs_mod=obs_reqs,
            obs_error_mod=obs_error,
            port_listening_fn=self._port_listening,
            sleep_fn=time.sleep,
            logger=logger,
        )

    @contextmanager
    def _connect_obs(self, max_wait_seconds: int = 15) -> Generator[Any, None, None]:
        """Connect to OBS WebSocket with conservative non-destructive recovery."""
        from scribe.utils.logging import console

        hosts = self._candidate_obs_hosts()
        ports = self._candidate_obs_ports()

        console.print(f"[cyan]Connecting to OBS (checking {hosts[0]}:{ports[0]})...[/cyan]")

        client = self._try_connect_to_running_obs(hosts, ports)
        if client:
            console.print("[green]Connected to OBS[/green]")
            try:
                yield client
            finally:
                with suppress(Exception):
                    client.disconnect()
            return

        if self._obs_recording_process_running():
            raise OBSActiveRecordingError(
                "OBS appears to be actively recording, but WebSocket is unreachable. "
                "Refusing to restart OBS during an active recording. Finish the "
                "recording manually, then run `scribe rec --check` before the next one."
            )

        obs_was_running = self._obs_process_running()
        if obs_was_running:
            console.print(
                "[yellow]OBS is running without WebSocket; attempting a "
                "non-destructive relaunch...[/yellow]"
            )
            logger.warning(
                "OBS process detected without a reachable WebSocket; launching "
                "another instance without terminating the existing process"
            )

        obs_exe = get_obs_executable_path()
        max_launch_attempts = 1 if obs_was_running else 2

        for attempt in range(1, max_launch_attempts + 1):
            console.print(
                f"[cyan]Preparing OBS (attempt {attempt}/{max_launch_attempts})...[/cyan]"
            )

            if not obs_was_running:
                self._clean_obs_crash_sentinel()

            if not obs_exe:
                break

            action = "Relaunching" if obs_was_running else "Starting"
            console.print(f"[cyan]{action} OBS Studio...[/cyan]")
            logger.info("%s OBS (attempt %d)...", action, attempt)
            try:
                self._launch_obs(obs_exe, allow_multi=obs_was_running)
            except OSError as exc:
                logger.warning(f"Could not launch OBS: {exc}")
                continue

            console.print("[cyan]Waiting for OBS to start...[/cyan]")
            client = self._wait_for_obs_startup(hosts, ports, max_wait_seconds)
            if client:
                console.print("[green]Connected to OBS[/green]")
                try:
                    yield client
                finally:
                    with suppress(Exception):
                        client.disconnect()
                return

            logger.warning("OBS launched but WebSocket unreachable (attempt %d)", attempt)

        if obs_was_running:
            raise ConnectionError(
                "OBS was running without a reachable WebSocket, and relaunching it did "
                "not restore the connection. Close all OBS instances, reopen OBS, and "
                "run `scribe rec --check`."
            )
        raise ConnectionError(
            "Could not connect to OBS WebSocket. Ensure OBS is installed, "
            "WebSocket server is enabled (Tools -> WebSocket Server Settings), "
            "and SCRIBE_OBS_PASSWORD matches if authentication is on."
        )

    def _candidate_obs_hosts(self) -> list[str]:
        """Return deduplicated OBS hosts to try, preserving preferred order."""
        return _candidate_obs_hosts_impl(self.obs_host)

    def _candidate_obs_ports(self) -> list[int]:
        """Return deduplicated OBS ports to try."""
        return _candidate_obs_ports_impl(self.obs_port)

    def _set_record_dir_if_possible(self, client: Any, out_dir: str) -> bool:
        """Set OBS recording directory."""
        from scribe.utils.logging import console

        return _set_record_dir_if_possible_impl(
            client,
            out_dir,
            obs_error_mod=obs_error,
            console=console,
            logger=logger,
        )

    def _start_recording_if_needed(
        self,
        client: Any,
        *,
        timeout: float = _RECORDING_START_TIMEOUT_SECONDS,
    ) -> None:
        """Start a fresh recording and prove that OBS output is advancing."""
        from scribe.utils.logging import console

        _start_recording_if_needed_impl(
            client,
            timeout=timeout,
            console=console,
            logger=logger,
            monotonic_fn=time.monotonic,
            sleep_fn=time.sleep,
        )

    @staticmethod
    def _numeric_status_value(status: Any, name: str) -> int | float | None:
        """Read a real numeric OBS status counter without accepting mock-like values."""
        return _numeric_status_value_impl(status, name)

    def _reconnect_client(self) -> Any | None:
        """Try to re-establish a WebSocket connection to OBS."""
        return _reconnect_obs_client_impl(
            obs_host=self.obs_host,
            obs_port=self.obs_port,
            obs_password=self.obs_password,
            obs_reqs_mod=obs_reqs,
            port_listening_fn=self._port_listening,
            logger=logger,
        )

    def _recording_limit_seconds(self) -> float:
        """Return the hard auto-stop limit in seconds."""
        return recording_limit_seconds(self.max_recording_hours)

    def _recording_warning_seconds(self) -> float:
        """Return the warning threshold in seconds."""
        warning_fraction = min(1.0, max(0.1, float(self.recording_warning_fraction)))
        return recording_warning_seconds(self.max_recording_hours, warning_fraction)

    def _format_elapsed(self, elapsed_seconds: float) -> str:
        """Format elapsed seconds for recorder warnings."""
        return format_recording_elapsed(elapsed_seconds)

    def _check_recording_duration_limit(
        self,
        elapsed_seconds: float,
        stop_event: threading.Event,
        warning_issued: bool,
        auto_stop_announced: bool,
    ) -> tuple[bool, bool]:
        """Warn near the cap and auto-stop when the recording limit is reached."""
        from scribe.utils.logging import console

        return _check_recording_duration_limit_impl(
            elapsed_seconds,
            stop_event,
            warning_issued,
            auto_stop_announced,
            max_recording_hours=self.max_recording_hours,
            recording_warning_fraction=self.recording_warning_fraction,
            console=console,
            logger=logger,
        )

    @staticmethod
    def _format_recording_status(
        elapsed_seconds: float,
        command: str = "",
        *,
        include_prompt: bool,
    ) -> str:
        """Build one complete status line so timer redraws preserve typed input."""
        return _format_recording_status_impl(
            elapsed_seconds,
            command,
            include_prompt=include_prompt,
        )

    def _write_recording_status(self, elapsed_seconds: float, *, include_prompt: bool) -> None:
        """Redraw the complete recording status without splitting timer and input."""
        _write_recording_status_impl(
            elapsed_seconds,
            include_prompt=include_prompt,
            terminal_input_lock=self._terminal_input_lock,
            stop_input_buffer=self._stop_input_buffer,
        )

    def _clear_recording_status(self) -> None:
        """Clear the complete timer and command line before normal output."""
        _clear_recording_status_impl(terminal_input_lock=self._terminal_input_lock)

    def _wait_for_stop_with_input(
        self, client: Any, stop_event: threading.Event
    ) -> RecordingStopResult:
        """Wait for user to stop recording, with automatic reconnect and deadman timer."""
        from scribe.utils.logging import console

        return _wait_for_stop_with_input_impl(
            client,
            stop_event,
            reconnect_fn=self._reconnect_client,
            check_duration_limit_fn=self._check_recording_duration_limit,
            write_status_fn=lambda elapsed, prompt: self._write_recording_status(
                elapsed, include_prompt=prompt
            ),
            clear_status_fn=self._clear_recording_status,
            console=console,
            logger=logger,
            time_fn=time.time,
            monotonic_fn=time.monotonic,
            sleep_fn=time.sleep,
        )

    def _wait_for_stop_cli(
        self, stop_event: threading.Event, client: Any | None = None
    ) -> str | None:
        """Wait for stop in fallback mode and use WebSocket only when available."""
        from scribe.utils.logging import console

        return _wait_for_stop_cli_impl(
            stop_event,
            client,
            check_duration_limit_fn=self._check_recording_duration_limit,
            write_status_fn=lambda elapsed, prompt: self._write_recording_status(
                elapsed, include_prompt=prompt
            ),
            clear_status_fn=self._clear_recording_status,
            console=console,
            logger=logger,
            time_fn=time.time,
            sleep_fn=time.sleep,
        )

    def _start_stop_listener(self) -> tuple[threading.Event, Callable[[], None]]:
        """Start background thread listening for stop command."""
        from scribe.utils.logging import console

        return _start_stop_listener_impl(
            terminal_input_lock=self._terminal_input_lock,
            stop_input_buffer=self._stop_input_buffer,
            listen_windows_fn=self._listen_windows,
            listen_readline_fn=self._listen_readline,
            console=console,
            logger=logger,
        )

    def _listen_windows(self, ev: threading.Event) -> None:
        """Echo stop input through the coordinated status-line renderer."""
        _listen_windows_impl(
            ev,
            terminal_input_lock=self._terminal_input_lock,
            stop_input_buffer=self._stop_input_buffer,
            sleep_fn=time.sleep,
        )

    def _listen_readline(self, ev: threading.Event) -> None:
        """Fallback listener for explicit typed stop commands."""
        _listen_readline_impl(ev, logger=logger)

    def _get_effective_record_dir(self, client: Any, fallback: str) -> str:
        """Get effective recording directory from OBS."""
        return _get_effective_record_dir_impl(client, fallback, logger=logger)

    def _newest_media_since(self, dir_path: str, since_ts: float) -> tuple[str | None, str | None]:
        """Find newest MP4/MKV file since timestamp."""
        return _newest_media_since_impl(dir_path, since_ts)

    def _wait_until_file_finalized(
        self, path: str, idle_seconds: float = 3.0, max_wait: float = 600.0
    ) -> bool:
        """Wait for file to stop growing."""
        from scribe.utils.logging import console

        return _wait_until_file_finalized_impl(
            path,
            idle_seconds=idle_seconds,
            max_wait=max_wait,
            sleep_fn=time.sleep,
            logger=logger,
            warn_timeout=console.print,
        )

    def _finalize_recording(
        self,
        media_path: str | Path,
        ext: str,
        meeting_name: str,
        start_ts: float,
        *,
        identity: MediaIdentity | None = None,
    ) -> Path:
        """Finalize recording file."""
        from scribe.utils.logging import console

        return _finalize_recording_media_impl(
            media_path,
            ext,
            meeting_name,
            start_ts,
            self.output_folder,
            identity=identity,
            ffmpeg_path_fn=get_ffmpeg_path,
            remux_fn=self._remux_mkv_to_mp4,
            safe_filename_fn=self._safe_filename,
            ensure_writable_fn=self._ensure_dir_writable,
            notify_fn=console.print,
            logger=logger,
        )

    def _safe_filename(self, label: str, ts: float, ext: str = ".mp4") -> str:
        """Generate safe filename with timestamp."""
        return _safe_recording_filename_impl(label, ts, ext)

    def _remux_mkv_to_mp4(self, mkv_path: str, mp4_path: str) -> bool:
        """Remux MKV to MP4 using ffmpeg."""
        return _remux_mkv_to_mp4_impl(
            mkv_path,
            mp4_path,
            ffmpeg_path_fn=get_ffmpeg_path,
            run_fn=subprocess.run,
            logger=logger,
        )

    def _port_listening(self, host: str, port: int, timeout: float = 0.75) -> bool:
        """Check if port is listening."""
        return _port_listening_impl(
            host,
            port,
            timeout=timeout,
            create_connection_fn=socket.create_connection,
        )

    def _ensure_dir_writable(self, path: Path) -> Path:
        """Ensure directory exists and is writable."""
        return _ensure_dir_writable_impl(path)
