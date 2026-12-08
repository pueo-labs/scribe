"""OBS WebSocket discovery, preflight, startup proof, and client helpers."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from scribe.core.obs_lifecycle import is_obs_auth_error
from scribe.core.recording_policy import OBSActiveRecordingError, OBSAuthenticationError
from scribe.exceptions import ProcessError

_socket_error_types: list[type[Exception]] = [ConnectionError, OSError, TimeoutError]
try:
    from websocket import WebSocketException as _WebSocketException

    _socket_error_types.append(_WebSocketException)
except ImportError:  # pragma: no cover
    pass
try:
    from obsws_python.error import OBSSDKError as _OBSSDKError

    _socket_error_types.append(_OBSSDKError)
except ImportError:  # pragma: no cover
    pass

OBS_SOCKET_ERRORS: tuple[type[Exception], ...] = tuple(_socket_error_types)
RECORDING_START_TIMEOUT_SECONDS = 15.0


@dataclass(frozen=True)
class OBSPreflightResult:
    """Read-only OBS WebSocket validation result."""

    status: str
    message: str
    details: tuple[str, ...] = ()
    fix_suggestion: str | None = None
    endpoint: str | None = None
    recording_active: bool | None = None

    @property
    def ok(self) -> bool:
        """Whether Quick Record can use OBS WebSocket."""
        return self.status == "pass"


def candidate_obs_hosts(obs_host: str) -> list[str]:
    """Return deduplicated OBS hosts to try, preserving preferred order."""
    seen: set[str] = set()
    hosts: list[str] = []
    for host in [obs_host, "127.0.0.1", "::1"]:
        if host not in seen:
            seen.add(host)
            hosts.append(host)
    return hosts


def candidate_obs_ports(obs_port: int) -> list[int]:
    """Return deduplicated OBS ports to try."""
    ports = [obs_port]
    if obs_port != 4455:
        ports.append(4455)
    return ports


def obs_port_fix_suggestion(obs_port: int) -> str:
    """Build actionable port-mismatch guidance for OBS WebSocket."""
    return (
        f"Run `scribe init --force` and set OBS port {obs_port}, or set CMD "
        f"`set SCRIBE_OBS_PORT={obs_port}` or PowerShell "
        f"`$env:SCRIBE_OBS_PORT='{obs_port}'`. On a Linux shell, "
        f"`export SCRIBE_OBS_PORT={obs_port}`."
    )


def obs_password_fix_suggestion(*, wrong: bool = False) -> str:
    """Build actionable password guidance for OBS WebSocket."""
    prefix = (
        "OBS rejected the configured password. " if wrong else "OBS requires a WebSocket password. "
    )
    return (
        f"{prefix}In OBS, open Tools > WebSocket Server Settings > Show Connect Info, "
        "copy the Server Password, then run `scribe init --force` or update "
        "[obs].password in your Scribe config file."
    )


def numeric_status_value(status: Any, name: str) -> int | float | None:
    """Read a real numeric OBS status counter without accepting mock-like values."""
    value = getattr(status, name, None)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return value


def _obs_request_error_type(obs_error_mod: Any) -> type[BaseException]:
    """Return the OBS SDK request error class when available."""
    candidate = getattr(obs_error_mod, "OBSSDKRequestError", None)
    if isinstance(candidate, type) and issubclass(candidate, BaseException):
        return candidate
    return RuntimeError


def check_obs_preflight(
    *,
    obs_host: str,
    obs_port: int,
    obs_password: str | None,
    obs_available: bool,
    obs_reqs_mod: Any,
    obs_error_mod: Any,
    hosts: list[str],
    ports: list[int],
    obs_process_running_fn: Callable[[], bool],
    obs_recording_process_running_fn: Callable[[], bool],
    read_obs_websocket_config_fn: Callable[[], Any],
    port_listening_fn: Callable[[str, int, float], bool],
    timeout: float = 0.75,
) -> OBSPreflightResult:
    """Run a fast, read-only OBS WebSocket preflight check."""
    details: list[str] = [
        f"configured host={obs_host}",
        f"configured port={obs_port}",
        f"password={'set' if obs_password else 'not set'}",
    ]

    obs_running = obs_process_running_fn()
    details.append(f"obs process={'running' if obs_running else 'not detected'}")
    recording_mux_running = obs_recording_process_running_fn()
    details.append(f"recording mux={'running' if recording_mux_running else 'not detected'}")
    obs_config = read_obs_websocket_config_fn()
    if obs_config.path is not None:
        details.append(f"obs config={obs_config.path}")
    if obs_config.error:
        details.append(f"obs config status={obs_config.error}")
    if obs_config.server_enabled is not None:
        details.append(f"obs websocket enabled={obs_config.server_enabled}")
    if obs_config.server_port is not None:
        details.append(f"obs websocket port={obs_config.server_port}")
    if obs_config.auth_required is not None:
        details.append(f"obs websocket auth required={obs_config.auth_required}")

    if obs_config.exists and not obs_config.error and obs_config.server_enabled is False:
        return OBSPreflightResult(
            status="fail",
            message="OBS WebSocket server is disabled",
            details=tuple(details),
            fix_suggestion=(
                "Open OBS, enable Tools > WebSocket Server Settings, then rerun "
                "`scribe rec --check`."
            ),
        )

    if (
        obs_config.exists
        and not obs_config.error
        and obs_config.server_port is not None
        and obs_config.server_port != obs_port
    ):
        return OBSPreflightResult(
            status="fail",
            message="OBS WebSocket port mismatch",
            details=tuple(details),
            fix_suggestion=obs_port_fix_suggestion(obs_config.server_port),
        )

    if obs_config.exists and not obs_config.error and obs_config.auth_required and not obs_password:
        return OBSPreflightResult(
            status="fail",
            message="OBS WebSocket requires a password",
            details=tuple(details),
            fix_suggestion=obs_password_fix_suggestion(),
        )

    if not obs_available:
        return OBSPreflightResult(
            status="fail",
            message="obsws_python is not installed",
            details=tuple(details),
            fix_suggestion="Install Scribe with OBS WebSocket support and rerun this check.",
        )

    req_error_cls = _obs_request_error_type(obs_error_mod)
    any_listening = False
    for host in hosts:
        for port in ports:
            endpoint = f"{host}:{port}"
            if not port_listening_fn(host, port, timeout):
                details.append(f"{endpoint}: tcp closed")
                continue

            any_listening = True
            details.append(f"{endpoint}: tcp open")
            client = None
            try:
                client = obs_reqs_mod.ReqClient(
                    host=host,
                    port=port,
                    password=obs_password,
                    timeout=max(1.0, timeout),
                )
                status = client.get_record_status()
                active = bool(getattr(status, "output_active", False))
                details.append(f"{endpoint}: get_record_status ok")
                return OBSPreflightResult(
                    status="pass",
                    message=(
                        "OBS WebSocket is ready; recording is active"
                        if active
                        else "OBS WebSocket is ready; recording is inactive"
                    ),
                    details=tuple(details),
                    endpoint=endpoint,
                    recording_active=active,
                )
            except ValueError as exc:
                details.append(f"{endpoint}: invalid host for WebSocket client ({exc})")
            except req_error_cls as exc:
                details.append(f"{endpoint}: OBS request failed ({exc})")
                if isinstance(exc, Exception) and is_obs_auth_error(exc):
                    return OBSPreflightResult(
                        status="fail",
                        message="OBS WebSocket authentication failed",
                        details=tuple(details),
                        fix_suggestion=obs_password_fix_suggestion(wrong=True),
                        endpoint=endpoint,
                    )
            except Exception as exc:
                details.append(f"{endpoint}: WebSocket status request failed ({exc})")
                if is_obs_auth_error(exc):
                    return OBSPreflightResult(
                        status="fail",
                        message="OBS WebSocket authentication failed",
                        details=tuple(details),
                        fix_suggestion=obs_password_fix_suggestion(wrong=True),
                        endpoint=endpoint,
                    )
            finally:
                if client is not None:
                    with suppress(Exception):
                        client.disconnect()

    if not any_listening:
        if recording_mux_running:
            return OBSPreflightResult(
                status="fail",
                message="OBS appears to be recording, but WebSocket is not reachable",
                details=tuple(details),
                fix_suggestion=(
                    "Do not restart OBS during this recording. Finish the recording "
                    "manually, then run `scribe rec --check` before the next one."
                ),
            )
        return OBSPreflightResult(
            status="fail",
            message="OBS WebSocket port is not listening",
            details=tuple(details),
            fix_suggestion=(
                "Open OBS, enable Tools > WebSocket Server Settings, then rerun "
                "`scribe rec --check`. If OBS uses a different port, run "
                "`scribe init --force` and set that port."
            ),
        )

    return OBSPreflightResult(
        status="fail",
        message="OBS WebSocket port is open, but the status request failed",
        details=tuple(details),
        fix_suggestion=(
            "Check OBS WebSocket authentication and wait until OBS startup is complete, "
            "then rerun `scribe rec --check`."
        ),
        endpoint=None,
    )


def try_connect_to_running_obs(
    *,
    hosts: list[str],
    ports: list[int],
    obs_password: str | None,
    obs_reqs_mod: Any,
    obs_error_mod: Any,
    port_listening_fn: Callable[[str, int, float], bool],
    sleep_fn: Callable[[float], None] = time.sleep,
    logger: logging.Logger,
) -> Any | None:
    """Attempt to connect to an already-running OBS instance."""
    req_error_cls = _obs_request_error_type(obs_error_mod)
    for host in hosts:
        for port in ports:
            is_listening = port_listening_fn(host, port, 0.3)
            logger.debug(f"Port check {host}:{port} = {is_listening}")
            if not is_listening:
                continue
            client = None
            try:
                client = obs_reqs_mod.ReqClient(
                    host=host, port=port, password=obs_password, timeout=3.0
                )
                for retry in range(5):
                    try:
                        client.get_record_status()
                        logger.info(f"Connected to OBS at ws://{host}:{port}")
                        return client
                    except req_error_cls as exc:
                        if "not ready" in str(exc).lower():
                            logger.debug(f"OBS not ready yet, retry {retry + 1}/5")
                            sleep_fn(0.5)
                            continue
                        raise
                logger.debug(f"OBS at {host}:{port} not ready after retries")
                if client is not None:
                    with suppress(Exception):
                        client.disconnect()
            except ValueError as exc:
                if "hostname is invalid" in str(exc).lower() or "invalid" in str(exc).lower():
                    logger.debug(f"Hostname validation failed for {host}:{port}")
                else:
                    logger.debug(f"ValueError during connection to {host}:{port}")
                if client is not None:
                    with suppress(Exception):
                        client.disconnect()
            except req_error_cls as exc:
                if isinstance(exc, Exception) and is_obs_auth_error(exc):
                    logger.debug(
                        f"OBS authentication failed at {host}:{port} - "
                        "check SCRIBE_OBS_PASSWORD or [obs].password"
                    )
                    if client is not None:
                        with suppress(Exception):
                            client.disconnect()
                    raise OBSAuthenticationError(obs_password_fix_suggestion(wrong=True)) from exc
                logger.debug(f"OBS SDK error at {host}:{port}: {exc}")
                if client is not None:
                    with suppress(Exception):
                        client.disconnect()
            except Exception as exc:
                if is_obs_auth_error(exc):
                    if client is not None:
                        with suppress(Exception):
                            client.disconnect()
                    raise OBSAuthenticationError(obs_password_fix_suggestion(wrong=True)) from exc
                logger.debug(f"Connection to {host}:{port} failed: {exc}")
                if client is not None:
                    with suppress(Exception):
                        client.disconnect()
    return None


def wait_for_obs_startup(
    *,
    hosts: list[str],
    ports: list[int],
    max_wait_seconds: int,
    obs_password: str | None,
    obs_reqs_mod: Any,
    obs_error_mod: Any,
    port_listening_fn: Callable[[str, int, float], bool],
    sleep_fn: Callable[[float], None] = time.sleep,
    logger: logging.Logger,
) -> Any | None:
    """Wait for a launched OBS instance to open WebSocket and become ready."""
    req_error_cls = _obs_request_error_type(obs_error_mod)
    sleep_fn(1.0)

    for attempt in range(int(max_wait_seconds * 2)):
        for host in hosts:
            for port in ports:
                if not port_listening_fn(host, port, 0.2):
                    continue
                client = None
                try:
                    client = obs_reqs_mod.ReqClient(
                        host=host, port=port, password=obs_password, timeout=3.0
                    )
                    try:
                        client.get_record_status()
                        logger.info(f"Connected to OBS at ws://{host}:{port}")
                        return client
                    except req_error_cls as exc:
                        if "not ready" in str(exc).lower():
                            logger.debug(f"OBS not ready yet (attempt {attempt + 1})")
                            if client is not None:
                                with suppress(Exception):
                                    client.disconnect()
                            break
                        raise
                except ValueError as exc:
                    if "hostname is invalid" in str(exc).lower() or "invalid" in str(exc).lower():
                        logger.debug(f"Hostname validation failed for {host}:{port}")
                    if client is not None:
                        with suppress(Exception):
                            client.disconnect()
                except req_error_cls as exc:
                    if isinstance(exc, Exception) and is_obs_auth_error(exc):
                        if client is not None:
                            with suppress(Exception):
                                client.disconnect()
                        raise OBSAuthenticationError(
                            obs_password_fix_suggestion(wrong=True)
                        ) from exc
                    logger.debug(f"OBS SDK error during startup at {host}:{port}: {exc}")
                    if client is not None:
                        with suppress(Exception):
                            client.disconnect()
                except Exception as exc:
                    if is_obs_auth_error(exc):
                        if client is not None:
                            with suppress(Exception):
                                client.disconnect()
                        raise OBSAuthenticationError(
                            obs_password_fix_suggestion(wrong=True)
                        ) from exc
                    logger.debug(f"Connection to {host}:{port} failed: {exc}")
                    if client is not None:
                        with suppress(Exception):
                            client.disconnect()
        sleep_fn(0.5)
    return None


def reconnect_obs_client(
    *,
    obs_host: str,
    obs_port: int,
    obs_password: str | None,
    obs_reqs_mod: Any,
    port_listening_fn: Callable[[str, int, float], bool],
    logger: logging.Logger,
) -> Any | None:
    """Try to re-establish a dropped WebSocket connection to OBS."""
    for host in [obs_host, "127.0.0.1"]:
        for port in [obs_port]:
            if not port_listening_fn(host, port, 0.5):
                continue
            new_client = None
            try:
                new_client = obs_reqs_mod.ReqClient(
                    host=host,
                    port=port,
                    password=obs_password,
                    timeout=3.0,
                )
                new_client.get_record_status()
                logger.info(f"Reconnected to OBS at ws://{host}:{port}")
                return new_client
            except Exception as exc:
                if new_client is not None:
                    with suppress(Exception):
                        new_client.disconnect()
                if is_obs_auth_error(exc):
                    raise OBSAuthenticationError(
                        f"OBS WebSocket authentication failed during reconnect: {exc}"
                    ) from exc
                logger.debug("OBS reconnect attempt failed at ws://%s:%s: %s", host, port, exc)
    return None


def set_record_dir_if_possible(
    client: Any,
    out_dir: str,
    *,
    obs_error_mod: Any,
    console: Any,
    logger: logging.Logger,
) -> bool:
    """Set OBS recording directory when idle, warning if OBS rejects the update."""
    req_error_cls = _obs_request_error_type(obs_error_mod)
    normalized_out_dir = out_dir.replace("\\", "/")
    try:
        status = client.get_record_status()
        if getattr(status, "output_active", False):
            logger.warning("Recording already active, skipping directory set")
            return False

        try:
            cur = client.get_record_directory()
            cur_dir = getattr(cur, "record_directory", None) or ""
        except Exception:
            cur_dir = ""

        if cur_dir and os.path.normcase(cur_dir) == os.path.normcase(normalized_out_dir):
            logger.debug("Record directory already set")
            return True

        client.set_record_directory(normalized_out_dir)
        logger.info(f"Recording directory set to: {normalized_out_dir}")
        return True
    except req_error_cls as exc:
        logger.warning(f"SetRecordDirectory rejected: {exc}")
        console.print("[yellow]Could not set recording folder - OBS may record elsewhere[/yellow]")
        return False
    except OBS_SOCKET_ERRORS as exc:
        logger.warning(f"Could not set record directory: {exc}")
        console.print("[yellow]Could not set recording folder - OBS may record elsewhere[/yellow]")
        return False


def get_effective_record_dir(
    client: Any,
    fallback: str,
    *,
    logger: logging.Logger,
) -> str:
    """Query OBS for its active recording directory, falling back to ``fallback``."""
    try:
        cur = client.get_record_directory()
        directory = getattr(cur, "record_directory", None) or ""
        if directory:
            return os.path.abspath(directory)
    except Exception as exc:
        logger.warning(f"Could not query OBS recording directory: {exc}")
    logger.warning(f"Using fallback recording directory: {fallback}")
    return os.path.abspath(fallback)


def start_recording_if_needed(
    client: Any,
    *,
    timeout: float = RECORDING_START_TIMEOUT_SECONDS,
    console: Any,
    logger: logging.Logger,
    monotonic_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Start a fresh recording and require advancing OBS output counters."""
    status = client.get_record_status()
    if getattr(status, "output_active", False):
        raise OBSActiveRecordingError(
            "OBS is already recording. Scribe left that recording untouched "
            "to protect the captured media. Stop it manually only when the "
            "meeting is finished, then start a new Scribe session."
        )

    console.print("[cyan]Starting recording...[/cyan]")
    logger.info("Starting recording...")
    try:
        client.start_record()
    except Exception as exc:
        err_str = str(exc).lower()
        if "already" in err_str:
            raise OBSActiveRecordingError(
                "OBS became active before Scribe could start its recording. "
                "Scribe left that recording untouched."
            ) from exc
        raise ProcessError(
            f"OBS refused to start recording: {exc}. "
            "Check OBS Settings -> Output for valid recording path and codec."
        ) from exc

    deadline = monotonic_fn() + max(0.0, timeout)
    previous_bytes: int | float | None = None
    previous_duration: int | float | None = None
    active_seen = False
    while monotonic_fn() < deadline:
        sleep_fn(0.2)
        try:
            status = client.get_record_status()
        except OBS_SOCKET_ERRORS:
            continue
        if not getattr(status, "output_active", False):
            continue

        active_seen = True
        output_bytes = numeric_status_value(status, "output_bytes")
        output_duration = numeric_status_value(status, "output_duration")
        bytes_advanced = (
            output_bytes is not None
            and previous_bytes is not None
            and output_bytes > previous_bytes
        )
        duration_advanced = (
            output_duration is not None
            and previous_duration is not None
            and output_duration > previous_duration
        )
        if bytes_advanced or duration_advanced:
            console.print("[green]Recording confirmed: OBS output is advancing[/green]")
            logger.info(
                "Recording output confirmed (bytes=%s, duration=%s)",
                output_bytes,
                output_duration,
            )
            return
        if output_bytes is not None:
            previous_bytes = output_bytes
        if output_duration is not None:
            previous_duration = output_duration

    if active_seen:
        raise ProcessError(
            "OBS entered recording mode, but its byte and duration counters did not "
            "advance. Scribe did not stop OBS because media may still be writing. "
            "Check the OBS status bar and recording folder immediately."
        )
    raise ProcessError(f"Recording failed to start within {timeout:.0f} seconds")
