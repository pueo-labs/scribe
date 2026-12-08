"""OBS process probing, launch, crash-sentinel cleanup, and stop-input listeners."""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol, cast

STOP_COMMANDS: frozenset[str] = frozenset({"stop", "s", "q", "quit", "exit"})
SUBPROCESS_PROBE_ERRORS = (OSError, subprocess.SubprocessError)


class WindowsConsoleInput(Protocol):
    """Minimal subset of Windows msvcrt used by the stop listener."""

    def kbhit(self) -> bool: ...

    def getwch(self) -> str: ...


def is_obs_auth_error(error: Exception | str) -> bool:
    """Return True when OBS WebSocket rejected authentication."""
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "auth",
            "password",
            "failed to identify",
            "identify client",
        )
    )


def obs_process_running(
    *,
    is_windows_fn: Callable[[], bool],
    run_fn: Callable[..., Any] = subprocess.run,
) -> bool:
    """Check whether an OBS Studio process is currently running (exact name match)."""
    try:
        if is_windows_fn():
            for exe in ("obs64.exe", "obs32.exe"):
                result = run_fn(
                    ["tasklist", "/FI", f"IMAGENAME eq {exe}", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                if exe in result.stdout.lower():
                    return True
            return False

        # Exact name match only. A substring match would treat unrelated
        # processes as OBS and trigger unsafe recovery decisions.
        for name in ("obs", "OBS"):
            result = run_fn(
                ["pgrep", "-x", name],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return True
        return False
    except SUBPROCESS_PROBE_ERRORS:
        return False


def obs_recording_process_running(
    *,
    is_windows_fn: Callable[[], bool],
    run_fn: Callable[..., Any] = subprocess.run,
) -> bool:
    """Check whether OBS has an active recording mux process."""
    mux_process = "obs-ffmpeg-mux.exe"
    try:
        if is_windows_fn():
            result = run_fn(
                ["tasklist", "/FI", f"IMAGENAME eq {mux_process}", "/NH"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return mux_process in result.stdout.lower()

        result = run_fn(
            ["pgrep", "-x", "obs-ffmpeg-mux"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return bool(result.returncode == 0)
    except SUBPROCESS_PROBE_ERRORS:
        return False


def obs_config_dir(
    *,
    is_windows_fn: Callable[[], bool],
    is_macos_fn: Callable[[], bool],
) -> Path | None:
    """Return OBS Studio's per-user config directory for the active platform."""
    if is_windows_fn():
        appdata = os.environ.get("APPDATA", "")
        return Path(appdata) / "obs-studio" if appdata else None
    if is_macos_fn():
        return Path.home() / "Library" / "Application Support" / "obs-studio"
    from scribe.paths import config_home

    return config_home() / "obs-studio"


def clean_obs_crash_sentinel(
    config_dir: Path | None,
    *,
    logger: logging.Logger,
) -> None:
    """Remove OBS LastCrash / SafeMode markers from global.ini before launch."""
    try:
        if config_dir is None:
            return
        sentinel = config_dir / "global.ini"
        if not sentinel.exists():
            return

        lines = sentinel.read_text(encoding="utf-8", errors="replace").splitlines()
        cleaned = []
        for line in lines:
            stripped = line.strip().lower()
            if stripped.startswith("lastcrash") or stripped.startswith("safemode"):
                logger.debug(f"Removing OBS crash sentinel line: {line.strip()}")
                continue
            cleaned.append(line)
        sentinel.write_text("\n".join(cleaned) + "\n", encoding="utf-8")
        logger.debug("Cleaned OBS crash sentinel")
    except OSError as exc:
        logger.debug(f"Could not clean OBS crash sentinel: {exc}")


def launch_obs(
    obs_exe: Path,
    *,
    start_recording: bool = False,
    allow_multi: bool = False,
    is_macos_fn: Callable[[], bool],
    is_windows_fn: Callable[[], bool],
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> None:
    """Launch OBS for the active platform with defensive startup flags."""
    flags = ["--disable-shutdown-check"]
    if allow_multi:
        flags.append("--multi")
    if start_recording:
        flags.append("--startrecording")

    if is_macos_fn():
        bundle = next((p for p in obs_exe.parents if p.suffix == ".app"), None)
        app_ref = str(bundle) if bundle is not None else "OBS"
        open_args = ["open"]
        if allow_multi:
            open_args.append("-n")
        popen_fn(
            [*open_args, "-a", app_ref, "--args", *flags],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return

    if is_windows_fn():
        flags.insert(0, "--minimize-to-tray")
        popen_fn(
            [str(obs_exe), *flags],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=str(obs_exe.parent),
        )
        return

    popen_fn(
        [str(obs_exe), *flags],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def port_listening(
    host: str,
    port: int,
    timeout: float = 0.75,
    *,
    create_connection_fn: Callable[..., Any] = socket.create_connection,
) -> bool:
    """Return True if a TCP listener accepts a connection on host:port."""
    try:
        with create_connection_fn((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def listen_windows(
    ev: threading.Event,
    *,
    terminal_input_lock: threading.Lock,
    stop_input_buffer: list[str],
    msvcrt_module: WindowsConsoleInput | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Echo typed stop commands on Windows via msvcrt without corrupting status lines."""
    msvcrt = (
        msvcrt_module
        if msvcrt_module is not None
        else cast(WindowsConsoleInput, import_module("msvcrt"))
    )

    while not ev.is_set():
        if msvcrt.kbhit():
            char = msvcrt.getwch()
            if char == "\x03":
                ev.set()
                break
            should_stop = False
            with terminal_input_lock:
                if char in {"\r", "\n"}:
                    command = "".join(stop_input_buffer).strip().lower()
                    if command in STOP_COMMANDS:
                        sys.stdout.write("\n")
                        should_stop = True
                    else:
                        visible_length = len(stop_input_buffer)
                        stop_input_buffer.clear()
                        sys.stdout.write("\b \b" * visible_length)
                elif char in {"\b", "\x7f"}:
                    if stop_input_buffer:
                        stop_input_buffer.pop()
                        sys.stdout.write("\b \b")
                elif char.isprintable() and len(stop_input_buffer) < 8:
                    stop_input_buffer.append(char)
                    sys.stdout.write(char)
                sys.stdout.flush()
            if should_stop:
                ev.set()
                break
        else:
            sleep_fn(0.1)


def listen_readline(
    ev: threading.Event,
    *,
    logger: logging.Logger,
) -> None:
    """Fallback line-oriented stop listener for POSIX or redirected consoles."""
    try:
        while not ev.is_set():
            try:
                line = sys.stdin.readline()
                if not line:
                    break
                if line.strip().lower() in STOP_COMMANDS:
                    ev.set()
                    break
            except (OSError, EOFError) as exc:
                logger.debug(f"Error reading input: {exc}")
                break
    except OSError as exc:
        logger.debug(f"Stop listener error: {exc}")


def start_stop_listener(
    *,
    terminal_input_lock: threading.Lock,
    stop_input_buffer: list[str],
    listen_windows_fn: Callable[[threading.Event], None],
    listen_readline_fn: Callable[[threading.Event], None],
    console: Any,
    logger: logging.Logger,
) -> tuple[threading.Event, Callable[[], None]]:
    """Start background stop-command thread and install a restorable SIGINT handler."""
    ev = threading.Event()
    with terminal_input_lock:
        stop_input_buffer.clear()

    original_sigint = signal.getsignal(signal.SIGINT)
    restored = False

    def _restore() -> None:
        nonlocal restored
        if not restored:
            with suppress(ValueError, OSError):
                signal.signal(signal.SIGINT, original_sigint)
            restored = True

    def _sigint_handler(_signum: int, _frame: Any) -> None:
        # Keep the signal handler async-signal-safe (never call Rich/stdout I/O here).
        ev.set()
        _restore()

    try:
        signal.signal(signal.SIGINT, _sigint_handler)
    except ValueError:
        logger.debug("Cannot install SIGINT handler (not main thread)")

    def _listen() -> None:
        if not sys.stdin or not sys.stdin.isatty():
            logger.debug("stdin not available for stop listener (Ctrl-C still works)")
            return

        if sys.platform == "win32":
            try:
                listen_windows_fn(ev)
            except OSError as exc:
                logger.debug(f"Windows input error: {exc}")
                listen_readline_fn(ev)
        else:
            listen_readline_fn(ev)

    thread = threading.Thread(target=_listen, daemon=True)
    thread.start()
    return ev, _restore
