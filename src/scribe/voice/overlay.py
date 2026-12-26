"""Terminal overlay for the Omarchy voice owner.

The panel polls the resident service. It does not open the microphone or load
a model. Rich is the guaranteed surface because Foot is Omarchy's default
terminal. A separate GTK or Quickshell window is not part of this path.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from typing import Any

from rich.align import Align
from rich.console import Console, Group
from rich.panel import Panel
from rich.text import Text

_LOCAL_KEYS = {
    "d": "DICTATE",
    "x": "CANCEL",
    "y": "COPY",
    "a": "READ",
}


def render_overlay(snapshot: Mapping[str, Any]) -> Panel:
    """Build the voice panel for one status snapshot."""
    state = str(snapshot.get("state") or "unknown")
    recording = bool(snapshot.get("recording")) or state == "recording"
    status = str(snapshot.get("status") or state)
    transcript = str(snapshot.get("transcript") or "").strip()
    error = snapshot.get("error")
    if recording:
        banner = Text(" MICROPHONE ON ", style="bold white on red")
        border = "red"
    elif state == "transcribing":
        banner = Text(" PROCESSING. Microphone is off. ", style="bold black on yellow")
        border = "yellow"
    elif state == "speaking":
        banner = Text(" READING ALOUD. Microphone is off. ", style="bold white on blue")
        border = "blue"
    elif state == "error":
        banner = Text(" ERROR. Microphone is off. ", style="bold white on red")
        border = "red"
    elif state == "offline":
        banner = Text(" OFFLINE. Resident voice is not running. ", style="bold black on yellow")
        border = "yellow"
    else:
        banner = Text(" microphone off ", style="bold white on green")
        border = "green"

    preview = transcript if transcript else "(no transcript yet)"
    if len(preview) > 500:
        preview = preview[:497] + "..."
    rows: list[Any] = [
        Align.center(banner),
        Text(""),
        Text(status, style="bold"),
        Text(preview),
    ]
    if error:
        rows.append(Text(str(error), style="red"))
    rows.extend(
        [
            Text(""),
            Text("Compositor chords, if installed and still free:"),
            Text("  Super+Alt+D dictate    Super+Alt+Shift+D cancel"),
            Text("  Super+Alt+Y copy       Super+Alt+I insert"),
            Text("  Super+Alt+A read       Super+Alt+O this overlay"),
            Text("This window: d dictate, x cancel, y copy, a read, q close"),
            Text(
                "Experimental local voice. This panel is not a hardware validation.",
                style="dim",
            ),
        ]
    )
    return Panel(Group(*rows), title="Scribe voice", border_style=border, padding=(1, 2))


def overlay_plain_text(snapshot: Mapping[str, Any], *, width: int = 78) -> str:
    """Render one panel through Rich and return the plain terminal text."""
    console = Console(width=width, record=True, force_terminal=True, color_system=None)
    console.print(render_overlay(snapshot))
    return console.export_text()


def run_overlay(
    console: Console,
    fetch_status: Callable[[], Mapping[str, Any]],
    send_command: Callable[[str], object],
    *,
    once: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    read_key: Callable[[], str | None] | None = None,
) -> int:
    """Refresh the overlay until the user closes it. ``once`` prints a single frame."""

    def frame() -> Panel:
        try:
            snapshot = fetch_status()
        except Exception as error:
            snapshot = {
                "state": "offline",
                "status": f"Resident voice is not running ({error})",
                "recording": False,
                "transcript": "",
                "error": str(error),
            }
        return render_overlay(snapshot)

    if once or not console.is_terminal:
        console.print(frame())
        if not once and not console.is_terminal:
            console.print(
                "[dim]Overlay input needs a terminal. Compositor chords still work.[/dim]"
            )
        return 0

    from contextlib import nullcontext, suppress

    from rich.live import Live

    def _posix_cbreak() -> Any:
        import sys

        if sys.platform == "win32" or read_key is not None or not sys.stdin.isatty():
            return nullcontext()
        try:
            import termios
            import tty
        except ImportError:
            return nullcontext()

        class _CbreakGuard:
            def __init__(self) -> None:
                self._fd: int | None = None
                self._saved: list[Any] | None = None

            def __enter__(self) -> None:
                try:
                    self._fd = sys.stdin.fileno()
                    self._saved = termios.tcgetattr(self._fd)
                    tty.setcbreak(self._fd)
                except (OSError, ValueError, termios.error):
                    self._fd = None
                    self._saved = None

            def __exit__(self, *_exc: object) -> None:
                if self._fd is not None and self._saved is not None:
                    with suppress(OSError, termios.error):
                        termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)

        return _CbreakGuard()

    key_reader = read_key or _read_key
    last_command_error: str | None = None

    def frame_with_error() -> Panel:
        try:
            snapshot: dict[str, Any] = dict(fetch_status())
        except Exception as error:
            snapshot = {
                "state": "offline",
                "status": f"Resident voice is not running ({error})",
                "recording": False,
                "transcript": "",
                "error": str(error),
            }
        if last_command_error and not snapshot.get("error"):
            snapshot["error"] = f"Voice command failed: {last_command_error}"
        return render_overlay(snapshot)

    try:
        with (
            _posix_cbreak(),
            Live(frame_with_error(), console=console, screen=True, refresh_per_second=4) as live,
        ):
            while True:
                sleep(0.25)
                key = key_reader()
                if key == "q":
                    return 0
                command = _LOCAL_KEYS.get(key or "")
                if command is not None:
                    try:
                        send_command(command)
                        last_command_error = None
                    except Exception as error:
                        last_command_error = str(error)
                        console.print(f"[red]Voice command failed:[/red] {error}")
                live.update(frame_with_error())
    except KeyboardInterrupt:
        return 0


def _read_key() -> str | None:
    """Return one lowercase key when stdin has one waiting, else None."""
    import sys

    if not sys.stdin.isatty():
        return None
    if sys.platform == "win32":
        import msvcrt

        if not msvcrt.kbhit():
            return None
        value = msvcrt.getwch()
        return value.lower() if value else None
    else:
        import select

        readable, _writable, _errors = select.select([sys.stdin], [], [], 0)
        if not readable:
            return None
        # Different waiting characters are a paste or an escape sequence, not a key. One
        # character several times is a key that was pressed again or held.
        value = os.read(sys.stdin.fileno(), 4096).decode("utf-8", "replace")
        return value[0].lower() if len(set(value)) == 1 else None
