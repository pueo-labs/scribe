"""Capture sanitized README previews from real Scribe CLI output."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from rich.ansi import AnsiDecoder
from rich.console import Console
from rich.terminal_theme import TerminalTheme

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_PATH = REPOSITORY_ROOT / "docs" / "assets" / "cli-recording-preview.png"
HELP_PREVIEW_PATH = REPOSITORY_ROOT / "docs" / "assets" / "cli-help-preview.png"

_TERMINAL_THEME = TerminalTheme(
    background=(10, 14, 26),
    foreground=(226, 232, 240),
    normal=[
        (15, 23, 42),
        (248, 113, 113),
        (74, 222, 128),
        (250, 204, 21),
        (96, 165, 250),
        (192, 132, 252),
        (34, 211, 238),
        (226, 232, 240),
    ],
    bright=[
        (100, 116, 139),
        (252, 165, 165),
        (134, 239, 172),
        (253, 224, 71),
        (147, 197, 253),
        (216, 180, 254),
        (103, 232, 249),
        (248, 250, 252),
    ],
)

_HTML_TEMPLATE = """\
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  html, body {{ margin: 0; width: 100%; min-height: 100%; background: #070b16; }}
  body {{ box-sizing: border-box; padding: 24px; display: flex; justify-content: center; align-items: flex-start; }}
  .terminal {{
    width: 852px;
    overflow: hidden;
    border: 1px solid #26324a;
    border-radius: 14px;
    background: #0a0e1a;
    box-shadow: 0 22px 60px rgba(0, 0, 0, .45);
  }}
  .titlebar {{
    height: 40px;
    display: flex;
    align-items: center;
    border-bottom: 1px solid #26324a;
    background: #111827;
  }}
  .dots {{ display: flex; gap: 8px; padding-left: 16px; }}
  .dot {{ width: 11px; height: 11px; border-radius: 50%; }}
  .red {{ background: #fb7185; }}
  .yellow {{ background: #fbbf24; }}
  .green {{ background: #4ade80; }}
  .title {{
    flex: 1;
    padding-right: 75px;
    color: #94a3b8;
    font: 12px "Cascadia Mono", Consolas, monospace;
    text-align: center;
  }}
  pre {{
    box-sizing: border-box;
    margin: 0;
    padding: 22px 28px 24px;
    color: #e2e8f0;
    background: #0a0e1a;
    font: 15px/1.35 "Cascadia Mono", Consolas, monospace;
    white-space: pre-wrap;
  }}
</style>
</head>
<body>
  <div class="terminal">
    <div class="titlebar">
      <div class="dots">
        <span class="dot red"></span>
        <span class="dot yellow"></span>
        <span class="dot green"></span>
      </div>
      <div class="title">__WINDOW_TITLE__</div>
    </div>
    <pre>{code}</pre>
  </div>
</body>
</html>
"""


def _edge_path() -> Path:
    candidates = (
        Path(os.environ.get("PROGRAMFILES(X86)", ""))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("PROGRAMFILES", ""))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError("Microsoft Edge is required to render the CLI preview on Windows")


def _assert_no_private_fragments(output: str, temp_root: Path) -> None:
    private_fragments = {
        "home directory": str(Path.home()),
        "account name": os.environ.get("USERNAME", ""),
        "cloud-folder name": "OneDrive",
        "temporary directory": str(temp_root),
    }
    leaked = [
        label for label, fragment in private_fragments.items() if fragment and fragment in output
    ]
    if leaked:
        labels = ", ".join(leaked)
        raise RuntimeError(f"Captured CLI output contains private fragments: {labels}")


def _capture_recording_prompt(temp_root: Path) -> str:
    output_folder = temp_root / "recordings"
    log_folder = temp_root / "logs"
    environment = os.environ.copy()
    environment.update(
        {
            "FORCE_COLOR": "1",
            "COLUMNS": "82",
            "PYTHONIOENCODING": "utf-8",
            "SCRIBE_ANIMATIONS": "off",
            "SCRIBE_COLOR": "always",
            "SCRIBE_ASSUME_CONSENT": "1",
            "SCRIBE_OUTPUT_FOLDER": str(output_folder),
            "SCRIBE_LOG_FOLDER": str(log_folder),
            "SCRIBE_DEFAULT_MODEL": "large-v3",
            "SCRIBE_DEFAULT_LANGUAGE": "auto",
            "SCRIBE_MAX_RECORDING_HOURS": "9.0",
        }
    )

    result = subprocess.run(
        [sys.executable, "-m", "scribe", "record"],
        cwd=REPOSITORY_ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    raw_path = str(output_folder.resolve())
    output = result.stdout.replace(raw_path, "./recordings")
    prompt_position = output.find("Meeting name")
    if prompt_position < 0:
        raise RuntimeError("Recording prompt was missing from captured CLI output")

    prompt_line_end = output.find("\n", prompt_position)
    if prompt_line_end >= 0:
        output = output[:prompt_line_end]

    # Re-center the table title over the sanitized table width when the temp path
    # was wider than "./recordings".
    lines = output.rstrip().splitlines()
    if lines and lines[0].strip() == "Recording Settings":
        table_lines = [
            line.rstrip()
            for line in lines[1:]
            if line.strip() and not line.startswith(("Press ", "Meeting "))
        ]
        if table_lines:
            table_width = max(len(line) for line in table_lines)
            lines[0] = "Recording Settings".center(table_width)
    output = "\n".join(lines)

    _assert_no_private_fragments(output, temp_root)
    return output.rstrip()


def _capture_help_overview(temp_root: Path) -> str:
    environment = os.environ.copy()
    environment.update(
        {
            "FORCE_COLOR": "1",
            "COLUMNS": "82",
            "PYTHONIOENCODING": "utf-8",
            "SCRIBE_ANIMATIONS": "off",
            "SCRIBE_COLOR": "always",
        }
    )
    result = subprocess.run(
        [sys.executable, "-m", "scribe", "--help"],
        cwd=REPOSITORY_ROOT,
        env=environment,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )
    output = result.stdout
    if "Start here:" not in output:
        raise RuntimeError("CLI help overview was missing expected content")
    _assert_no_private_fragments(output, temp_root)
    return output.rstrip()


def _render_html(output: str, *, title: str) -> str:
    decoder = AnsiDecoder()
    console = Console(
        file=io.StringIO(),
        record=True,
        width=82,
        color_system="truecolor",
        force_terminal=True,
        legacy_windows=False,
    )
    for line in decoder.decode(output):
        console.print(line)
    template = _HTML_TEMPLATE.replace("__WINDOW_TITLE__", title)
    return console.export_html(
        theme=_TERMINAL_THEME,
        inline_styles=True,
        code_format=template,
    )


def _render_png(
    output: str,
    *,
    title: str,
    destination: Path,
    window_size: str,
    temp_root: Path,
) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    html_path = temp_root / f"{destination.stem}.html"
    html_path.write_text(_render_html(output, title=title), encoding="utf-8")

    subprocess.run(  # noqa: S603 - executes the resolved, bundled Edge binary only
        [
            str(_edge_path()),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={window_size}",
            f"--screenshot={destination}",
            html_path.as_uri(),
        ],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )

    image = destination.read_bytes()
    if not image.startswith(b"\x89PNG\r\n\x1a\n") or len(image) < 10_000:
        raise RuntimeError(f"CLI preview renderer did not create a valid PNG: {destination}")
    return destination


def capture_preview() -> Path:
    """Generate the sanitized recording PNG preview and return its path."""
    temp_parent = REPOSITORY_ROOT / ".agent"
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cli-preview-", dir=temp_parent) as temp_dir:
        temp_root = Path(temp_dir)
        output = _capture_recording_prompt(temp_root)
        return _render_png(
            output,
            title="scribe record",
            destination=PREVIEW_PATH,
            window_size="900,340",
            temp_root=temp_root,
        )


def capture_all_previews() -> tuple[Path, Path]:
    """Generate all sanitized README CLI previews."""
    temp_parent = REPOSITORY_ROOT / ".agent"
    temp_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cli-preview-", dir=temp_parent) as temp_dir:
        temp_root = Path(temp_dir)
        help_path = _render_png(
            _capture_help_overview(temp_root),
            title="scribe --help",
            destination=HELP_PREVIEW_PATH,
            window_size="900,436",
            temp_root=temp_root,
        )
        recording_path = _render_png(
            _capture_recording_prompt(temp_root),
            title="scribe record",
            destination=PREVIEW_PATH,
            window_size="900,340",
            temp_root=temp_root,
        )
    return help_path, recording_path


if __name__ == "__main__":
    for path in capture_all_previews():
        print(path)
