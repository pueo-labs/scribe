"""Regression tests for keeping trivial CLI commands lightweight and 3.0-ready."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HEAVY_SUBSYSTEMS = (
    "docx",
    "openai",
    "torch",
    "torchaudio",
    "faster_whisper",
    "ctranslate2",
    "onnxruntime",
    "sounddevice",
    "pynput",
    "pystray",
    "obsws_python",
    "PIL",
    "yt_dlp",
    "transformers",
    "librosa",
    "pyannote",
    "scribe.core.recorder",
    "scribe.core.transcriber",
    "scribe.utils.joke_generator",
)


def test_cli_import_does_not_eagerly_load_optional_subsystems() -> None:
    script = (
        "import sys; import scribe.cli.main; "
        f"print(','.join(name for name in {HEAVY_SUBSYSTEMS!r} if name in sys.modules))"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )

    assert completed.stdout.strip() == ""


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--version"],
        ["--help"],
        ["version", "--json"],
        ["vocab"],
        ["update", "--help"],
        ["shortcut", "--help"],
        ["clean", "--help"],
        ["rec", "--help"],
        ["transcribe", "--help"],
    ],
)
def test_lightweight_cli_commands_do_not_load_heavy_ml_or_hardware_stacks(
    cli_args: list[str],
) -> None:
    script = f"""
import json, sys
sys.argv = ['scribe'] + {cli_args!r}
from scribe.cli.main import app
try:
    app(standalone_mode=False)
except SystemExit:
    pass
loaded = [name for name in {HEAVY_SUBSYSTEMS!r} if name in sys.modules]
print('__LOADED__' + json.dumps(loaded))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    marker_lines = [line for line in completed.stdout.splitlines() if line.startswith("__LOADED__")]
    assert marker_lines, completed.stdout + completed.stderr
    assert json.loads(marker_lines[-1][len("__LOADED__") :]) == []


def test_query_command_stays_portable_without_ml_or_device_imports(tmp_path: Path) -> None:
    script = f"""
import json, sys
sys.argv = ['scribe', 'query', 'synthetic', '--folder', {str(tmp_path)!r}]
from scribe.cli.main import app
try:
    app(standalone_mode=False)
except SystemExit:
    pass
loaded = [name for name in {HEAVY_SUBSYSTEMS!r} if name in sys.modules]
print('__LOADED__' + json.dumps(loaded))
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    marker_lines = [line for line in completed.stdout.splitlines() if line.startswith("__LOADED__")]
    assert marker_lines
    assert json.loads(marker_lines[-1][len("__LOADED__") :]) == []
