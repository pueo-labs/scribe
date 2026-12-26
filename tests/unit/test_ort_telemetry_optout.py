"""Tests for opting out of ONNX Runtime persistent device-ID telemetry by default."""

from __future__ import annotations

import os
import subprocess
import sys


def test_importing_scribe_sets_ort_disable_telemetry_by_default() -> None:
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, sys; import scribe; "
                "assert os.environ.get('ORT_DISABLE_TELEMETRY') == '1'; "
                "assert 'onnxruntime' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    assert completed.returncode == 0


def test_explicit_ort_disable_telemetry_override_is_preserved() -> None:
    env = dict(os.environ)
    env["ORT_DISABLE_TELEMETRY"] = "0"
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, scribe; assert os.environ.get('ORT_DISABLE_TELEMETRY') == '0'",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )
    assert completed.returncode == 0


def test_cache_command_sets_privacy_default_before_downloader_import() -> None:
    """Execute the printed Python payload with a synthetic downloader, offline."""
    from scribe.utils.review_checkpoint import verifier_populate_command

    command = verifier_populate_command("large-v3-turbo")
    payload = command.split(' -c "', 1)[1].removesuffix('"')
    # Observe the environment at import time, before any model code can run.
    spy = """
import os
import sys
from types import ModuleType

class Downloader(ModuleType):
    def __getattr__(self, name):
        if name != "download_model":
            raise AttributeError(name)
        assert os.environ.get("ORT_DISABLE_TELEMETRY") == sys.argv[1]
        return calls.append

calls = []
sys.modules["faster_whisper.utils"] = Downloader("faster_whisper.utils")
"""
    for override in (None, "0"):
        env = dict(os.environ)
        env.pop("ORT_DISABLE_TELEMETRY", None)
        if override is not None:
            env["ORT_DISABLE_TELEMETRY"] = override
        subprocess.run(
            [sys.executable, "-c", spy + payload + "\nassert calls == ['turbo']", override or "1"],
            env=env,
            check=True,
            timeout=30,
        )
