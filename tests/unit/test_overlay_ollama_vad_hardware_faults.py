"""Deterministic fault-injection tests for overlay, ollama_models, vad, and hardware probes."""

from __future__ import annotations

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from rich.console import Console

from scribe.core.backends.hardware import (
    HardwareInfo,
    _detect_amd,
    _detect_apple,
    _detect_nvidia,
    detect_hardware,
)
from scribe.utils.ollama_models import (
    DEFAULT_OLLAMA_MODEL,
    OllamaModel,
    _tags_url,
    available_model_memory_gb,
    list_installed_models,
    select_default_ollama_model,
    select_ollama_model,
)
from scribe.utils.vad import VocalActivityDetector, detect_vocal_segments
from scribe.voice.overlay import _read_key, overlay_plain_text, run_overlay


def test_overlay_renders_all_states_truncation_and_errors() -> None:
    for state, expected in [
        ("recording", "MICROPHONE ON"),
        ("transcribing", "PROCESSING. Microphone is off."),
        ("speaking", "READING ALOUD. Microphone is off."),
        ("error", "ERROR. Microphone is off."),
        ("idle", "microphone off"),
    ]:
        text = overlay_plain_text(
            {
                "state": state,
                "status": f"status-{state}",
                "transcript": "x" * 520,
                "error": "sample error" if state == "error" else None,
            }
        )
        assert expected in text
        assert "..." in text
        if state == "error":
            assert "sample error" in text


def test_run_overlay_offline_non_tty_and_interactive_loop() -> None:
    # Offline snapshot in non-terminal mode shows error status and terminal hint
    buf = io.StringIO()
    non_tty = Console(file=buf, force_terminal=False, width=80)
    rc = run_overlay(
        non_tty,
        fetch_status=MagicMock(side_effect=RuntimeError("socket closed")),
        send_command=MagicMock(),
        once=False,
    )
    assert rc == 0
    rendered = buf.getvalue()
    assert "Resident voice is not running" in rendered
    assert "Overlay input needs a terminal" in rendered

    # Interactive loop executes valid key, logs failing command, then exits on 'q'
    term_buf = io.StringIO()
    tty_console = Console(file=term_buf, force_terminal=True, width=80)
    keys = iter(["d", "x", "z", "q"])
    sent: list[str] = []

    def _send(cmd: str) -> None:
        sent.append(cmd)
        if cmd == "CANCEL":
            raise RuntimeError("owner busy")

    class _FakeLive:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            self.updates = 0

        def __enter__(self) -> _FakeLive:
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def update(self, _renderable: Any) -> None:
            self.updates += 1

    with patch("rich.live.Live", _FakeLive):
        rc_live = run_overlay(
            tty_console,
            fetch_status=lambda: {"state": "idle", "status": "ready"},
            send_command=_send,
            once=False,
            sleep=lambda _s: None,
            read_key=lambda: next(keys),
        )
    assert rc_live == 0
    assert sent == ["DICTATE", "CANCEL"]
    assert "Voice command failed" in term_buf.getvalue()


def test_overlay_read_key_non_tty_and_windows_paths() -> None:
    fake_stdin = MagicMock()
    fake_stdin.isatty.return_value = False
    with patch.object(sys, "stdin", fake_stdin):
        assert _read_key() is None

    fake_stdin.isatty.return_value = True
    fake_msvcrt = SimpleNamespace(
        kbhit=MagicMock(side_effect=[False, True]),
        getwch=MagicMock(return_value="Q"),
    )
    with (
        patch.object(sys, "stdin", fake_stdin),
        patch.object(sys, "platform", "win32"),
        patch.dict("sys.modules", {"msvcrt": fake_msvcrt}),
    ):
        assert _read_key() is None
        assert _read_key() == "q"


def test_ollama_models_discovery_memory_and_selection_faults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _tags_url(None) == "http://localhost:11434/api/tags"
    assert _tags_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434/api/tags"

    # Malformed entries skipped; valid entries sorted largest first
    payload = {
        "models": [
            {"name": "", "size": 1024},
            {"name": "bad-size", "size": "not-int"},
            {"name": "small:1b", "size": 1 * 1024**3},
            {"model": "large:14b", "size": 9 * 1024**3},
        ]
    }
    fake_resp = MagicMock()
    fake_resp.json.return_value = payload
    fake_client = MagicMock()
    fake_client.__enter__.return_value.get.return_value = fake_resp
    with patch("scribe.utils.ollama_models.httpx.Client", return_value=fake_client):
        models = list_installed_models("http://127.0.0.1:11434/v1")
    assert [m.name for m in models] == ["large:14b", "small:1b"]

    # Network error returns empty list gracefully
    failing_client = MagicMock()
    failing_client.__enter__.return_value.get.side_effect = OSError("refused")
    with patch("scribe.utils.ollama_models.httpx.Client", return_value=failing_client):
        assert list_installed_models() == []

    # Memory budget: NVIDIA vs Apple Silicon vs fallback 0.0
    with patch(
        "scribe.models.gpu.GPUConfig.detect",
        return_value=SimpleNamespace(has_gpu=True, gpu_memory_gb=24.0),
    ):
        assert available_model_memory_gb() == 24.0

    with (
        patch(
            "scribe.models.gpu.GPUConfig.detect",
            return_value=SimpleNamespace(has_gpu=False, gpu_memory_gb=0.0),
        ),
        patch("platform.system", return_value="Darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("scribe.utils.ollama_models._total_system_ram_gb", return_value=64.0),
    ):
        assert available_model_memory_gb() == pytest.approx(38.4)

    with (
        patch(
            "scribe.models.gpu.GPUConfig.detect",
            return_value=SimpleNamespace(has_gpu=False, gpu_memory_gb=0.0),
        ),
        patch("platform.system", return_value="Linux"),
        patch("platform.machine", return_value="x86_64"),
    ):
        assert available_model_memory_gb() == 0.0

    # Selection rules: empty, override, specialized fallback, budget fit & overflow, unknown budget
    assert select_ollama_model([], 24.0) == DEFAULT_OLLAMA_MODEL
    assert select_ollama_model([], 24.0, override="custom:latest") == "custom:latest"
    specialized_only = [OllamaModel("qwen-coder:7b", 4.5), OllamaModel("bge-embed", 0.5)]
    assert select_ollama_model(specialized_only, 24.0) == "qwen-coder:7b"

    mixed = [OllamaModel("huge:70b", 40.0), OllamaModel("mid:14b", 10.0)]
    assert select_ollama_model(mixed, 8.0) == "mid:14b"  # none fit -> smallest
    assert select_ollama_model(mixed, 0.0) == "mid:14b"  # all over cap -> smallest

    monkeypatch.setenv("SCRIBE_OLLAMA_MODEL", "env-pinned:7b")
    assert select_default_ollama_model() == "env-pinned:7b"
    monkeypatch.delenv("SCRIBE_OLLAMA_MODEL")
    with (
        patch("scribe.utils.ollama_models.list_installed_models", return_value=mixed),
        patch("scribe.utils.ollama_models.available_model_memory_gb", return_value=16.0),
    ):
        assert select_default_ollama_model() == "mid:14b"


def test_vad_detect_vocal_segments_and_merge_paths(tmp_path: Path) -> None:
    audio = tmp_path / "vocals.wav"
    audio.write_bytes(b"RIFF")

    vad = VocalActivityDetector()
    # Guard when _load_model leaves model/utils unset
    with (
        patch.object(vad, "_load_model", return_value=None),
        pytest.raises(RuntimeError, match="failed to load"),
    ):
        vad.detect_vocal_segments(audio)

    # _load_model restores stdout/stderr and re-raises on hub failure
    with (
        patch("torch.hub.load", side_effect=RuntimeError("offline hub")),
        pytest.raises(RuntimeError, match="offline hub"),
    ):
        vad._load_model()

    # Normal detection + merging of close/nested segments
    fake_get_ts = MagicMock(
        return_value=[
            {"start": 1.0, "end": 3.0},
            {"start": 3.2, "end": 4.0},
            {"start": 3.5, "end": 3.8},
            {"start": 10.0, "end": 12.0},
        ]
    )
    vad.model = object()
    vad.utils = (fake_get_ts, None, None, None, None)

    fake_samples = np.zeros((1, 1600), dtype=np.float32)
    with (
        patch.object(vad, "_load_model", return_value=None),
        patch("scribe.utils.audio_io.load_audio", return_value=(fake_samples, 16000)),
    ):
        merged = vad.detect_vocal_segments(audio)
    assert merged == [{"start": 1.0, "end": 4.0}, {"start": 10.0, "end": 12.0}]
    assert vad._merge_close_segments([]) == []

    # Failure inside load_audio is logged and re-raised
    with (
        patch.object(vad, "_load_model", return_value=None),
        patch("scribe.utils.audio_io.load_audio", side_effect=OSError("corrupt wav")),
        pytest.raises(OSError, match="corrupt wav"),
    ):
        vad.detect_vocal_segments(audio)

    # Convenience wrapper delegates to VocalActivityDetector
    with patch.object(
        VocalActivityDetector,
        "detect_vocal_segments",
        return_value=[{"start": 0.0, "end": 1.0}],
    ) as mock_detect:
        assert detect_vocal_segments(audio) == [{"start": 0.0, "end": 1.0}]
        mock_detect.assert_called_once_with(audio)


def test_hardware_detection_amd_apple_nvidia_and_cpu_fallbacks() -> None:
    # AMD ROCm probe succeeds and handles device property errors gracefully
    fake_torch_rocm = SimpleNamespace(
        version=SimpleNamespace(hip="6.2"),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            get_device_properties=MagicMock(side_effect=RuntimeError("prop error")),
            get_device_name=MagicMock(return_value="Radeon"),
        ),
    )
    with patch.dict("sys.modules", {"torch": fake_torch_rocm}):
        amd_info = _detect_amd()
    assert amd_info == HardwareInfo(vendor="amd", memory_gb=0.0, accelerator_name="AMD GPU")

    fake_torch_no_rocm = SimpleNamespace(
        version=SimpleNamespace(hip=None),
        cuda=SimpleNamespace(is_available=lambda: True),
    )
    with patch.dict("sys.modules", {"torch": fake_torch_no_rocm}):
        assert _detect_amd() is None

    # NVIDIA probe degrades cleanly on detection error
    with patch("scribe.core.backends.hardware.GPUConfig.detect", side_effect=RuntimeError("nvml")):
        assert _detect_nvidia() is None

    # Apple Silicon probe handles sysctl success and OSError fallback
    with (
        patch("platform.system", return_value="Darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("platform.processor", return_value="arm"),
        patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["sysctl"], 0, stdout=str(32 * 1024**3)),
        ),
    ):
        apple = _detect_apple()
    assert apple == HardwareInfo(vendor="apple", memory_gb=32.0, accelerator_name="arm")

    with (
        patch("platform.system", return_value="Darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("platform.processor", return_value=""),
        patch("subprocess.run", side_effect=OSError("no sysctl")),
    ):
        apple_fallback = _detect_apple()
    assert apple_fallback == HardwareInfo(
        vendor="apple", memory_gb=0.0, accelerator_name="Apple Silicon"
    )

    # detect_hardware falls back to CPU when every probe returns None
    with (
        patch("scribe.core.backends.hardware._detect_amd", return_value=None),
        patch("scribe.core.backends.hardware._detect_nvidia", return_value=None),
        patch("scribe.core.backends.hardware._detect_apple", return_value=None),
        patch("scribe.core.backends.hardware._detect_linux_gpu", return_value=None),
    ):
        assert detect_hardware() == HardwareInfo(vendor="cpu", memory_gb=0.0, accelerator_name=None)
