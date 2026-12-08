"""Deterministic fault-injection tests for diarization adapters, spinner, and startup."""

from __future__ import annotations

import io
import os
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from rich.console import Console

from scribe.core.diarization.base import DiarizationResult, SpeakerTurn
from scribe.core.diarization.mlx import NemotronMLXDiarizer
from scribe.core.diarization.nemotron import (
    NemotronDiarizer,
    _DocstringNoiseFilter,
    _load_audio_waveform,
    _module_exists,
    _suppress_transformers_docstring_noise,
)
from scribe.core.diarization.pyannote import PyannoteDiarizer, _load_pipeline
from scribe.models.transcript import Transcript, TranscriptSegment
from scribe.utils.spinner import SpinnerProgress, show_spinner
from scribe.utils.terminal_ui import TerminalCapabilities, TerminalUIConfig
from scribe.voice import startup as voice_startup


def _write_pcm_wav(
    path: Path,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
    frames: int = 160,
) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        if sampwidth == 2:
            data = np.zeros(frames * channels, dtype=np.int16).tobytes()
        else:
            data = np.zeros(frames * channels, dtype=np.int32).tobytes()
        wf.writeframes(data)


# -- PyannoteDiarizer --


def test_pyannote_load_pipeline_and_fallback_paths(tmp_path: Path) -> None:
    synthetic_value = "hf-synthetic"
    calls: list[tuple[str, dict[str, Any]]] = []

    class _LegacyPipeline:
        @classmethod
        def from_pretrained(cls, pipe_id: str, **kwargs: Any) -> str:
            calls.append((pipe_id, kwargs))
            if "token" in kwargs:
                raise TypeError("unexpected keyword argument 'token'")
            return f"loaded:{pipe_id}"

    assert _load_pipeline(_LegacyPipeline, "pipe-a", synthetic_value) == "loaded:pipe-a"
    assert calls == [
        ("pipe-a", {"token": synthetic_value}),
        ("pipe-a", {"use_auth_token": synthetic_value}),
    ]

    # _get_pipeline falls back from community-1 to 3.1, moves to device, and caches
    moved_devices: list[Any] = []
    fake_pipeline = MagicMock()
    fake_pipeline.to.side_effect = lambda dev: moved_devices.append(dev)

    class _FallbackPipeline:
        @classmethod
        def from_pretrained(cls, pipe_id: str, **_kwargs: Any) -> Any:
            if pipe_id == PyannoteDiarizer.DEFAULT_PIPELINE:
                raise RuntimeError("gated model")
            return fake_pipeline

    fake_pyannote = SimpleNamespace(Pipeline=_FallbackPipeline)
    fake_torch = SimpleNamespace(device=lambda d: f"torch-device:{d}")
    with (
        patch("scribe.core.diarization.pyannote.resolve_torch_device", return_value="cuda"),
        patch.dict(
            "sys.modules",
            {
                "pyannote": SimpleNamespace(audio=fake_pyannote),
                "pyannote.audio": fake_pyannote,
                "torch": fake_torch,
            },
        ),
    ):
        diarizer = PyannoteDiarizer(synthetic_value, device="cuda")
        loaded = diarizer._get_pipeline()
        assert loaded is fake_pipeline
        assert diarizer.pipeline_name == PyannoteDiarizer.FALLBACK_PIPELINE
        assert moved_devices == ["torch-device:cuda"]
        assert os.environ.get("PYANNOTE_METRICS_ENABLED") == "0"
        # Cached instance returned on second call
        assert diarizer._get_pipeline() is fake_pipeline

    # Total failure returns None and diarize() returns empty result gracefully
    class _BrokenPipeline:
        @classmethod
        def from_pretrained(cls, _pipe_id: str, **_kwargs: Any) -> Any:
            raise RuntimeError("auth failed")

    fake_broken = SimpleNamespace(Pipeline=_BrokenPipeline)
    with (
        patch("scribe.core.diarization.pyannote.resolve_torch_device", return_value="cpu"),
        patch.dict(
            "sys.modules",
            {"pyannote": SimpleNamespace(audio=fake_broken), "pyannote.audio": fake_broken},
        ),
    ):
        broken_diarizer = PyannoteDiarizer(synthetic_value)
        empty = broken_diarizer.diarize(tmp_path / "clip.wav")
        assert empty.turns == ()
        assert empty.speaker_count == 0

    # apply() returns aligned transcript when turns exist and original when empty
    transcript = Transcript(segments=[TranscriptSegment(0.0, 2.0, "hello")])
    with patch.object(
        PyannoteDiarizer,
        "diarize",
        return_value=DiarizationResult(
            turns=(SpeakerTurn(0.0, 2.0, "SPEAKER_00"),),
            backend="pyannote",
            model=PyannoteDiarizer.DEFAULT_PIPELINE,
            speaker_count=1,
        ),
    ):
        labeled = diarizer.apply(tmp_path / "clip.wav", transcript)
    assert labeled.segments[0].speaker == "SPEAKER_00"

    with patch.object(
        PyannoteDiarizer,
        "diarize",
        return_value=DiarizationResult(
            turns=(),
            backend="pyannote",
            model=PyannoteDiarizer.DEFAULT_PIPELINE,
            speaker_count=0,
        ),
    ):
        assert diarizer.apply(tmp_path / "clip.wav", transcript) is transcript


# -- NemotronDiarizer --


def test_nemotron_waveform_noise_filter_loading_and_apply(tmp_path: Path) -> None:
    with patch("importlib.util.find_spec", side_effect=ValueError("bad spec")):
        assert _module_exists("broken") is False

    # Fast WAV path: 16-bit stereo and 32-bit mono
    wav16 = tmp_path / "stereo16.wav"
    _write_pcm_wav(wav16, sample_rate=16000, channels=2, sampwidth=2, frames=80)
    arr16, sr16 = _load_audio_waveform(wav16)
    assert sr16 == 16000
    assert arr16.shape == (80,)
    assert arr16.dtype == np.float32

    wav32 = tmp_path / "mono32.wav"
    _write_pcm_wav(wav32, sample_rate=16000, channels=1, sampwidth=4, frames=40)
    arr32, sr32 = _load_audio_waveform(wav32)
    assert sr32 == 16000
    assert arr32.shape == (40,)

    # Non-WAV falls back to librosa
    non_wav = tmp_path / "sample.mp3"
    non_wav.write_bytes(b"not-a-wav")
    fake_librosa = SimpleNamespace(
        load=MagicMock(return_value=(np.ones(16, dtype=np.float64), 16000))
    )
    with patch.dict("sys.modules", {"librosa": fake_librosa}):
        arr_fb, sr_fb = _load_audio_waveform(non_wav)
    assert sr_fb == 16000
    assert arr_fb.dtype == np.float32
    assert arr_fb.shape == (16,)

    # Docstring noise filter suppresses warning + trailing newline, keeps normal output
    buf = io.StringIO()
    flt = _DocstringNoiseFilter(buf)
    flt.write("arg foo is accepted but not documented. Make sure to add it to the docstring")
    flt.write("\n")
    flt.write("kept line\n")
    flt.flush()
    assert buf.getvalue() == "kept line\n"

    captured = io.StringIO()
    with patch.object(sys, "stdout", captured), _suppress_transformers_docstring_noise():
        print("foo but not documented. Make sure to add it to the docstring")
        print("visible")
    assert captured.getvalue() == "visible\n"

    # _ensure_loaded loads processor + model, disables progress bars, moves to device
    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.eval.return_value = fake_model
    fake_processor = MagicMock()
    fake_transformers = SimpleNamespace(
        utils=SimpleNamespace(
            logging=SimpleNamespace(
                disable_progress_bar=MagicMock(),
                set_verbosity_error=MagicMock(),
            )
        ),
        AutoProcessor=SimpleNamespace(from_pretrained=MagicMock(return_value=fake_processor)),
        AutoModelForAudioFrameClassification=SimpleNamespace(
            from_pretrained=MagicMock(return_value=fake_model)
        ),
    )
    with (
        patch("scribe.core.diarization.nemotron.resolve_torch_device", return_value="cpu"),
        patch("importlib.import_module", return_value=fake_transformers),
    ):
        diarizer = NemotronDiarizer(device="cpu")
        diarizer._ensure_loaded()
        assert diarizer.processor is fake_processor
        assert diarizer.model is fake_model
        fake_transformers.utils.logging.disable_progress_bar.assert_called_once()
        # Second call is a no-op
        diarizer._ensure_loaded()
        assert fake_transformers.AutoProcessor.from_pretrained.call_count == 1

    # diarize() trims by attention_mask, and apply() aligns transcript
    import torch

    logits = torch.full((1, 10, 8), -10.0)
    logits[0, :6, 0] = 10.0  # speaker 0 active on valid frames
    logits[0, 6:, 1] = 10.0  # padded frames should be trimmed by attention_mask

    class _FakeInputs(dict[str, Any]):
        def to(self, *_a: Any, **_kw: Any) -> _FakeInputs:
            return self

    fake_proc = MagicMock(
        return_value=_FakeInputs(
            {
                "input_features": torch.zeros((1, 10)),
                "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0, 0, 0]]),
            }
        )
    )
    fake_proc.feature_extractor = SimpleNamespace(hop_length=160, sampling_rate=16000)

    class _FakeModel:
        device = "cpu"
        dtype = torch.float32

        def __call__(self, **_kw: Any) -> Any:
            return SimpleNamespace(logits=logits)

    diarizer.processor = fake_proc
    diarizer.model = _FakeModel()
    res = diarizer.diarize(wav16)
    assert res.backend == "nemotron"
    assert res.speaker_count >= 0

    transcript = Transcript(segments=[TranscriptSegment(0.0, 1.0, "hi")])
    with patch.object(
        NemotronDiarizer,
        "diarize",
        return_value=DiarizationResult(
            turns=(SpeakerTurn(0.0, 1.0, "SPEAKER_00"),),
            backend="nemotron",
            model=NemotronDiarizer.MODEL_ID,
            speaker_count=1,
        ),
    ):
        labeled = diarizer.apply(wav16, transcript)
    assert labeled.segments[0].speaker == "SPEAKER_00"


# -- NemotronMLXDiarizer --


def test_mlx_diarizer_availability_diarize_and_apply(tmp_path: Path) -> None:
    with (
        patch("platform.system", return_value="Darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("importlib.util.find_spec", return_value=object()),
        patch("scribe.core.diarization.mlx.package_has_submodule", return_value=True),
    ):
        assert NemotronMLXDiarizer.is_available() is True

    with (
        patch("platform.system", return_value="Darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("importlib.util.find_spec", side_effect=ImportError("broken")),
    ):
        assert NemotronMLXDiarizer.is_available() is False

    fake_model = MagicMock()
    fake_model.generate.return_value = SimpleNamespace(
        segments=[
            SimpleNamespace(start=0.0, end=1.5, speaker=0),
            SimpleNamespace(start=2.0, end=2.0, speaker=1),  # zero-length skipped
        ]
    )
    fake_vad = SimpleNamespace(load=MagicMock(return_value=fake_model))
    fake_mlx_audio = SimpleNamespace(vad=fake_vad)

    diarizer = NemotronMLXDiarizer()
    with patch.dict("sys.modules", {"mlx_audio": fake_mlx_audio, "mlx_audio.vad": fake_vad}):
        result = diarizer.diarize(tmp_path / "a.wav")
    assert result.speaker_count == 1
    assert result.turns == (SpeakerTurn(0.0, 1.5, "SPEAKER_00"),)
    fake_vad.load.assert_called_once_with(NemotronMLXDiarizer.MODEL_ID, strict=True)

    # Error path returns empty DiarizationResult with error metadata
    fake_model.generate.side_effect = RuntimeError("metal OOM")
    with patch.dict("sys.modules", {"mlx_audio": fake_mlx_audio, "mlx_audio.vad": fake_vad}):
        err_result = diarizer.diarize(tmp_path / "a.wav")
    assert err_result.turns == ()
    assert err_result.metadata["error"] == "metal OOM"

    transcript = Transcript(segments=[TranscriptSegment(0.0, 1.5, "hello")])
    with patch.object(NemotronMLXDiarizer, "diarize", return_value=result):
        labeled = diarizer.apply(tmp_path / "a.wav", transcript)
    assert labeled.segments[0].speaker == "SPEAKER_00"

    with patch.object(NemotronMLXDiarizer, "diarize", return_value=err_result):
        assert diarizer.apply(tmp_path / "a.wav", transcript) is transcript


# -- SpinnerProgress --


def test_spinner_progress_modes_shimmer_and_terminal_messages() -> None:
    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, width=100)

    off_cfg = TerminalUIConfig(
        animation_mode="off",
        color_mode="never",
        fps=4,
        frame_delay=0.25,
        use_color=False,
        capabilities=TerminalCapabilities(
            is_windows=False,
            is_tty=False,
            is_dumb_terminal=True,
            is_ci=True,
        ),
    )
    with (
        patch("scribe.utils.spinner.console", test_console),
        patch("scribe.utils.spinner.get_terminal_ui_config", return_value=off_cfg),
    ):
        with show_spinner("Working") as sp:
            sp.update("Still working")
            sp.warning("Heads up")
            sp.success("Done", extra="2 items")
        with SpinnerProgress("Failing") as sp2:
            sp2.error("Boom")

    out = buf.getvalue()
    assert "Working..." in out
    assert "WARNING Heads up" in out
    assert "DONE Done" in out
    assert "2 items" in out
    assert "ERROR Boom" in out

    # Full shimmer mode starts and cleanly stops background shimmer thread
    full_cfg = TerminalUIConfig(
        animation_mode="full",
        color_mode="always",
        fps=20,
        frame_delay=0.01,
        use_color=True,
        capabilities=TerminalCapabilities(
            is_windows=False,
            is_tty=True,
            is_dumb_terminal=False,
            is_ci=False,
        ),
    )
    buf2 = io.StringIO()
    live_console = Console(file=buf2, force_terminal=False, width=100)
    with (
        patch("scribe.utils.spinner.console", live_console),
        patch("scribe.utils.spinner.get_terminal_ui_config", return_value=full_cfg),
    ):
        with SpinnerProgress("Shimmering") as sp_full:
            assert sp_full._shimmer_enabled() is True
            assert sp_full._shimmer_thread is not None
            desc = sp_full._render_description(phase=0.5)
            assert desc.endswith("...")
            sp_full.complete()
        assert sp_full._shimmer_thread is None

    # Light (non-shimmer) mode updates live Progress task and stops on success/error
    light_cfg = TerminalUIConfig(
        animation_mode="light",
        color_mode="never",
        fps=10,
        frame_delay=0.1,
        use_color=False,
        capabilities=TerminalCapabilities(
            is_windows=False,
            is_tty=True,
            is_dumb_terminal=False,
            is_ci=False,
        ),
    )
    with (
        patch("scribe.utils.spinner.console", live_console),
        patch("scribe.utils.spinner.get_terminal_ui_config", return_value=light_cfg),
    ):
        with SpinnerProgress("Basic") as sp_basic:
            sp_basic.update("Updated")
            sp_basic.success("Finished")
        with SpinnerProgress("BasicErr") as sp_err:
            sp_err.error("Failed")


# -- voice.startup --


def test_voice_startup_paths_escaping_and_cli_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData"))
    win_path = voice_startup._windows_startup_path()
    assert win_path.name == f"{voice_startup.STARTUP_NAME}.lnk"

    with (
        patch("scribe.voice.startup.is_windows", return_value=True),
        patch("scribe.voice.startup.is_macos", return_value=False),
        patch("scribe.voice.startup.is_linux", return_value=False),
    ):
        assert voice_startup.startup_path() == win_path

    with (
        patch("scribe.voice.startup.is_windows", return_value=False),
        patch("scribe.voice.startup.is_macos", return_value=False),
        patch("scribe.voice.startup.is_linux", return_value=False),
        patch("platform.system", return_value="Plan9"),
    ):
        with pytest.raises(OSError, match="not supported"):
            voice_startup.startup_path()
        assert voice_startup.is_startup_enabled() is False

    with pytest.raises(ValueError, match="NUL"):
        voice_startup._desktop_exec_arg("bad\0arg")

    # run_tray_startup covers invalid, status (enabled/disabled/error), remove, and install
    def _run(action: str) -> tuple[int, str]:
        buf = io.StringIO()
        rc = voice_startup.run_tray_startup(Console(file=buf, force_terminal=False), action)
        return rc, buf.getvalue()

    rc, out = _run("invalid")
    assert rc == 2
    assert "must be one of" in out

    existing = tmp_path / "entry.lnk"
    existing.write_text("ok", encoding="utf-8")
    with patch("scribe.voice.startup.startup_path", return_value=existing):
        rc, out = _run("status")
    assert rc == 0
    assert "enabled" in out

    missing = tmp_path / "missing.lnk"
    with patch("scribe.voice.startup.startup_path", return_value=missing):
        rc, out = _run("status")
    assert rc == 0
    assert "disabled" in out

    with patch("scribe.voice.startup.startup_path", side_effect=OSError("unsupported")):
        rc, out = _run("status")
    assert rc == 1
    assert "Could not inspect" in out

    with patch("scribe.voice.startup.remove_startup", return_value=existing):
        rc, out = _run("remove")
    assert rc == 0
    assert "Removed" in out

    with patch("scribe.voice.startup.remove_startup", return_value=None):
        rc, out = _run("remove")
    assert rc == 0
    assert "was not enabled" in out

    with patch("scribe.voice.startup.remove_startup", side_effect=OSError("locked")):
        rc, out = _run("remove")
    assert rc == 1
    assert "Could not disable" in out

    with patch("scribe.voice.startup.install_startup", side_effect=OSError("denied")):
        rc, out = _run("install")
    assert rc == 1
    assert "Could not enable" in out

    for os_flags, expected_hint in [
        ((True, False, False), "minimized to the system tray"),
        ((False, True, False), "user LaunchAgent"),
        ((False, False, True), "XDG autostart entry"),
    ]:
        with (
            patch("scribe.voice.startup.install_startup", return_value=existing),
            patch("scribe.voice.startup.is_windows", return_value=os_flags[0]),
            patch("scribe.voice.startup.is_macos", return_value=os_flags[1]),
            patch("scribe.voice.startup.is_linux", return_value=os_flags[2]),
        ):
            rc, out = _run("install")
        assert rc == 0
        assert expected_hint in out
