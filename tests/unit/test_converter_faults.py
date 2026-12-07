"""Deterministic fault-injection tests for Converter (encoder, timeout, and cleanup paths)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from scribe.core import converter as converter_mod
from scribe.core.converter import (
    Converter,
    _is_finite_number,
    _show_rich_progress,
    _stop_progress_safely,
)
from scribe.exceptions import AudioFormatError, ProcessError


def _make_converter(monkeypatch: pytest.MonkeyPatch, *, output_path_factory=None) -> Converter:
    monkeypatch.setattr(converter_mod, "get_ffmpeg_path", lambda: Path("/fake/ffmpeg"))
    return Converter(output_path_factory=output_path_factory)


def test_converter_init_raises_process_error_when_ffmpeg_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(converter_mod, "get_ffmpeg_path", lambda: None)
    monkeypatch.setattr(converter_mod, "ffmpeg_install_command", lambda: "apt install ffmpeg")
    with pytest.raises(ProcessError, match="ffmpeg not found"):
        Converter()


def test_helper_finite_number_and_progress_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _is_finite_number("-16.2")
    assert not _is_finite_number("-inf")
    assert not _is_finite_number("nan")
    assert not _is_finite_number("not-a-number")

    monkeypatch.setattr(
        converter_mod,
        "get_terminal_ui_config",
        lambda: SimpleNamespace(animation_mode="off"),
    )
    assert not _show_rich_progress(True)
    assert not _show_rich_progress(False)

    monkeypatch.setattr(
        converter_mod,
        "get_terminal_ui_config",
        lambda: SimpleNamespace(animation_mode="on"),
    )
    monkeypatch.setattr(
        converter_mod,
        "console",
        SimpleNamespace(file=SimpleNamespace(encoding="ascii")),
    )
    assert not _show_rich_progress(True)

    class _BrokenProgress:
        def __exit__(self, *_a: object) -> None:
            raise UnicodeEncodeError("ascii", "━", 0, 1, "cannot encode")

    _stop_progress_safely(_BrokenProgress())  # type: ignore[arg-type]


def test_analyze_audio_loudness_handles_non_finite_bad_json_missing_json_and_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv = _make_converter(monkeypatch)
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"wav")
    monkeypatch.setattr(converter_mod, "_show_rich_progress", lambda _req=True: False)

    # Non-finite "-inf" measurements fall back to defaults.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            stderr='{"input_i":"-inf","input_tp":"-inf","input_lra":"0.0","input_thresh":"-inf"}'
        ),
    )
    res = conv._analyze_audio_loudness(audio, 10.0, False, None)
    assert res == {
        "measured_i": "-16",
        "measured_tp": "-1.5",
        "measured_lra": "11",
        "measured_thresh": "-27",
    }

    # Malformed JSON inside braces falls back to defaults.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            stderr='{"input_i": bad, "input_tp": -1.5, "input_lra": 11, "input_thresh": -27}'
        ),
    )
    assert conv._analyze_audio_loudness(audio, 10.0, False, None)["measured_i"] == "-16"

    # Missing JSON block falls back to defaults.
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stderr="no stats"))
    assert conv._analyze_audio_loudness(audio, 10.0, False, None)["measured_tp"] == "-1.5"

    # Subprocess crash falls back to defaults.
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("ffmpeg", 60)),
    )
    progress_marks: list[float] = []
    assert (
        conv._analyze_audio_loudness(audio, 10.0, False, progress_marks.append)["measured_lra"]
        == "11"
    )
    assert progress_marks == [0.05]


def test_execute_conversion_with_progress_handles_timeout_hung_communicate_and_nonzero_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv = _make_converter(monkeypatch)
    audio = tmp_path / "clip.mp4"
    audio.write_bytes(b"mp4")
    monkeypatch.setattr(converter_mod, "_show_rich_progress", lambda _req=True: False)
    monkeypatch.setattr(converter_mod.time, "sleep", lambda _s: None)

    # 1. Timeout kills subprocess and raises ProcessError.
    killed = {"flag": False}

    class _SlowProc:
        returncode = 0

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            killed["flag"] = True

    times = iter([0.0, 0.0, 400.0])
    monkeypatch.setattr(converter_mod.time, "time", lambda: next(times))
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: _SlowProc())
    with pytest.raises(ProcessError, match="Conversion timed out"):
        conv._execute_conversion_with_progress(["ffmpeg"], audio, 10.0, False, None)
    assert killed["flag"] is True

    # 2. Hung final communicate kills process and raises ProcessError.
    class _HungCommunicateProc:
        returncode = 0
        killed = False

        def poll(self) -> int | None:
            return 0

        def kill(self) -> None:
            self.killed = True

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if timeout is not None:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            return ("", "hung")

    hung = _HungCommunicateProc()
    monkeypatch.setattr(converter_mod.time, "time", lambda: 1.0)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: hung)
    with pytest.raises(ProcessError, match="Process hung during final communication"):
        conv._execute_conversion_with_progress(["ffmpeg"], audio, 10.0, False, None)
    assert hung.killed is True

    # 3. Nonzero exit raises ProcessError with stderr context.
    class _FailingProc:
        returncode = 2

        def poll(self) -> int | None:
            return 2

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "Invalid data found when processing input")

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: _FailingProc())
    with pytest.raises(ProcessError, match="return code 2") as exc_info:
        conv._execute_conversion_with_progress(["ffmpeg"], audio, 10.0, False, None)
    assert "Invalid data" in str(exc_info.value.context.get("stderr"))

    # 4. Progress callback ticks during normal polling (with and without duration).
    ticks: list[float] = []

    class _TwoPollProc:
        returncode = 0

        def __init__(self) -> None:
            self._polls = 0

        def poll(self) -> int | None:
            self._polls += 1
            return None if self._polls == 1 else 0

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "")

    tick_times = iter([0.0, 0.0, 2.0, 2.0])
    monkeypatch.setattr(converter_mod.time, "time", lambda: next(tick_times))
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: _TwoPollProc())
    conv._execute_conversion_with_progress(["ffmpeg"], audio, None, False, ticks.append)
    assert ticks == [0.75]


def test_convert_to_wav_cleans_staged_file_on_failure_and_supports_raw_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv = _make_converter(monkeypatch)
    with pytest.raises(AudioFormatError, match="does not exist"):
        conv.convert_to_wav(tmp_path / "missing.mp4")

    source = tmp_path / "input.mp4"
    source.write_bytes(b"mp4")
    monkeypatch.setattr(converter_mod, "get_audio_duration", lambda _p: 12.0)

    # Failure during execution leaves no leftover staged temp file.
    monkeypatch.setattr(
        conv,
        "_execute_conversion_with_progress",
        lambda *_a, **_kw: (_ for _ in ()).throw(ProcessError("boom")),
    )
    with pytest.raises(ProcessError, match="boom"):
        conv.convert_to_wav(source, show_progress=False, normalize=False)
    leftovers = [p for p in tmp_path.iterdir() if p.name.startswith(".input_16k_mono")]
    assert leftovers == []

    # Missing output after execution raises ProcessError.
    def _delete_staged(command: list[str], *_a: object, **_kw: object) -> None:
        Path(command[-1]).unlink(missing_ok=True)

    monkeypatch.setattr(conv, "_execute_conversion_with_progress", _delete_staged)
    with pytest.raises(ProcessError, match="output file not found"):
        conv.convert_to_wav(source, show_progress=False, normalize=False)

    # Raw mode builds command without -af and atomically replaces output.
    captured_cmd: list[str] = []

    def _write_valid_wav(command: list[str], *_a: object, **_kw: object) -> None:
        captured_cmd.extend(command)
        Path(command[-1]).write_bytes(b"RIFF" + b"\x00" * 2048)

    monkeypatch.setattr(conv, "_execute_conversion_with_progress", _write_valid_wav)
    out = conv.convert_to_wav(source, show_progress=False, normalize=False)
    assert out == tmp_path / "input_16k_mono.wav"
    assert out.exists()
    assert "-af" not in captured_cmd


def test_execute_simple_conversion_and_convert_to_mp3_fault_and_reuse_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conv = _make_converter(monkeypatch)
    monkeypatch.setattr(converter_mod, "_show_rich_progress", lambda _req=True: False)
    monkeypatch.setattr(converter_mod.time, "sleep", lambda _s: None)

    with pytest.raises(AudioFormatError, match="does not exist"):
        conv.convert_to_mp3(tmp_path / "missing.wav")

    # Timeout in _execute_simple_conversion kills process.
    class _TimeoutProc:
        returncode = 0
        killed = False

        def poll(self) -> int | None:
            return None

        def kill(self) -> None:
            self.killed = True

    proc = _TimeoutProc()
    times = iter([0.0, 400.0])
    monkeypatch.setattr(converter_mod.time, "time", lambda: next(times))
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: proc)
    with pytest.raises(ProcessError, match="MP3 conversion timed out"):
        conv._execute_simple_conversion(
            ["ffmpeg"], tmp_path / "a.wav", tmp_path / "a.mp3", 10.0, "MP3"
        )
    assert proc.killed is True

    # Hung communicate in _execute_simple_conversion kills process.
    class _HungProc:
        returncode = 0
        killed = False

        def poll(self) -> int | None:
            return 0

        def kill(self) -> None:
            self.killed = True

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if timeout is not None:
                raise subprocess.TimeoutExpired("ffmpeg", timeout)
            return ("", "stuck")

    hung = _HungProc()
    monkeypatch.setattr(converter_mod.time, "time", lambda: 1.0)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: hung)
    with pytest.raises(ProcessError, match="hung during final communication"):
        conv._execute_simple_conversion(
            ["ffmpeg"], tmp_path / "a.wav", tmp_path / "a.mp3", 10.0, "MP3"
        )
    assert hung.killed is True

    # Nonzero return code in _execute_simple_conversion raises ProcessError.
    class _ErrorProc:
        returncode = 1

        def poll(self) -> int | None:
            return 1

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            return ("", "lame encoder error")

    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: _ErrorProc())
    with pytest.raises(ProcessError, match="MP3 conversion failed with return code 1"):
        conv._execute_simple_conversion(
            ["ffmpeg"], tmp_path / "a.wav", tmp_path / "a.mp3", 10.0, "MP3"
        )

    # MP3 input never overwrites itself in place; reuses fresher distinct output.
    mp3_in = tmp_path / "voice.mp3"
    mp3_in.write_bytes(b"ID3" + b"\x00" * 100)
    monkeypatch.setattr(converter_mod, "get_audio_duration", lambda _p: 5.0)
    converted_target = tmp_path / "voice_converted.mp3"
    converted_target.write_bytes(b"ID3" + b"\x00" * 2048)
    os.utime(converted_target, (mp3_in.stat().st_atime + 10, mp3_in.stat().st_mtime + 10))
    assert conv.convert_to_mp3(mp3_in) == converted_target
