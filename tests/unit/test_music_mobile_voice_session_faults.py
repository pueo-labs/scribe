"""Deterministic fault-injection tests for music_detection, cli.mobile, and cli.voice_session."""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from rich.console import Console
from typer.testing import CliRunner

from scribe.cli import mobile as mobile_cli
from scribe.cli import voice_session
from scribe.exceptions import ValidationError
from scribe.utils.music_detection import (
    MusicDetector,
    _compute_chroma_peak_ratio,
    _compute_onset_periodicity_numpy,
    _compute_spectral_flatness_numpy,
    detect_key_mode,
)

# -- music_detection --


def test_music_detection_pure_numpy_edge_cases() -> None:
    # detect_key_mode invalid shapes, flat/NaN inputs
    assert detect_key_mode(np.zeros((10, 4))) == ("Unknown", 0.0)
    assert detect_key_mode(np.zeros((12, 0))) == ("Unknown", 0.0)
    assert detect_key_mode(np.ones((12, 4))) == ("Unknown", 0.0)
    nan_chroma = np.zeros((12, 4))
    nan_chroma[0, 0] = np.nan
    assert detect_key_mode(nan_chroma) == ("Unknown", 0.0)

    # _compute_chroma_peak_ratio invalid shape, zero/NaN energy, valid peak
    assert _compute_chroma_peak_ratio(np.zeros((5, 2))) == 0.0
    assert _compute_chroma_peak_ratio(np.zeros((12, 4))) == 0.0
    assert _compute_chroma_peak_ratio(nan_chroma) == 0.0
    spiky = np.zeros((12, 2))
    spiky[0, :] = 12.0
    assert _compute_chroma_peak_ratio(spiky) == pytest.approx(12.0)

    # _compute_spectral_flatness_numpy silence, tonal sine wave, and silent chunk skip
    assert _compute_spectral_flatness_numpy(np.array([], dtype=np.float64)) == 1.0
    assert _compute_spectral_flatness_numpy(np.zeros(1024, dtype=np.float64)) == 1.0
    t = np.linspace(0, 0.25, 4096, endpoint=False)
    sine = np.sin(2 * np.pi * 440.0 * t)
    assert _compute_spectral_flatness_numpy(sine) < 0.05
    # Signal with silent leading frames and active tail exercises arith_mean <= 1e-20 continue
    mixed = np.concatenate([np.zeros(4096), sine])
    assert _compute_spectral_flatness_numpy(mixed) < 0.1

    # _compute_onset_periodicity_numpy short, flat, zero-autocorr, and periodic impulses
    assert _compute_onset_periodicity_numpy(np.array([1.0, 2.0])) == 0.0
    assert _compute_onset_periodicity_numpy(np.ones(16)) == 0.0
    periodic = np.zeros(64)
    periodic[::8] = 1.0
    assert _compute_onset_periodicity_numpy(periodic) > 2.0


def test_music_detector_extract_metadata_fallbacks_and_errors(tmp_path: Path) -> None:
    detector = MusicDetector()
    y = np.sin(2 * np.pi * 440.0 * np.linspace(0, 1.0, 22050, endpoint=False))

    # 1. Alternative tempo out-of-range + missing tempogram/spectral_flatness + key failure
    fake_librosa_alt = SimpleNamespace(
        onset=SimpleNamespace(onset_strength=lambda **_kw: np.tile([1.0, 0.0, 0.0, 0.0], 8)),
        beat=SimpleNamespace(beat_track=lambda **_kw: (np.array([10.0]), np.array([]))),
        feature=SimpleNamespace(
            tempo=lambda **_kw: np.array([300.0]),
            chroma_cqt=MagicMock(side_effect=RuntimeError("cqt failed")),
            rms=lambda **_kw: np.array([[0.2, 0.4]]),
            spectral_centroid=lambda **_kw: np.array([[1500.0]]),
            zero_crossing_rate=lambda _y: np.array([[0.05]]),
        ),
        effects=SimpleNamespace(hpss=lambda sig: (sig * 0.6, sig * 0.5)),
    )
    with patch.dict("sys.modules", {"librosa": fake_librosa_alt}):
        meta = detector._extract_metadata(y, 22050, 1.0)
    assert meta["tempo"] == 0
    assert meta["beat_count"] == 0
    assert meta["key"] == "Unknown"
    assert set(meta["characteristics"]) == {"percussion-heavy", "melodic"}
    assert meta["technical"]["tempogram_ratio"] > 0.0
    assert meta["technical"]["spectral_flatness"] < 0.05

    # 2. Empty alternative tempo array + feature extraction exception defaults
    fake_librosa_err = SimpleNamespace(
        onset=SimpleNamespace(onset_strength=lambda **_kw: np.zeros(8)),
        beat=SimpleNamespace(beat_track=lambda **_kw: (0.0, np.array([]))),
        feature=SimpleNamespace(
            tempo=lambda **_kw: np.array([]),
            chroma_cqt=lambda **_kw: np.ones((12, 4)),
            rms=MagicMock(side_effect=RuntimeError("rms boom")),
        ),
        effects=SimpleNamespace(hpss=lambda sig: (sig, sig)),
    )
    with patch.dict("sys.modules", {"librosa": fake_librosa_err}):
        meta_err = detector._extract_metadata(y, 22050, 1.0)
    assert meta_err["tempo"] == 0
    assert meta_err["energy"] == 0
    assert meta_err["characteristics"] == []
    assert meta_err["technical"] == {}

    # 3. Tempo exception inside _extract_metadata
    fake_librosa_tempo_boom = SimpleNamespace(
        onset=SimpleNamespace(onset_strength=MagicMock(side_effect=RuntimeError("onset boom"))),
        beat=SimpleNamespace(),
        feature=SimpleNamespace(
            chroma_cqt=lambda **_kw: np.ones((12, 4)),
            rms=MagicMock(side_effect=RuntimeError("rms boom")),
        ),
        effects=SimpleNamespace(),
    )
    with patch.dict("sys.modules", {"librosa": fake_librosa_tempo_boom}):
        meta_tempo_err = detector._extract_metadata(y, 22050, 1.0)
    assert meta_tempo_err["tempo"] == 0

    # 4. analyze_music generic runtime exception delegates to _fallback_analysis
    audio = tmp_path / "song.wav"
    audio.write_bytes(b"RIFF")
    fake_librosa_load_err = SimpleNamespace(load=MagicMock(side_effect=RuntimeError("decode err")))
    with (
        patch.dict("sys.modules", {"librosa": fake_librosa_load_err}),
        patch.object(detector, "_fallback_analysis", return_value={"is_music": False}) as fb,
    ):
        assert detector.analyze_music(audio) == {"is_music": False}
    fb.assert_called_once_with(audio)


# -- cli.mobile --


def test_mobile_cli_cleanup_error_scribe_error_unexpected_error_and_main(tmp_path: Path) -> None:
    audio = tmp_path / "note.mp4"
    audio.write_bytes(b"data")
    mp3 = tmp_path / "note.mp3"
    mp3.write_bytes(b"mp3")
    transcript = tmp_path / "note.txt"
    transcript.write_text("hi", encoding="utf-8")

    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False)
    fake_cfg = SimpleNamespace(
        openai_api_key="sk-synthetic",
        openai_model="gpt-4o-mini-transcribe",
        log_folder=tmp_path,
        keep_intermediate_files=False,
    )

    # Cleanup unlink OSError is caught and reported without failing
    with (
        patch.object(mobile_cli, "console", test_console),
        patch.object(mobile_cli, "ScribeConfig", return_value=fake_cfg),
        patch.object(mobile_cli, "validate_file_path", return_value=audio),
        patch.object(mobile_cli, "setup_logging"),
        patch.object(mobile_cli, "Converter") as mock_conv,
        patch.object(mobile_cli, "OpenAITranscriber") as mock_tr,
        patch.object(mobile_cli, "open_file_with_default_app", return_value=False),
        patch.object(Path, "unlink", side_effect=OSError("locked")),
    ):
        mock_conv.return_value.convert_to_mp3.return_value = mp3
        mock_tr.return_value.transcribe.return_value = transcript
        mobile_cli.mobile_transcribe(str(audio))
    assert "Could not delete" in buf.getvalue()

    # ScribeError with context exits 1 and prints context
    err_buf = io.StringIO()
    with (
        patch.object(mobile_cli, "console", Console(file=err_buf, force_terminal=False)),
        patch.object(
            mobile_cli,
            "ScribeConfig",
            side_effect=ValidationError("bad config", context={"field": "api_key"}),
        ),
        pytest.raises(SystemExit) as exc_info,
    ):
        mobile_cli.mobile_transcribe(str(audio))
    assert exc_info.value.code == 1
    assert "Context:" in err_buf.getvalue()

    # Unexpected exception exits 1
    unexp_buf = io.StringIO()
    with (
        patch.object(mobile_cli, "console", Console(file=unexp_buf, force_terminal=False)),
        patch.object(mobile_cli, "ScribeConfig", side_effect=RuntimeError("boom")),
        pytest.raises(SystemExit) as exc_info2,
    ):
        mobile_cli.mobile_transcribe(str(audio))
    assert exc_info2.value.code == 1
    assert "Unexpected error:" in unexp_buf.getvalue()

    # main() without args exits 1 with usage; with arg delegates to mobile_transcribe
    usage_buf = io.StringIO()
    with (
        patch.object(mobile_cli, "console", Console(file=usage_buf, force_terminal=False)),
        patch.object(sys, "argv", ["mobile"]),
        pytest.raises(SystemExit) as exc_usage,
    ):
        mobile_cli.main()
    assert exc_usage.value.code == 1
    assert "Usage:" in usage_buf.getvalue()

    with (
        patch.object(sys, "argv", ["mobile", "clip.mp4"]),
        patch.object(mobile_cli, "mobile_transcribe") as mock_run,
    ):
        mobile_cli.main()
    mock_run.assert_called_once_with("clip.mp4")


# -- cli.voice_session --


def test_voice_session_spawn_print_commands_and_helpers(tmp_path: Path) -> None:
    # _spawn_owner Windows and POSIX branches
    with patch.object(os, "name", "nt"), patch("subprocess.Popen") as mock_popen:
        voice_session._spawn_owner()
    assert "creationflags" in mock_popen.call_args.kwargs

    with patch.object(os, "name", "posix"), patch("subprocess.Popen") as mock_popen:
        voice_session._spawn_owner()
    assert mock_popen.call_args.kwargs.get("start_new_session") is True

    # _print_response truncates long transcripts, shows error, and falls back when empty
    buf = io.StringIO()
    with patch.object(voice_session, "console", Console(file=buf, force_terminal=False)):
        voice_session._print_response({"ok": False, "transcript": "a" * 300, "error": "mic lost"})
    out = buf.getvalue()
    assert "failed" in out
    assert "..." in out
    assert "mic lost" in out

    # Typer command dispatch (dictate, cancel, copy, insert, read, status, stop, overlay, check, omarchy-*)
    runner = CliRunner()
    for subcmd, expected_cmd, expected_auto in [
        ("dictate", "DICTATE", True),
        ("cancel", "CANCEL", True),
        ("copy", "COPY", True),
        ("insert", "INSERT", True),
        ("read", "READ", True),
        ("status", "STATUS", True),
        ("stop", "STOP", False),
    ]:
        with patch.object(
            voice_session,
            "_transact",
            return_value={"ok": True, "state": "idle", "status": "ready"},
        ) as mock_tx:
            res = runner.invoke(voice_session.voice_app, [subcmd])
        assert res.exit_code == 0, res.output
        mock_tx.assert_called_once_with(expected_cmd, autostart=expected_auto)

    # overlay command wires fetch/send callbacks into run_overlay
    def _fake_overlay(_console: Any, fetch: Any, send: Any, *, once: bool) -> int:
        assert once is True
        fetch()
        send("CANCEL")
        return 0

    with (
        patch("scribe.voice.overlay.run_overlay", side_effect=_fake_overlay),
        patch.object(voice_session, "_transact", return_value={"ok": True}) as mock_tx,
    ):
        res_ov = runner.invoke(voice_session.voice_app, ["overlay", "--once"])
    assert res_ov.exit_code == 0
    assert [c.args[0] for c in mock_tx.call_args_list] == ["STATUS", "CANCEL"]

    with patch.object(voice_session, "run_voice_check", return_value=0) as mock_chk:
        assert runner.invoke(voice_session.voice_app, ["check"]).exit_code == 0
    mock_chk.assert_called_once()

    with patch.object(voice_session, "run_omarchy_install", return_value=0) as mock_inst:
        assert runner.invoke(voice_session.voice_app, ["omarchy-install", "--force"]).exit_code == 0
    mock_inst.assert_called_once()

    with patch.object(voice_session, "run_omarchy_remove", return_value=0) as mock_rem:
        assert runner.invoke(voice_session.voice_app, ["omarchy-remove", "--force"]).exit_code == 0
    mock_rem.assert_called_once()

    # Non-Linux guard on omarchy install/remove returns 2
    guard_buf = io.StringIO()
    guard_console = Console(file=guard_buf, force_terminal=False)
    with patch.object(sys, "platform", "win32"):
        assert voice_session.run_omarchy_install(guard_console, force=False) == 2
        assert voice_session.run_omarchy_remove(guard_console, force=False) == 2

    # _read_if_file reads existing file
    sample_file = tmp_path / "bindings.lua"
    sample_file.write_text("-- hypr", encoding="utf-8")
    assert voice_session._read_if_file(sample_file) == "-- hypr"

    # _announce_microphone handles OSError on first tool and nonzero on second, then succeeds
    with (
        patch("scribe.paths.state_dir", return_value=tmp_path),
        patch("scribe.voice.control.restrict_private"),
        patch(
            "subprocess.run",
            side_effect=[OSError("missing"), subprocess.CompletedProcess(["notify-send"], 0)],
        ),
    ):
        voice_session._announce_microphone(True)
    assert (tmp_path / "voice-status.txt").read_text(encoding="utf-8") == "MICROPHONE ON\n"

    # _hyprland_inserter wraps subprocess run & capture including TimeoutExpired/OSError
    captured_callbacks: dict[str, Any] = {}

    def _capture_inserter(**kwargs: Any) -> Any:
        captured_callbacks.update(kwargs)
        return lambda text: f"inserted:{text}"

    with patch("scribe.voice.wayland_paste.make_hyprland_inserter", side_effect=_capture_inserter):
        inserter = voice_session._hyprland_inserter()
    assert inserter("hi") == "inserted:hi"

    with patch("subprocess.run", return_value=subprocess.CompletedProcess(["cmd"], 0)):
        assert captured_callbacks["run"](["cmd"]) == 0
    with patch("subprocess.run", side_effect=OSError("no binary")):
        assert captured_callbacks["run"](["cmd"]) == 1

    with patch(
        "subprocess.run",
        return_value=subprocess.CompletedProcess(["hyprctl"], 0, stdout='{"class": "kitty"}'),
    ):
        assert captured_callbacks["read_class"]() == "kitty"
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(["hyprctl"], 2)):
        assert captured_callbacks["read_class"]() == ""
