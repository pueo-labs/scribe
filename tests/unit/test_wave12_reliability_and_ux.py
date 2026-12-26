"""Regression tests for Wave 12 core reliability fixes and CLI UX refinements."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from docx import Document
from openai import OpenAIError
from rich.console import Console

from scribe.cli.query import run_query
from scribe.core.local_whisper import _silence_marker
from scribe.core.openai_api import OpenAITranscriber
from scribe.core.recording_media import finalize_recording_media
from scribe.core.review_engine import _owned_segment
from scribe.exceptions import ValidationError
from scribe.utils.docx_converter import txt_to_docx
from scribe.utils.notes_generator import NotesGenerator
from scribe.utils.platform import check_disk_space
from scribe.utils.resilience import run_fallback_chain
from scribe.utils.review_checkpoint import verifier_populate_command
from scribe.utils.safe_write import atomic_write
from scribe.utils.unified_progress import UnifiedProgress
from scribe.utils.validation import (
    sanitize_meeting_name,
    validate_port,
    validate_positive_number,
)
from scribe.voice.control import ControlUnreachable, transact
from scribe.voice.overlay import overlay_plain_text
from scribe.voice.setup import download_kokoro_assets


def test_atomic_write_never_double_closes_fd_when_replace_fails(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    close_calls: list[int] = []
    real_close = os.close

    def _spy_close(fd: int) -> None:
        close_calls.append(fd)
        real_close(fd)

    with (
        patch("os.replace", side_effect=OSError("target locked")),
        patch("os.close", side_effect=_spy_close),
        pytest.raises(OSError, match="Failed to write file"),
    ):
        atomic_write(target, "hello")

    # os.fdopen owns and closes fd; os.close must NOT be called again in except/finally
    assert close_calls == []


def test_openai_server_chunking_retry_seeks_file_to_zero(tmp_path: Path) -> None:
    audio = tmp_path / "meeting.mp3"
    audio.write_bytes(b"ID3-synthetic-audio-bytes")

    seen_bytes: list[bytes] = []

    def _fake_create(**params: object) -> object:
        handle = params["file"]
        assert hasattr(handle, "read")
        data = handle.read()
        seen_bytes.append(data)
        if "chunking_strategy" in params:
            raise OpenAIError("chunking_strategy not supported")
        return SimpleNamespace(text="hello world", duration=None)

    transcriber = OpenAITranscriber(api_key="sk-synthetic", model="gpt-4o-transcribe-diarize")
    transcriber.client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=_fake_create))
    )
    out = transcriber.transcribe_with_server_chunking(audio, tmp_path / "meeting.txt")
    assert out.exists()
    assert seen_bytes == [b"ID3-synthetic-audio-bytes", b"ID3-synthetic-audio-bytes"]
    assert "Duration: Unknown" in out.read_text(encoding="utf-8")


def test_silence_marker_continues_past_short_silence_and_handles_leading_zero() -> None:
    # Leading silence at 0.0 (>= 120s) is detected when last_end == 0.0
    leading = _silence_marker([(0.0, 180.0)], 0.0, 200.0)
    assert leading is not None and "3 MINUTES" in leading

    # A 90s silence does not hide a later 180s silence in the same gap
    later = _silence_marker([(10.0, 100.0), (150.0, 330.0)], 0.0, 400.0)
    assert later is not None and "3 MINUTES" in later


def test_docx_converter_ascii_separator_no_duplication_and_silence_marker(tmp_path: Path) -> None:
    txt = tmp_path / "openai.txt"
    txt.write_text(
        "Meeting: Weekly Sync\nDate: 2026-12-07\n"
        + ("-" * 80)
        + "\n[NO AUDIO FOR 3 MINUTES - 00:00:00 to 00:03:00]\n"
        "[00:03:05] Hello team\n",
        encoding="utf-8",
    )
    docx_path = txt_to_docx(txt, title="Custom Title")
    doc = Document(str(docx_path))
    texts = [p.text for p in doc.paragraphs if p.text.strip()]
    assert texts[0] == "Custom Title"
    assert texts.count("[00:03:05] Hello team") == 1
    silence_para = next(p for p in doc.paragraphs if p.text.startswith("[NO AUDIO"))
    assert silence_para.runs[0].italic is True


def test_notes_repair_json_preserves_valid_escaped_quotes() -> None:
    gen = NotesGenerator.__new__(NotesGenerator)
    fenced = '```json\n{"summary": "He said \\"ship it\\"", "items": [1, ],}\n```'
    repaired = gen._repair_json_lenient(fenced)
    parsed = json.loads(repaired)
    assert parsed["summary"] == 'He said "ship it"'
    assert parsed["items"] == [1]


def test_validation_rejects_nan_inf_bool_and_trailing_dot_after_truncation() -> None:
    with pytest.raises(ValidationError, match="finite"):
        validate_positive_number(float("nan"), "timeout")
    with pytest.raises(ValidationError, match="finite"):
        validate_positive_number(float("inf"), "timeout")
    with pytest.raises(ValidationError, match="must be a number"):
        validate_positive_number(True, "timeout")  # type: ignore[arg-type]
    import deal

    with pytest.raises((ValidationError, deal.PreContractError)):
        validate_port(True)  # type: ignore[arg-type]

    dotted = "a" * 99 + ".trailing"
    sanitized = sanitize_meeting_name(dotted)
    assert not sanitized.endswith(".")


def test_check_disk_space_handles_file_and_missing_child_paths(tmp_path: Path) -> None:
    f = tmp_path / "sample.wav"
    f.write_bytes(b"RIFF")
    assert check_disk_space(f, required_gb=0.0) is True
    assert check_disk_space(tmp_path / "not" / "yet" / "created", required_gb=0.0) is True


def test_run_fallback_chain_does_not_swallow_keyboard_interrupt() -> None:
    def _interrupt() -> str:
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        run_fallback_chain([_interrupt, lambda: "fallback"])


def test_review_engine_owned_segment_clamps_inverted_word_timestamps() -> None:
    seg = SimpleNamespace(
        start=1.0,
        end=2.0,
        text="hello",
        words=(SimpleNamespace(start=1.6, end=1.4, word="hello", probability=0.9),),
    )
    owned = _owned_segment(seg, offset=0.0, start=0.0, end=5.0, duration=5.0)
    assert owned is not None
    assert owned.start == 1.6
    assert owned.end == 1.6


def test_finalize_recording_media_unlinks_failed_tmp_mp4_and_avoids_same_file_copy(
    tmp_path: Path,
) -> None:
    mkv = tmp_path / "clip.mkv"
    mkv.write_bytes(b"mkv")

    def _fail_remux(_src: str, dst: str) -> bool:
        Path(dst).write_bytes(b"partial-corrupt")
        return False

    out_mkv = finalize_recording_media(
        str(mkv),
        ".mkv",
        "sync",
        1000.0,
        tmp_path,
        ffmpeg_path_fn=lambda: Path("ffmpeg"),
        remux_fn=_fail_remux,
        safe_filename_fn=lambda _n, _t, ext: f"sync{ext}",
    )
    assert out_mkv.suffix == ".mkv"
    assert not (tmp_path / "sync.mp4").exists()

    # Same-path already finalized does not attempt os.replace/copy2
    mp4 = tmp_path / "already.mp4"
    mp4.write_bytes(b"mp4")
    with patch("os.replace", side_effect=AssertionError("should not replace same file")):
        same = finalize_recording_media(
            str(mp4),
            ".mp4",
            "already",
            1000.0,
            tmp_path,
            safe_filename_fn=lambda _n, _t, ext: f"already{ext}",
        )
    assert same == mp4


def test_unified_progress_preserves_step_description_across_refresh() -> None:
    progress = UnifiedProgress(total_duration=60.0)
    fake_bar = MagicMock()
    progress.progress = fake_bar
    progress.task = MagicMock()

    progress.update_phase("transcribing", 0.2, "Secondary acoustic review")
    progress.refresh()
    last_call = fake_bar.update.call_args_list[-1]
    assert last_call.kwargs["description"] == "Secondary acoustic review"

    # Moving to a new phase resets the sub-step description
    progress.update_phase("finishing", 0.0)
    next_call = fake_bar.update.call_args_list[-1]
    assert next_call.kwargs["description"] == "Finalizing"


def test_verifier_populate_command_uses_the_running_interpreter() -> None:
    cmd = verifier_populate_command("large-v3-turbo")
    assert cmd.startswith(f'"{sys.executable}" -c "')
    assert "download_model('turbo')" in cmd
    assert "python -c" not in cmd or sys.executable.endswith("python")


def test_overlay_offline_state_renders_offline_banner_not_green_mic_off() -> None:
    text = overlay_plain_text(
        {"state": "offline", "status": "Resident voice is not running", "error": "refused"}
    )
    assert "OFFLINE. Resident voice is not running." in text


def test_transact_spawns_owner_when_stale_socket_is_unreachable(tmp_path: Path) -> None:
    sock = tmp_path / "voice-control.sock"
    tok = tmp_path / "voice-control.token"
    sock.write_text("", encoding="utf-8")
    tok.write_text("tok\n", encoding="utf-8")
    spawned: list[bool] = []
    calls = {"n": 0}

    def _fake_send(*_args: object, **_kwargs: object) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ControlUnreachable("voice control is not reachable: connection refused")
        return {"ok": True, "state": "idle"}

    with (
        patch("scribe.voice.control.control_socket_path", return_value=sock),
        patch("scribe.voice.control.control_token_path", return_value=tok),
        patch("scribe.paths.validate_runtime_file"),
        patch("scribe.voice.control.send_command", side_effect=_fake_send),
    ):
        res = transact("STATUS", spawn=lambda: spawned.append(True), timeout=1.0)
    assert res["ok"] is True
    assert spawned == [True]


def test_download_kokoro_assets_redownloads_truncated_file(tmp_path: Path) -> None:
    kokoro_dir = tmp_path / "kokoro"
    kokoro_dir.mkdir(parents=True)
    model_path = kokoro_dir / "kokoro-v1.0.onnx"
    voices_path = kokoro_dir / "voices-v1.0.bin"
    model_path.write_bytes(b"tiny")  # truncated
    voices_path.write_bytes(b"tiny")  # truncated

    downloaded: list[str] = []
    with (
        patch("scribe.voice.setup.kokoro_installed", return_value=True),
        patch("scribe.voice.setup.kokoro_assets_ready", side_effect=[False, True]),
        patch("scribe.voice.setup.kokoro_asset_paths", return_value=(model_path, voices_path)),
        patch(
            "scribe.voice.setup._download_file",
            side_effect=lambda _url, _dest, _c, label: downloaded.append(label),
        ),
    ):
        res = download_kokoro_assets(
            Console(file=io.StringIO(), force_terminal=False), home=tmp_path
        )
    assert res.ok is True
    assert downloaded == ["kokoro-v1.0.onnx", "voices-v1.0.bin"]


def test_query_empty_folder_and_limit_messages_are_actionable(tmp_path: Path) -> None:
    buf = io.StringIO()
    count = run_query(Console(file=buf, force_terminal=False), tmp_path, text="hello")
    assert count == 0
    assert "No structured (.json) transcripts found" in buf.getvalue()
    assert "--folder" in buf.getvalue()


def test_converter_mp3_failure_leaves_no_poisoned_output_cache(tmp_path: Path) -> None:
    from scribe.core.converter import Converter
    from scribe.exceptions import ProcessError

    src = tmp_path / "meeting.wav"
    src.write_bytes(b"RIFF-audio")
    dst = tmp_path / "meeting.mp3"

    conv = Converter.__new__(Converter)
    conv.ffmpeg_path = Path("ffmpeg")
    conv.output_path_factory = None
    with (
        patch.object(
            conv,
            "_execute_simple_conversion",
            side_effect=ProcessError("ffmpeg failed"),
        ),
        pytest.raises(ProcessError, match="ffmpeg failed"),
    ):
        conv.convert_to_mp3(src, output_file=dst)

    assert not dst.exists()
    assert not list(tmp_path.glob("*.tmp.mp3"))


def test_cli_errors_deduplicates_context_and_gives_targeted_hints(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import typer

    from scribe.cli.errors import exit_on_cli_error
    from scribe.exceptions import APIError, DownloadError, GPUError

    with pytest.raises(typer.Exit):
        exit_on_cli_error(
            DownloadError("yt-dlp failed", context={"url": "https://example.com"}),
            log_unexpected=False,
        )
    out = capsys.readouterr().out
    assert out.count("https://example.com") == 1
    assert "--cookies" in out

    with pytest.raises(typer.Exit):
        exit_on_cli_error(GPUError("out of VRAM"), log_unexpected=False)
    assert "SCRIBE_LOCAL_BACKEND=cpu" in capsys.readouterr().out

    with pytest.raises(typer.Exit):
        exit_on_cli_error(APIError("unauthorized"), log_unexpected=False)
    assert "scribe health" in capsys.readouterr().out


def test_downloader_closes_response_when_redirect_target_rejected(tmp_path: Path) -> None:
    from scribe.core.downloader import URLDownloader

    dl = URLDownloader(output_dir=tmp_path)
    closed = {"flag": False}

    class _FakeResp:
        url = "http://127.0.0.1:4455/secret"

        def close(self) -> None:
            closed["flag"] = True

    fake_ydl = SimpleNamespace(urlopen=lambda _req: _FakeResp())
    dl._install_request_guard(fake_ydl)
    with (
        patch("scribe.core.downloader.validate_media_url", side_effect=[None, ValueError("ssrf")]),
        pytest.raises(ValueError, match="ssrf"),
    ):
        fake_ydl.urlopen("https://example.com/video")
    assert closed["flag"] is True


def test_system_provider_key_resolution_and_brief_error_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scribe.cli.system import _brief_error_detail, _resolve_provider_key

    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("SCRIBE_XAI_API_KEY", "xai-synthetic")
    assert _resolve_provider_key("XAI_API_KEY", "SCRIBE_XAI_API_KEY") == "xai-synthetic"

    long_err = RuntimeError("Authentication failed for provider endpoint because token expired")
    detail = _brief_error_detail(long_err)
    assert "token expired" in detail
    assert len(detail) > 30


def test_transcribe_cmd_duration_helper_and_cloud_key_guard() -> None:
    import typer

    from scribe.cli.transcribe_cmd import _format_brief_duration, _require_explicit_cloud_key

    assert _format_brief_duration(None) == ""
    assert _format_brief_duration(12.4) == "12s"
    assert _format_brief_duration(125.0) == "2 min"

    buf = io.StringIO()
    cfg = SimpleNamespace(openai_api_key="", openrouter_api_key="")
    with pytest.raises(typer.Exit) as exc:
        _require_explicit_cloud_key("openai", cfg, Console(file=buf, force_terminal=False))  # type: ignore[arg-type]
    assert exc.value.exit_code == 1
    assert "--method openai" in buf.getvalue()


def test_query_ignores_session_summary_json_in_empty_count(tmp_path: Path) -> None:
    from scribe.cli.query import run_query

    (tmp_path / "meeting_session_summary.json").write_text(
        '{"session_id": "abc", "outcome": "completed"}',
        encoding="utf-8",
    )
    buf = io.StringIO()
    count = run_query(Console(file=buf, force_terminal=False), tmp_path, text="hello")
    assert count == 0
    assert "No structured (.json) transcripts found" in buf.getvalue()
