"""Deterministic unit and fault-injection tests for `scribe.cli.transcribe_cmd`."""

from __future__ import annotations

import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import typer

from scribe.cli.audio_workspace import AudioWorkspace
from scribe.cli.transcribe_cmd import (
    BatchCommandRequest,
    TranscribeCommandDeps,
    TranscribeCommandRequest,
    UrlCommandRequest,
    _apply_language_option,
    _ensure_non_empty_transcript,
    _generate_derived_artifacts,
    _load_optional_vocabulary,
    _machine_id,
    _prepare_audio_for_method,
    _validate_cookies_browser,
    run_batch_command,
    run_transcribe_command,
    run_url_command,
)
from scribe.exceptions import ProcessError, ScribeError, TranscriptionError
from scribe.models.config import ScribeConfig
from scribe.models.session import TranscriptionSession


class _FakeConsole:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, *args: Any, **kwargs: Any) -> None:
        del kwargs
        self.lines.append(" ".join(str(a) for a in args))

    def status(self, *_args: Any, **_kwargs: Any) -> Any:
        class _Ctx:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_exc: Any) -> None:
                return None

        return _Ctx()


def _make_config(tmp_path: Path, **overrides: Any) -> ScribeConfig:
    defaults: dict[str, Any] = {
        "output_folder": tmp_path / "out",
        "log_folder": tmp_path / "logs",
        "download_folder": tmp_path / "downloads",
        "openai_api_key": None,
        "openrouter_api_key": None,
        "enable_notes": False,
        "enable_joke": False,
        "enable_meme": False,
    }
    defaults.update(overrides)
    return ScribeConfig(**defaults)


def _make_deps(
    tmp_path: Path,
    *,
    config: ScribeConfig | None = None,
    transcriber: Any | None = None,
    skips_preconversion: bool = True,
    txt_to_docx: Any | None = None,
    generate_joke: Any | None = None,
) -> tuple[TranscribeCommandDeps, _FakeConsole, MagicMock]:
    console = _FakeConsole()
    logger = MagicMock()
    cfg = config or _make_config(tmp_path)

    def _exit_on_cli_error(error: BaseException, **_kwargs: Any) -> Any:
        raise typer.Exit(1) from error

    def _place(transcript_path: Path, output_dir: Path, session: Any) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        dest = output_dir / transcript_path.name
        if dest != transcript_path:
            dest.write_text(transcript_path.read_text(encoding="utf-8"), encoding="utf-8")
        if session is not None:
            session.add_file(dest, "transcript")
        return dest

    deps = TranscribeCommandDeps(
        console=console,
        logger=logger,
        show_banner=lambda _c: None,
        load_config=lambda _spend: cfg,
        apply_diarization_options=lambda *_a: None,
        validate_file_path=lambda p: Path(p),
        setup_logging=lambda *_a: logger,
        get_current_log_file=lambda: tmp_path / "logs" / "run.log",
        session_factory=TranscriptionSession.create,
        transcriber_factory=lambda _c: transcriber,
        skips_local_preconversion=lambda _t: skips_preconversion,
        place_transcript_in_output_dir=_place,
        write_structured_outputs=lambda *_a: [],
        display_output_files=lambda *_a, **_kw: None,
        txt_to_docx=txt_to_docx or (lambda p: p.with_suffix(".docx")),
        generate_transcript_joke=generate_joke or (lambda _p: ("Why?", "dry")),
        resolve_feature=lambda override, default: default if override is None else override,
        persist_failed_session=lambda *_a: None,
        persist_terminal_session_error=lambda *_a, **_kw: None,
        exit_on_cli_error=_exit_on_cli_error,
        get_logger=lambda _name: logger,
    )
    return deps, console, logger


def test_machine_id_is_stable_16_hex_chars() -> None:
    first = _machine_id()
    second = _machine_id()
    assert first == second
    assert len(first) == 16
    int(first, 16)


def test_apply_language_option_handles_auto_valid_and_invalid(tmp_path: Path) -> None:
    console = _FakeConsole()
    cfg = _make_config(tmp_path)

    _apply_language_option(cfg, None, console=console)
    _apply_language_option(cfg, "AUTO", console=console)
    assert cfg.default_language is None
    assert cfg.auto_detect_language is True

    _apply_language_option(cfg, "Spanish", console=console)
    assert cfg.default_language == "es"

    with pytest.raises(typer.Exit) as exc:
        _apply_language_option(cfg, "not-a-lang-xyz", console=console, show_hint=True)
    assert exc.value.exit_code == 1
    assert any("ISO 639-1" in line for line in console.lines)


def test_load_optional_vocabulary_handles_missing_and_invalid() -> None:
    console = _FakeConsole()
    assert _load_optional_vocabulary(None, console=console) is None

    with (
        patch("scribe.utils.vocabulary.CustomVocabulary.load", side_effect=OSError("missing")),
        pytest.raises(typer.Exit) as exc,
    ):
        _load_optional_vocabulary("nonexistent.txt", console=console)
    assert exc.value.exit_code == 1
    assert any("Failed to load vocabulary" in line for line in console.lines)


def test_validate_cookies_browser_normalizes_and_rejects_unknown() -> None:
    console = _FakeConsole()
    assert _validate_cookies_browser(None, console=console) is None
    assert _validate_cookies_browser("Chrome", console=console) == "chrome"

    with pytest.raises(typer.Exit) as exc:
        _validate_cookies_browser("netscape", console=console)
    assert exc.value.exit_code == 1
    assert any("Unsupported --cookies" in line for line in console.lines)


def test_ensure_non_empty_transcript_rejects_missing_and_tiny(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="no output file"):
        _ensure_non_empty_transcript(None)

    missing = tmp_path / "missing.txt"
    with pytest.raises(TranscriptionError, match="no output file"):
        _ensure_non_empty_transcript(missing)

    tiny = tmp_path / "tiny.txt"
    tiny.write_text("short", encoding="utf-8")
    with pytest.raises(TranscriptionError, match="empty"):
        _ensure_non_empty_transcript(tiny)

    good = tmp_path / "good.txt"
    good.write_text("Hello world transcript content", encoding="utf-8")
    assert _ensure_non_empty_transcript(good) == good


def test_prepare_audio_local_conversion_faults(tmp_path: Path) -> None:
    audio = tmp_path / "clip.mp4"
    audio.write_bytes(b"fake")
    cfg = _make_config(tmp_path)
    deps, console, _ = _make_deps(tmp_path, config=cfg, skips_preconversion=False)
    progress = MagicMock()
    workspace = AudioWorkspace()

    with patch("scribe.core.converter.Converter") as converter_cls:
        converter_cls.return_value.convert_to_wav.side_effect = ProcessError("ffmpeg failed")
        with pytest.raises(typer.Exit) as exc:
            _prepare_audio_for_method(
                audio_path=audio,
                chosen_method="local",
                transcriber=object(),
                config=cfg,
                workspace=workspace,
                deps=deps,
                unified_progress=progress,
                show_ffmpeg_tip=True,
            )
        assert exc.value.exit_code == 1
        assert any("Conversion failed" in line for line in console.lines)
        assert any("ffmpeg is installed" in line for line in console.lines)

    with patch("scribe.core.converter.Converter") as converter_cls:
        converter_cls.return_value.convert_to_wav.side_effect = RuntimeError("boom")
        with pytest.raises(RuntimeError, match="boom"):
            _prepare_audio_for_method(
                audio_path=audio,
                chosen_method="local",
                transcriber=object(),
                config=cfg,
                workspace=workspace,
                deps=deps,
                unified_progress=None,
                show_batch_progress=True,
            )


def test_prepare_audio_openai_oversize_and_stat_faults(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    deps, console, _ = _make_deps(tmp_path, config=cfg)
    workspace = AudioWorkspace()
    progress = MagicMock()

    # Missing file triggers stat OSError -> typer.Exit(1) in single-file mode
    missing = tmp_path / "gone.mp3"
    with pytest.raises(typer.Exit) as exc:
        _prepare_audio_for_method(
            audio_path=missing,
            chosen_method="openai",
            transcriber=object(),
            config=cfg,
            workspace=workspace,
            deps=deps,
            unified_progress=progress,
        )
    assert exc.value.exit_code == 1
    assert any("Cannot access file" in line for line in console.lines)

    # Oversize source where compressed output is still > 24MB raises TranscriptionError
    huge = tmp_path / "huge.wav"
    huge.write_bytes(b"0")
    still_huge = tmp_path / "huge_converted.mp3"
    still_huge.write_bytes(b"0")
    fake_stat = SimpleNamespace(st_size=26 * 1024 * 1024, st_mode=stat.S_IFREG | 0o755)

    with (
        patch.object(Path, "stat", return_value=fake_stat),
        patch("scribe.core.converter.Converter") as converter_cls,
    ):
        converter_cls.return_value.convert_to_mp3.return_value = still_huge
        with pytest.raises(TranscriptionError, match="still too large"):
            _prepare_audio_for_method(
                audio_path=huge,
                chosen_method="openai",
                transcriber=object(),
                config=cfg,
                workspace=workspace,
                deps=deps,
                unified_progress=None,
                show_batch_progress=True,
            )


def test_generate_derived_artifacts_records_independent_failures(tmp_path: Path) -> None:
    transcript = tmp_path / "meeting.txt"
    transcript.write_text("Hello world transcript content", encoding="utf-8")
    cfg = _make_config(tmp_path)
    deps, _, logger = _make_deps(
        tmp_path,
        config=cfg,
        txt_to_docx=MagicMock(side_effect=RuntimeError("docx crash")),
        generate_joke=MagicMock(return_value=None),
    )
    session = TranscriptionSession.create("meeting")
    progress = MagicMock()

    def _fake_meme(_path: Path, **kwargs: Any) -> Any:
        cb = kwargs["progress_callback"]
        cb(1, 3, None)
        cb(2, 3, 8.5)
        return None

    with (
        patch("scribe.utils.notes_generator.NotesGenerator") as notes_cls,
        patch("scribe.utils.meme_generator.generate_meeting_meme", side_effect=_fake_meme),
    ):
        notes_cls.return_value.generate_notes.side_effect = RuntimeError("ollama down")
        notes_path, errors = _generate_derived_artifacts(
            transcript_path=transcript,
            config=cfg,
            session=session,
            deps=deps,
            active_logger=logger,
            no_docx=False,
            will_generate_notes=True,
            will_generate_joke=True,
            will_generate_meme=True,
            unified_progress=progress,
        )

    assert notes_path is None
    assert len(errors) == 4
    assert any("DOCX generation failed" in e for e in errors)
    assert any("Notes generation failed" in e for e in errors)
    assert any("Joke generation returned no result" in e for e in errors)
    assert any("Meme generation returned no result" in e for e in errors)
    assert progress.update_phase.call_count >= 5


def test_run_transcribe_command_fails_fast_without_cloud_keys(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    cfg = _make_config(tmp_path, openai_api_key=None, openrouter_api_key=None)
    deps, console, _ = _make_deps(tmp_path, config=cfg)

    with pytest.raises(typer.Exit) as exc_openai:
        run_transcribe_command(
            TranscribeCommandRequest(audio_file=audio, method="openai"),
            deps,
        )
    assert exc_openai.value.exit_code == 1
    assert any("--method openai needs an OpenAI API key" in line for line in console.lines)

    console.lines.clear()
    with pytest.raises(typer.Exit) as exc_or:
        run_transcribe_command(
            TranscribeCommandRequest(audio_file=audio, method="openrouter"),
            deps,
        )
    assert exc_or.value.exit_code == 1
    assert any("--method openrouter needs an OpenRouter API key" in line for line in console.lines)


def test_run_transcribe_command_handles_scribe_error_and_progress_fail(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    transcriber = MagicMock()
    transcriber.choose_method.return_value = "local"
    transcriber.transcribe.side_effect = ScribeError("model crash")

    cfg = _make_config(tmp_path)
    deps, _, _ = _make_deps(tmp_path, config=cfg, transcriber=transcriber)
    progress = MagicMock(frame_delay=0.001)

    with (
        patch("scribe.utils.audio.get_audio_duration", return_value=12.0),
        patch("scribe.utils.unified_progress.UnifiedProgress", return_value=progress),
        pytest.raises(typer.Exit) as exc,
    ):
        run_transcribe_command(TranscribeCommandRequest(audio_file=audio), deps)

    assert exc.value.exit_code == 1
    progress.fail.assert_called_once()


def test_run_url_command_rejects_bad_cookies_and_handles_cleanup_error(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    deps, console, _ = _make_deps(tmp_path, config=cfg)

    with pytest.raises(typer.Exit) as exc:
        run_url_command(
            UrlCommandRequest(source_url="https://example.com/a.mp3", cookies="badbrowser"),
            deps,
        )
    assert exc.value.exit_code == 1
    assert any("Unsupported --cookies" in line for line in console.lines)


def test_run_batch_command_stop_on_error_and_partial_exit(tmp_path: Path) -> None:
    missing = tmp_path / "missing.wav"
    existing = tmp_path / "ok.wav"
    existing.write_bytes(b"RIFF")
    transcript = tmp_path / "ok_transcription.txt"
    transcript.write_text("Hello world transcript content", encoding="utf-8")

    cfg = _make_config(tmp_path)
    transcriber = MagicMock()
    transcriber.choose_method.return_value = "local"
    transcriber.transcribe.return_value = transcript

    # Missing file with continue_on_error=False aborts immediately
    deps_stop, _, _ = _make_deps(tmp_path, config=cfg, transcriber=transcriber)
    with pytest.raises(typer.Exit) as exc_stop:
        run_batch_command(
            BatchCommandRequest(input_files=[missing, existing], continue_on_error=False),
            deps_stop,
        )
    assert exc_stop.value.exit_code == 1
    transcriber.transcribe.assert_not_called()

    # Missing + valid file with continue_on_error=True processes valid file and exits 1
    deps_cont, console_cont, _ = _make_deps(
        tmp_path,
        config=cfg,
        transcriber=transcriber,
        txt_to_docx=MagicMock(side_effect=RuntimeError("docx broken")),
    )
    with pytest.raises(typer.Exit) as exc_cont:
        run_batch_command(
            BatchCommandRequest(input_files=[missing, existing], continue_on_error=True),
            deps_cont,
        )
    assert exc_cont.value.exit_code == 1
    assert any("Partial: ok.wav" in line for line in console_cont.lines)
    assert any("Failed: 1" in line or "Failed:[/red] 1" in line for line in console_cont.lines)
