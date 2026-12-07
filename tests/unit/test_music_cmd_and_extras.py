"""Deterministic unit and fault-injection tests for music_cmd and extras_cmd."""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import typer
from rich.console import Console
from typer.testing import CliRunner

from scribe.cli import main as cli_main
from scribe.cli.artifacts import MusicResult
from scribe.cli.extras_cmd import (
    ExtrasCommandDeps,
    run_compare_command,
    run_joke_command,
    run_meme_command,
    run_notes_command,
    run_notes_comparison,
    run_vocab_command,
)
from scribe.cli.music_cmd import (
    MusicCommandDeps,
    MusicCommandRequest,
    cleanup_music_intermediates,
    collect_music_inputs,
    extract_transcript_body,
    is_lyrics_hallucination,
    is_segment_hallucination,
    run_music_command,
)
from scribe.exceptions import ScribeError, TranscriptionError
from scribe.models.session import TranscriptionSession

runner = CliRunner()


def _recording_console() -> Console:
    return Console(record=True, width=120, force_terminal=False)


def test_extract_transcript_body_strips_header_and_handles_plain_text() -> None:
    divider = "─" * 80
    assert (
        extract_transcript_body(f"Header\n{divider}\nLine one\nLine two\n") == "Line one\nLine two"
    )
    assert extract_transcript_body("─ short divider only") == "─ short divider only"
    assert extract_transcript_body("  Plain lyrics  ") == "Plain lyrics"


def test_hallucination_classifiers_separate_watermarks_from_real_lyrics() -> None:
    assert is_segment_hallucination("Thanks for watching!")
    assert is_segment_hallucination("Suscríbete al canal")
    assert not is_segment_hallucination("Sunlight across the harbor waves")

    assert is_lyrics_hallucination("Thank you for watching")
    assert is_lyrics_hallucination("two words")
    assert is_lyrics_hallucination("Short line thanks for watching")
    assert not is_lyrics_hallucination(
        "First verse rises over morning rain\nSecond line carries home"
    )


def test_collect_music_inputs_filters_intermediates_and_honors_stop_on_error(
    tmp_path: Path,
) -> None:
    console = _recording_console()
    missing = tmp_path / "missing.mp3"
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    with pytest.raises(typer.Exit) as exc_info:
        collect_music_inputs([missing], continue_on_error=False, console=console)
    assert exc_info.value.exit_code == 1

    with pytest.raises(typer.Exit) as exc_info:
        collect_music_inputs([empty_dir], continue_on_error=False, console=console)
    assert exc_info.value.exit_code == 1

    album = tmp_path / "album"
    album.mkdir()
    real_track = album / "song.mp3"
    real_track.write_bytes(b"mp3")
    (album / "song_vocals.wav").write_bytes(b"wav")
    (album / "song_16k_mono.wav").write_bytes(b"wav")
    direct_vocals = album / "direct_vocals.wav"
    direct_vocals.write_bytes(b"wav")
    (album / "cover.jpg").write_bytes(b"jpg")

    files, results = collect_music_inputs(
        [missing, empty_dir, album, direct_vocals],
        continue_on_error=True,
        console=console,
    )
    assert files == [real_track]
    assert len(results) == 2
    assert results[0]["error"] == "Path not found"
    assert results[1]["error"] == "No supported audio files found"


def test_cleanup_music_intermediates_preserves_final_files_and_records_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_path = tmp_path / "song.mp3"
    audio_path.write_bytes(b"audio")
    lyrics_path = tmp_path / "song_lyrics.txt"
    lyrics_path.write_text("lyrics", encoding="utf-8")
    transient = tmp_path / "seg1.txt"
    transient.write_text("tmp", encoding="utf-8")
    locked_vocals = tmp_path / "song_vocals.wav"
    locked_vocals.write_bytes(b"vocals")
    slice_dir = tmp_path / "slices"
    slice_dir.mkdir()
    slice_file = slice_dir / "slice0.wav"
    slice_file.write_bytes(b"slice")

    session = TranscriptionSession.create("song")
    session.add_file(slice_file, "slice")

    original_unlink = Path.unlink

    def flaky_unlink(self: Path, *args: object, **kwargs: object) -> None:
        if self == locked_vocals:
            raise OSError("file busy")
        original_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", flaky_unlink)
    terminal_result: MusicResult = {
        "file": audio_path.name,
        "status": "success",
        "lyrics": lyrics_path,
    }

    errors = cleanup_music_intermediates(
        audio_path=audio_path,
        terminal_result=terminal_result,
        transient_outputs=[transient, audio_path, lyrics_path],
        vocals_path=locked_vocals,
        slice_dir=slice_dir,
        session=session,
        logger=logging.getLogger("test.music.cleanup"),
    )

    assert audio_path.exists()
    assert lyrics_path.exists()
    assert not transient.exists()
    assert not slice_dir.exists()
    assert any("file busy" in err for err in errors)


def test_run_music_command_handles_invalid_language_and_non_music_stop_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = _recording_console()
    track = tmp_path / "speech.mp3"
    track.write_bytes(b"data")
    cfg = SimpleNamespace(
        default_model="large-v3",
        transcription_quality="max",
        verification_policy="off",
        verification_model=None,
        default_language=None,
        auto_detect_language=True,
        log_folder=tmp_path / "logs",
        output_folder=tmp_path / "out",
    )
    cfg.log_folder.mkdir()
    cfg.output_folder.mkdir()

    deps = MusicCommandDeps(
        console=console,
        load_config=lambda _spend: cfg,
        setup_logging=lambda _name, _dir: logging.getLogger("test.music"),
        get_current_log_file=lambda: None,
        session_factory=TranscriptionSession.create,
        transcriber_factory=lambda _cfg: MagicMock(),
        persist_music_session=lambda _s, _r, _d: None,
        exit_on_cli_error=lambda exc, **_kw: (_ for _ in ()).throw(exc),
    )

    with pytest.raises(typer.Exit) as bad_lang:
        run_music_command(MusicCommandRequest(audio_files=[track], language="not-a-lang-999"), deps)
    assert bad_lang.value.exit_code == 1
    assert "Invalid language code" in console.export_text()

    monkeypatch.setattr("scribe.utils.audio.get_audio_duration", lambda _p: 45.0)
    monkeypatch.setattr("scribe.utils.audio.format_duration", lambda _d: "0:45")

    class _RejectDetector:
        def analyze_music(self, _p: Path) -> dict[str, object]:
            return {"is_music": False, "reason": "spoken lecture", "metadata": {}}

    monkeypatch.setattr("scribe.utils.music_detection.MusicDetector", _RejectDetector)

    with pytest.raises(typer.Exit) as not_music_exit:
        run_music_command(
            MusicCommandRequest(audio_files=[track], language="auto", continue_on_error=False),
            deps,
        )
    assert not_music_exit.value.exit_code == 1
    output = console.export_text()
    assert "not music" in output
    assert "spoken lecture" in output


def test_run_music_command_full_fallback_and_partial_segment_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = _recording_console()
    track = tmp_path / "ballad.mp3"
    track.write_bytes(b"audio")
    cfg = SimpleNamespace(
        default_model="large-v3",
        transcription_quality="max",
        verification_policy="off",
        verification_model=None,
        default_language=None,
        auto_detect_language=True,
        log_folder=tmp_path / "logs",
        output_folder=tmp_path / "out",
    )
    cfg.log_folder.mkdir()
    cfg.output_folder.mkdir()

    monkeypatch.setattr("scribe.utils.audio.get_audio_duration", lambda _p: 90.0)
    monkeypatch.setattr("scribe.utils.audio.format_duration", lambda _d: "1:30")

    class _MusicDetector:
        def analyze_music(self, _p: Path) -> dict[str, object]:
            return {"is_music": True, "metadata": {"tempo": 120.0, "key": "C major"}}

    monkeypatch.setattr("scribe.utils.music_detection.MusicDetector", _MusicDetector)
    monkeypatch.setattr(
        "scribe.utils.source_separation.separate_vocals",
        lambda _p: (_ for _ in ()).throw(RuntimeError("demucs missing")),
    )
    monkeypatch.setattr(
        "scribe.utils.vad.detect_vocal_segments",
        lambda _p: [{"start": 0.0, "end": 5.0}, {"start": 6.0, "end": 12.0}],
    )

    def _fake_slice(_vocals: Path, _segs: list[dict[str, float]], slice_dir: Path) -> list[Path]:
        s1 = slice_dir / "seg1.wav"
        s2 = slice_dir / "seg2.wav"
        s1.write_bytes(b"s1")
        s2.write_bytes(b"s2")
        return [s1, s2]

    monkeypatch.setattr("scribe.utils.audio_slicer.slice_audio_by_segments", _fake_slice)

    call_index = 0

    class _PartialTranscriber:
        def transcribe(self, slice_path: Path, **_kwargs: object) -> Path:
            nonlocal call_index
            call_index += 1
            if call_index == 1:
                out_txt = slice_path.with_suffix(".txt")
                out_txt.write_text(
                    "Morning light shines across the quiet valley road", encoding="utf-8"
                )
                return out_txt
            raise TranscriptionError("segment timeout")

    persisted: list[MusicResult] = []
    deps = MusicCommandDeps(
        console=console,
        load_config=lambda _spend: cfg,
        setup_logging=lambda _name, _dir: logging.getLogger("test.music.partial"),
        get_current_log_file=lambda: None,
        session_factory=TranscriptionSession.create,
        transcriber_factory=lambda _cfg: _PartialTranscriber(),
        persist_music_session=lambda _s, result, _d: persisted.append(dict(result)) or None,
        exit_on_cli_error=lambda exc, **_kw: (_ for _ in ()).throw(exc),
    )

    with pytest.raises(typer.Exit) as partial_exit:
        run_music_command(MusicCommandRequest(audio_files=[track]), deps)
    assert partial_exit.value.exit_code == 1
    assert persisted[-1]["status"] == "partial"
    assert (tmp_path / "ballad_lyrics.txt").exists()
    assert "PARTIAL" in console.export_text()


def test_extras_commands_preserve_clean_typer_exit_without_unexpected_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: meme, notes, and compare must not route typer.Exit through exit_on_cli_error."""
    bad_file = tmp_path / "clip.mp4"
    bad_file.write_bytes(b"mp4")
    console = _recording_console()
    unexpected_calls: list[BaseException] = []

    def _record_unexpected(exc: BaseException, **_kw: object) -> None:
        unexpected_calls.append(exc)
        raise typer.Exit(99)

    deps = ExtrasCommandDeps(
        console=console,
        show_banner=lambda _c: None,
        config_factory=lambda: SimpleNamespace(notes_model=None),
        generate_transcript_joke=lambda *_a, **_kw: None,
        exit_on_cli_error=_record_unexpected,  # type: ignore[arg-type]
    )

    for call in (
        lambda: run_joke_command(
            bad_file, spice=None, archetype=None, provider=None, bakeoff=None, deps=deps
        ),
        lambda: run_meme_command(
            bad_file,
            output=None,
            spice=None,
            show_reasoning=False,
            provider=None,
            bakeoff=None,
            deps=deps,
        ),
        lambda: run_notes_command(
            bad_file,
            output=None,
            model=None,
            provider=None,
            compare=None,
            judge=None,
            evidence=False,
            deps=deps,
        ),
        lambda: run_compare_command(bad_file, providers="smart", judge="auto", deps=deps),
    ):
        with pytest.raises(typer.Exit) as exc_info:
            call()
        assert exc_info.value.exit_code == 1

    assert unexpected_calls == []


def test_joke_bakeoff_fallback_and_meme_output_move_and_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript = tmp_path / "meeting.txt"
    transcript.write_text("Alice: We shipped the release on time.", encoding="utf-8")
    console = _recording_console()
    deps = ExtrasCommandDeps(
        console=console,
        show_banner=lambda _c: None,
        config_factory=lambda: SimpleNamespace(notes_model=None),
        generate_transcript_joke=lambda _p, _cfg, **_kw: ("Fallback joke!", "wit"),
        exit_on_cli_error=lambda exc, **_kw: (_ for _ in ()).throw(exc),
    )

    monkeypatch.setattr(
        "scribe.utils.joke_bakeoff.run_joke_bakeoff",
        lambda _text, _cfg: (_ for _ in ()).throw(RuntimeError("all judges offline")),
    )
    run_joke_command(
        transcript, spice=99, archetype="trickster", provider="openai", bakeoff=True, deps=deps
    )
    joke_out = console.export_text()
    assert "Invalid spice level 99" in joke_out
    assert "Bake-off failed" in joke_out
    assert "Fallback joke!" in joke_out

    generated_png = tmp_path / "generated.png"
    generated_png.write_bytes(b"png")
    target_png = tmp_path / "custom_meme.png"
    monkeypatch.setattr(
        "scribe.utils.meme_generator.generate_meeting_meme",
        lambda *_a, **_kw: {
            "final_path": generated_png,
            "attempts": [
                {"attempt": 1, "score": 6.5, "path": generated_png},
                {"attempt": 2, "score": None, "path": target_png},
            ],
        },
    )
    run_meme_command(
        transcript,
        output=target_png,
        spice=20,
        show_reasoning=True,
        provider="openai",
        bakeoff=False,
        deps=deps,
    )
    assert target_png.exists()
    meme_out = console.export_text()
    assert "Invalid spice level 20" in meme_out
    assert "All Attempts:" in meme_out


def test_notes_comparison_no_specs_and_mixed_results_and_vocab_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript = tmp_path / "notes.md"
    transcript.write_text("# Meeting\nAgreed on launch plan.", encoding="utf-8")
    console = _recording_console()

    monkeypatch.setattr("scribe.utils.notes_eval.detect_availability", lambda: SimpleNamespace())
    monkeypatch.setattr(
        "scribe.utils.notes_eval.resolve_compare_plan", lambda _p, _j, _a: ([], None)
    )

    with pytest.raises(typer.Exit) as empty_exit:
        run_notes_comparison(transcript, "smart", "auto", console=console)
    assert empty_exit.value.exit_code == 1
    assert "nothing to compare" in console.export_text()

    monkeypatch.setattr(
        "scribe.utils.notes_eval.resolve_compare_plan",
        lambda _p, _j, _a: (["ollama:llama3", "openai"], None),
    )
    monkeypatch.setattr(
        "scribe.utils.notes_eval.run_notes_eval",
        lambda _text, _specs, **_kw: [
            SimpleNamespace(spec="ollama:llama3", ok=True, error=None),
            SimpleNamespace(spec="openai", ok=False, error="timeout"),
        ],
    )
    monkeypatch.setattr("scribe.utils.notes_eval.format_scorecard", lambda _r: "SCORECARD")
    monkeypatch.setattr("scribe.utils.notes_eval.summarize_verdict", lambda _r: "ollama wins")

    run_notes_comparison(transcript, "all", "none", console=console)
    cmp_out = console.export_text()
    assert "shape only; factual quality not assessed" in cmp_out
    assert "SCORECARD" in cmp_out
    assert "ollama wins" in cmp_out
    assert "openai failed: timeout" in cmp_out

    vocab_console = _recording_console()
    run_vocab_command(None, console=vocab_console)
    assert "glossaries" in vocab_console.export_text()

    with pytest.raises(typer.Exit) as missing_vocab:
        run_vocab_command("does_not_exist_glossary_xyz", console=vocab_console)
    assert missing_vocab.value.exit_code == 1


def test_clean_cli_exits_cleanly_on_runtime_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    monkeypatch.setattr(
        "scribe.cli.media.clean_media",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ffmpeg failed")),
    )
    result = runner.invoke(cli_main.app, ["clean", str(audio)])
    assert result.exit_code == 1
    assert "ffmpeg failed" in result.output


def test_compare_cli_rejects_unsupported_extension_cleanly(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")
    result = runner.invoke(cli_main.app, ["compare", str(audio)])
    assert result.exit_code == 1
    assert "Unexpected error" not in result.output


def test_notes_command_propagates_scribe_error_through_cli_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transcript = tmp_path / "meeting.txt"
    transcript.write_text("Hello team.", encoding="utf-8")
    recorded: list[tuple[BaseException, bool]] = []

    def _capture(exc: BaseException, *, log_unexpected: bool = True, **_kw: object) -> None:
        recorded.append((exc, log_unexpected))
        raise typer.Exit(1)

    deps = ExtrasCommandDeps(
        console=_recording_console(),
        show_banner=lambda _c: None,
        config_factory=lambda: SimpleNamespace(notes_model="llama3"),
        generate_transcript_joke=lambda *_a, **_kw: None,
        exit_on_cli_error=_capture,  # type: ignore[arg-type]
    )

    class _FailingNotesGen:
        def __init__(self, **_kw: object) -> None:
            pass

        def generate_notes(self, *_a: object, **_kw: object) -> Path:
            raise ScribeError("provider unavailable")

    monkeypatch.setattr("scribe.utils.notes_generator.NotesGenerator", _FailingNotesGen)
    with pytest.raises(typer.Exit) as exc_info:
        run_notes_command(
            transcript,
            output=None,
            model=None,
            provider="ollama",
            compare=None,
            judge=None,
            evidence=False,
            deps=deps,
        )
    assert exc_info.value.exit_code == 1
    assert len(recorded) == 1
    assert isinstance(recorded[0][0], ScribeError)
    assert recorded[0][1] is False
