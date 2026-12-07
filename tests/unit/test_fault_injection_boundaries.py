"""Deterministic fault-injection and property tests for CLI, archive, update, and retry boundaries."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import typer
from hypothesis import given
from hypothesis import strategies as st
from rich.console import Console

from scribe.cli import artifacts, update
from scribe.exceptions import TranscriptionError
from scribe.models.session import TranscriptionSession
from scribe.utils.notes_generator import (
    _format_provider_error,
    _is_loopback_connection_refused,
    _iter_exception_chain,
)
from scribe.utils.review_checkpoint import VerifierNotCachedError, resolve_cached_checkpoint
from scribe.utils.transcript_writers import SUPPORTED_FORMATS, validate_output_formats


def _console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, width=140)


def test_place_transcript_cleans_placeholder_on_copy_failure(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "archive"
    source_dir.mkdir()
    source = source_dir / "clip_transcription.txt"
    source.write_text("Synthetic text\n", encoding="utf-8")
    session = TranscriptionSession.create("clip")
    session.add_file(source, "transcript")

    with (
        patch("scribe.utils.safe_write.safe_copy", side_effect=OSError("No space left on device")),
        pytest.raises(OSError, match="No space left on device"),
    ):
        artifacts.place_transcript_in_output_dir(
            source, output_dir, session, logger=logging.getLogger("test")
        )

    assert source.is_file()
    assert list(output_dir.iterdir()) == []


def test_place_transcript_keeps_archive_when_source_unlink_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_dir = tmp_path / "source"
    output_dir = tmp_path / "archive"
    source_dir.mkdir()
    source = source_dir / "clip_transcription.txt"
    source.write_text("Preserved text\n", encoding="utf-8")
    session = TranscriptionSession.create("clip")
    session.add_file(source, "transcript")

    real_unlink = Path.unlink

    def fail_source_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.resolve() == source.resolve():
            raise PermissionError("file locked")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", fail_source_unlink)
    target = artifacts.place_transcript_in_output_dir(
        source, output_dir, session, logger=logging.getLogger("test")
    )
    assert target.is_file()
    assert target.read_text(encoding="utf-8") == "Preserved text\n"
    assert session.transcript_file == target


def test_persist_failed_session_survives_storage_and_console_faults(tmp_path: Path) -> None:
    session = TranscriptionSession.create("fault")
    logger = logging.getLogger("test")

    # 1. Storage failure while writing failure summary must not raise.
    with patch.object(session, "save_summary", side_effect=PermissionError("read-only disk")):
        console = _console()
        result = artifacts.persist_failed_session(
            session, tmp_path, RuntimeError("root failure"), console=console, logger=logger
        )
    assert result is None
    assert "Failure summary could not be saved" in console.file.getvalue()  # type: ignore[union-attr]

    # 2. Console write failure after summary saved must still return the saved path.
    broken_console = Mock(spec=Console)
    broken_console.print.side_effect = BrokenPipeError("stdout closed")
    saved = artifacts.persist_failed_session(
        session, tmp_path, typer.Exit(code=1), console=broken_console, logger=logger
    )
    assert saved is not None
    assert saved.is_file()


def test_persist_music_session_degrades_cleanly_on_summary_write_failure(tmp_path: Path) -> None:
    session = TranscriptionSession.create("song")
    lyrics = tmp_path / "song_lyrics.txt"
    lyrics.write_text("Track: song\n\nSynthetic lyrics\n", encoding="utf-8")
    result: artifacts.MusicResult = {"file": "song.mp3", "status": "success", "lyrics": lyrics}
    console = _console()

    with patch.object(session, "save_summary", side_effect=OSError("disk full")):
        saved = artifacts.persist_music_session(
            session, result, tmp_path, console=console, logger=logging.getLogger("test")
        )

    assert saved is None
    assert result["status"] == "partial"
    assert "disk full" in result["error"]
    assert session.success is False
    assert session.outcome == "partial"


def test_music_artifact_writers_and_guards(tmp_path: Path) -> None:
    audio = tmp_path / "track.mp3"
    marker = artifacts.write_instrumental_marker(
        audio,
        {
            "duration_formatted": "03:12",
            "tempo": 124.4,
            "key": "C minor",
            "genre_hints": ["ambient", "synth"],
        },
    )
    text = marker.read_text(encoding="utf-8")
    assert "Tempo: 124 BPM" in text
    assert "Key: C minor" in text
    assert "Style: ambient, synth" in text
    assert "[Instrumental - No Speech Detected]" in text

    with pytest.raises(TranscriptionError, match="produced no transcript output"):
        artifacts.require_music_transcript_output(None, context="test")
    with pytest.raises(TranscriptionError, match="did not create transcript output"):
        artifacts.require_music_transcript_output(tmp_path / "missing.txt", context="test")


@pytest.mark.parametrize(
    "host", ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434"]
)
def test_loopback_connection_refused_detection_and_cycle_safety(host: str) -> None:
    root = ConnectionRefusedError(111, "Connection refused")
    wrapped = RuntimeError(f"Ollama request failed at {host}")
    wrapped.__cause__ = root
    assert _is_loopback_connection_refused(wrapped) is True
    assert host in _format_provider_error(wrapped)

    remote = RuntimeError("Provider failed at https://api.example.com")
    remote.__cause__ = ConnectionRefusedError(111, "Connection refused")
    assert _is_loopback_connection_refused(remote) is False

    # Self-referential context must not loop infinitely.
    a = RuntimeError("a")
    b = RuntimeError("b")
    a.__cause__ = b
    b.__context__ = a
    chain = _iter_exception_chain(a)
    assert len(chain) == 2


@pytest.mark.parametrize("missing_file", ["model.bin", "config.json", "tokenizer.json"])
def test_incomplete_verifier_checkpoint_names_missing_file(
    tmp_path: Path, missing_file: str
) -> None:
    ckpt = tmp_path / "partial-ckpt"
    ckpt.mkdir()
    for name in ("model.bin", "config.json", "tokenizer.json"):
        if name != missing_file:
            (ckpt / name).write_text("synthetic", encoding="utf-8")

    with pytest.raises(VerifierNotCachedError, match=missing_file):
        resolve_cached_checkpoint(str(ckpt))


def test_parse_uv_receipt_tolerates_corrupted_and_non_table_toml(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[tool\nbroken", encoding="utf-8")
    assert update.parse_uv_receipt(bad) is None

    empty = tmp_path / "empty.toml"
    empty.write_text('other = "value"\n', encoding="utf-8")
    assert update.parse_uv_receipt(empty) is None

    weird = tmp_path / "weird.toml"
    weird.write_text(
        '[tool]\nrequirements = [{ name = "scribe", extras = ["tray", "bad extra;rm"] }]\n',
        encoding="utf-8",
    )
    receipt = update.parse_uv_receipt(weird)
    assert receipt is not None
    assert receipt.extras == ("tray",)


@given(
    major=st.integers(min_value=0, max_value=99),
    minor=st.integers(min_value=0, max_value=99),
    patch=st.integers(min_value=0, max_value=99),
    prefix=st.sampled_from(["", "v"]),
    extras=st.lists(st.sampled_from(["tray", "providers", "mlx", "voice", "kokoro"]), max_size=4),
)
def test_property_build_uv_install_argv_is_always_clean_and_normalized(
    major: int, minor: int, patch: int, prefix: str, extras: list[str]
) -> None:
    tag = f"{prefix}{major}.{minor}.{patch}"
    argv = update.build_uv_install_argv(
        tag, extras=extras, torch_backend="auto", python_version="3.14"
    )
    assert argv[:6] == ["uv", "tool", "install", "--force", "--torch-backend", "auto"]
    assert argv[-1].endswith(f"@v{major}.{minor}.{patch}")
    assert all(isinstance(part, str) and "\n" not in part and ";" not in part for part in argv)


@given(
    bad_tag=st.text(min_size=1, max_size=30).filter(
        lambda s: update._RELEASE_TAG_RE.fullmatch(s.strip()) is None
    )
)
def test_property_normalize_release_tag_rejects_non_semver(bad_tag: str) -> None:
    with pytest.raises(ValueError, match="Invalid release tag"):
        update.normalize_release_tag(bad_tag)


@given(
    valid=st.lists(st.sampled_from(SUPPORTED_FORMATS), min_size=1, max_size=6),
)
def test_property_validate_output_formats_accepts_any_supported_combination(
    valid: list[str],
) -> None:
    raw = ", ".join(fmt.upper() if i % 2 else fmt for i, fmt in enumerate(valid))
    parsed = validate_output_formats(raw)
    assert parsed == list(dict.fromkeys(valid))
