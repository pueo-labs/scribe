"""Names that keep earlier work, and hints that must not misread a path or a port."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scribe.cli import artifacts
from scribe.cli.music_cmd import _is_instrumental_error
from scribe.core.openai_api import splits_long_audio
from scribe.exceptions import TranscriptionError
from scribe.utils import diagnostics
from scribe.utils.files import default_transcript_path


def test_an_earlier_transcript_that_differs_only_in_case_is_kept(tmp_path: Path) -> None:
    (tmp_path / "TALK_transcription.srt").write_text("earlier", encoding="utf-8")
    chosen = default_transcript_path(tmp_path / "talk.mp3")
    assert chosen.name.startswith("talk_transcription_")
    assert default_transcript_path(tmp_path / "other.mp3").name == "other_transcription.txt"


def test_corrected_lyrics_are_never_overwritten(tmp_path: Path) -> None:
    track = tmp_path / "song.mp3"
    first = artifacts.write_music_lyrics(track, {}, "corrected by hand")
    before = first.read_bytes()
    second = artifacts.write_music_lyrics(track, {}, "a new run")
    assert second != first
    assert first.read_bytes() == before
    assert "a new run" in second.read_text(encoding="utf-8")


def test_a_folder_named_instrumental_does_not_hide_a_failure() -> None:
    path = "D:/Music/Instrumental/song.mp3"
    assert not _is_instrumental_error(TranscriptionError("Could not read audio", {"path": path}))
    assert _is_instrumental_error(TranscriptionError("No speech detected", {"path": path}))


@pytest.mark.parametrize(("seconds", "split"), [(None, False), (1300, False), (1301, True)])
def test_only_long_audio_is_sent_in_parts(seconds: float | None, split: bool) -> None:
    with patch("scribe.core.openai_api.get_audio_duration", return_value=seconds):
        assert splits_long_audio(Path("talk.mp3")) is split


class _Probe:
    """A socket whose bind is refused the way Windows refuses a reserved port."""

    reserved: frozenset[int] = frozenset()

    def __enter__(self) -> "_Probe":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def bind(self, address: tuple[str, int]) -> None:
        if address[1] in self.reserved:
            error = OSError("access to the port was refused")
            error.winerror = 10013  # type: ignore[attr-defined]
            raise error


def _port_fix(reserved: set[int], url: str, *, name: str = "nt", listening: bool = False) -> object:
    probe = type("Probe", (_Probe,), {"reserved": frozenset(reserved)})
    fake_socket = SimpleNamespace(socket=lambda *_args: probe(), AF_INET=2, SOCK_STREAM=1)
    with (
        patch.object(diagnostics, "os", SimpleNamespace(name=name)),
        patch.object(diagnostics, "socket", fake_socket),
        patch.object(diagnostics, "_tcp_port_listening", return_value=listening),
    ):
        return diagnostics._reserved_ollama_port_fix(url)


def test_a_reserved_ollama_port_gets_a_free_replacement() -> None:
    url = "http://127.0.0.1:11434"
    fix = _port_fix({11434, 12434}, url)
    assert isinstance(fix, str)
    assert "OLLAMA_HOST=127.0.0.1:13434" in fix
    assert "SCRIBE_OLLAMA_BASE_URL=http://127.0.0.1:13434" in fix
    assert _port_fix(set(), url) is None
    assert _port_fix({11434}, url, listening=True) is None
    assert _port_fix({11434}, url, name="posix") is None
    assert _port_fix({11434}, "http://192.0.2.1:11434") is None
