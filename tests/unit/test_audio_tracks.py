"""Every recorded audio track must reach transcription."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from scribe.cli.audio_workspace import AudioWorkspace
from scribe.core import audio_tracks
from scribe.core.transcriber import Transcriber
from scribe.models.config import ScribeConfig
from scribe.models.transcript import Transcript, TranscriptSegment
from scribe.utils.audio_io import load_audio
from scribe.utils.review_audio import prepare_review_audio, source_hash

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and FFprobe are required",
)


def _two_track_file(path: Path, *metadata: str) -> Path:
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y"),
            *("-f", "lavfi", "-i", "sine=frequency=440:duration=1"),
            *("-f", "lavfi", "-i", "sine=frequency=2000:duration=2"),
            *("-map", "0", "-map", "1", *metadata, "-c:a", "aac", str(path)),
        ],
        check=True,
        timeout=60,
    )
    return path


def _strength(samples: np.ndarray, frequency: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples[:16000]))
    return float(spectrum[frequency - 3 : frequency + 4].max())


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
@pytest.mark.parametrize("suffix", [".mkv", ".mp4"])
def test_unlabelled_tracks_are_mixed_for_their_full_length(tmp_path: Path, suffix: str) -> None:
    source = _two_track_file(tmp_path / f"meeting{suffix}")
    before = source.read_bytes()
    workspace = AudioWorkspace()
    console = MagicMock()

    mixed = audio_tracks.combine_recording_tracks(source, workspace.output_for, console)

    assert mixed != source
    assert mixed in workspace.conversions
    waveform, rate = load_audio(mixed)
    assert rate == 16000
    assert waveform.shape[1] / rate == pytest.approx(2.0, abs=0.1)
    background = _strength(waveform[0], 1200)
    assert _strength(waveform[0], 440) > background * 20
    assert _strength(waveform[0], 2000) > background * 20
    assert "Combining 2 audio tracks" in console.print.call_args.args[0]
    workspace.finish(None, None)
    assert not mixed.exists()
    assert source.read_bytes() == before


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_acoustic_passes_decode_every_track_and_keep_the_source_hash(tmp_path: Path) -> None:
    source = _two_track_file(tmp_path / "meeting.mkv")

    with prepare_review_audio(source, 60) as audio:
        samples = audio.read(0, 1)
        assert audio.duration == pytest.approx(2.0, abs=0.1)
        assert _strength(samples, 2000) > _strength(samples, 1200) * 20
        assert audio.source_path == source.resolve()
        assert audio.source_sha256 == source_hash(source)


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_a_late_track_keeps_its_position(tmp_path: Path) -> None:
    late = ("-filter:a:1", "asetpts=PTS+3/TB")
    source = _two_track_file(tmp_path / "late.mkv", *late)
    output = tmp_path / "mix.wav"

    assert audio_tracks.mix_recording_tracks(source, output)
    waveform, rate = load_audio(output)
    assert waveform.shape[1] / rate == pytest.approx(5.0, abs=0.15)
    assert np.abs(waveform[0][int(1.5 * rate) : int(2.5 * rate)]).max() < 0.01


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_language_labelled_tracks_are_not_mixed_and_are_reported(tmp_path: Path) -> None:
    labels = ("-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=spa")
    source = _two_track_file(tmp_path / "film.mkv", *labels)
    console = MagicMock()

    assert (
        audio_tracks.combine_recording_tracks(source, AudioWorkspace().output_for, console)
        == source
    )
    message = console.print.call_args.args[0]
    assert "2 audio tracks" in message
    assert "Only the first (eng) is transcribed" in message


@pytest.mark.parametrize("languages", [[], [""], ["eng"]])
def test_single_or_unknown_tracks_use_the_source_silently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, languages: list[str]
) -> None:
    monkeypatch.setattr(audio_tracks, "audio_track_languages", lambda _path: languages)
    console = MagicMock()
    source = tmp_path / "memo.wav"

    assert (
        audio_tracks.combine_recording_tracks(source, AudioWorkspace().output_for, console)
        == source
    )
    console.print.assert_not_called()


def test_probe_reads_undeclared_languages_as_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = '{"streams":[{"index":1,"tags":{"language":"und"}},{"index":2},{"tags":{"language":"JPN"}}]}'
    monkeypatch.setattr(audio_tracks, "get_ffprobe_path", lambda: Path("ffprobe"))
    monkeypatch.setattr(
        audio_tracks.subprocess, "run", lambda *_a, **_k: SimpleNamespace(stdout=payload)
    )

    assert audio_tracks.audio_track_languages(tmp_path / "a.mkv") == ["", "", "jpn"]


@pytest.mark.parametrize("failure", [OSError("gone"), subprocess.TimeoutExpired("ffprobe", 30)])
def test_probe_failure_keeps_the_previous_behaviour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    monkeypatch.setattr(audio_tracks, "get_ffprobe_path", lambda: Path("ffprobe"))
    monkeypatch.setattr(audio_tracks.subprocess, "run", MagicMock(side_effect=failure))
    assert audio_tracks.audio_track_languages(tmp_path / "a.mkv") == []

    monkeypatch.setattr(audio_tracks, "get_ffprobe_path", lambda: None)
    assert audio_tracks.audio_track_languages(tmp_path / "a.mkv") == []


def test_silence_and_speakers_are_read_from_the_mix_when_there_is_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = MagicMock(return_value=[])
    diarizer = MagicMock(side_effect=lambda _diarizer, _audio, transcript: transcript)
    monkeypatch.setattr("scribe.core.local_whisper.detect_silence_if_needed", detector)
    monkeypatch.setattr("scribe.core.local_whisper.apply_diarizer_safely", diarizer)
    mixed = tmp_path / "meeting_16k_mono.wav"
    monkeypatch.setattr("scribe.core.transcriber.tracks_to_mix", lambda _source: [0, 1])
    worker = Transcriber.__new__(Transcriber)
    worker.config = ScribeConfig(_env_file=None, output_folder=tmp_path, log_folder=tmp_path)
    worker._review_source = tmp_path / "meeting.mkv"
    transcript = Transcript([TranscriptSegment(0, 1, "Hello.")], duration=1)

    output = worker._write_bounded_primary(mixed, transcript, MagicMock())

    assert detector.call_args.args[0] == mixed
    assert diarizer.call_args.args[1] == mixed
    assert "Meeting: meeting\n" in output.read_text(encoding="utf-8")


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_a_track_without_a_decoder_does_not_stop_transcription(tmp_path: Path) -> None:
    source = _two_track_file(tmp_path / "phone.mp4")
    data = source.read_bytes()
    second = data.rindex(b"mp4a")
    unknown = data[second:].replace(b"mp4a", b"apac", 1).replace(b"esds", b"none", 1)
    source.write_bytes(data[:second] + unknown)
    console = MagicMock()

    assert audio_tracks.combine_recording_tracks(source, AudioWorkspace().output_for, console) == (
        source
    )
    assert "cannot read 1 of the 2 audio tracks" in console.print.call_args.args[0]
    with prepare_review_audio(source, 60) as audio:
        assert _strength(audio.read(0, 0.9), 440) > 0


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_silent_tracks_do_not_lower_the_voice(tmp_path: Path) -> None:
    source = tmp_path / "six.mkv"
    silence = ("-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono:d=1")
    subprocess.run(
        [
            *("ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1"),
            *(silence * 5),
            *(part for index in range(6) for part in ("-map", str(index))),
            *("-c:a", "aac", str(source)),
        ],
        check=True,
        timeout=60,
    )
    output = tmp_path / "mix.wav"

    assert audio_tracks.mix_recording_tracks(source, output)
    mixed = np.abs(load_audio(output)[0]).max()
    alone = np.abs(load_audio(source, sample_rate=16000, channels=1)[0]).max()
    assert mixed == pytest.approx(alone, rel=0.1)


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_loud_tracks_are_limited_instead_of_clipped(tmp_path: Path) -> None:
    source = _two_track_file(tmp_path / "loud.mkv", "-filter:a", "volume=17dB")
    output = tmp_path / "mix.wav"

    assert audio_tracks.mix_recording_tracks(source, output)
    assert 0.8 < np.abs(load_audio(output)[0]).max() <= 0.97
