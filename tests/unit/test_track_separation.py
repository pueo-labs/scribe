"""Tracks are transcribed apart only when they hold different voices (issue #158)."""

from __future__ import annotations

import shutil
import subprocess
import wave
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from scribe.core import audio_tracks, track_separation
from scribe.core.recording_media import remux_mkv_to_mp4
from scribe.core.review_engine import PassSettings, _split_at_pauses, bounded_pass
from scribe.core.track_separation import tracks_to_separate
from scribe.core.transcriber import Transcriber
from scribe.core.transcription_review import _track_pairs, pass_settings
from scribe.models.config import ScribeConfig
from scribe.models.gpu import GPUConfig
from scribe.models.transcript import Transcript, TranscriptSegment, TranscriptWord
from scribe.models.transcription_review import LanguageWindow
from scribe.utils.review_audio import SAMPLE_RATE, PreparedAudio, prepare_recording

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="FFmpeg and FFprobe are required",
)
SECONDS = 92


@cache
def _voice(seed: int, seconds: int = SECONDS) -> np.ndarray:
    """Speech-like sound: harmonics of a wandering pitch, in syllables and phrases."""
    rng = np.random.default_rng(seed)
    count = seconds * SAMPLE_RATE
    time = np.arange(count) / SAMPLE_RATE
    knots = np.arange(0, seconds + 1, 0.25)
    pitch = np.interp(time, knots, rng.uniform(90, 240, knots.size))
    phase = 2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE
    tone = sum(np.sin(k * phase + rng.uniform(0, 6)) / k for k in range(1, 20))
    loud = np.interp(time, knots, rng.uniform(0, 1, knots.size) * (rng.random(knots.size) > 0.35))
    return (0.05 * loud * (tone + 0.3 * rng.normal(size=count))).astype(np.float32)


def _leak(voice: np.ndarray, decibels: float, delay: float = 0.03) -> np.ndarray:
    rng = np.random.default_rng(99)
    room = rng.normal(size=4000) * np.exp(-np.arange(4000) / 800)
    room[0] = 6
    room /= np.sqrt(np.sum(room**2))
    size = 2 ** int(np.ceil(np.log2(voice.size + room.size)))
    heard = np.fft.irfft(np.fft.rfft(voice, size) * np.fft.rfft(room, size), size)[: voice.size]
    shift = int(delay * SAMPLE_RATE)
    return np.concatenate((np.zeros(shift), heard[:-shift])) * 10 ** (decibels / 20)


def _hiss(seed: int, decibels: float, count: int = SECONDS * SAMPLE_RATE) -> np.ndarray:
    return np.random.default_rng(1000 + seed).normal(size=count) * 10 ** (decibels / 20)


def _choose(folder: Path, *tracks: np.ndarray) -> list[int]:
    prepared = []
    for index, values in enumerate(tracks):
        path = folder / f"{index}.f32"
        path.write_bytes(values.astype("<f4").tobytes())
        prepared.append(PreparedAudio(path, values.size, path, ""))
    return tracks_to_separate(prepared)


@pytest.mark.parametrize("seed", range(0, 4, 2))
@pytest.mark.parametrize("floor", [-65, -120])
def test_different_voices_are_separated(tmp_path: Path, seed: int, floor: int) -> None:
    first = _voice(seed) + _hiss(1, floor)
    second = _voice(seed + 1) + _hiss(2, floor)
    assert _choose(tmp_path, first, second) == [0, 1]


@pytest.mark.parametrize(("decibels", "delay"), [(-6, 0.2), (-20, 0.005), (-35, 0.03)])
def test_a_call_heard_by_the_microphone_is_mixed(
    tmp_path: Path, decibels: float, delay: float
) -> None:
    call = _voice(1)
    microphone = _voice(0) + _leak(call, decibels, delay) + _hiss(1, -70)
    assert _choose(tmp_path, microphone, call) == []


def test_leakage_that_starts_late_is_found(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(track_separation, "_CHUNK_WINDOWS", 22)
    call = _voice(1)
    heard = _leak(call, -20)
    heard[: heard.size // 2] = 0
    assert _choose(tmp_path, _voice(0) + heard, call) == []


def test_a_full_mix_beside_one_part_or_a_copy_is_mixed(tmp_path: Path) -> None:
    microphone, call = _voice(0), _voice(1)
    assert _choose(tmp_path, microphone + call, microphone) == []
    assert _choose(tmp_path, call, call) == []


def test_a_full_mix_beside_both_parts_is_left_out(tmp_path: Path) -> None:
    microphone, call = _voice(0), _voice(1)
    assert _choose(tmp_path, 0.8 * microphone + call, microphone, call) == [1, 2]


def test_a_mix_holding_an_extra_voice_is_not_dropped(tmp_path: Path) -> None:
    microphone, call = _voice(0), _voice(1)
    everyone = microphone + call + _voice(2)
    assert _choose(tmp_path, everyone, microphone, call) == []


def test_the_end_of_a_mix_is_checked_before_it_is_dropped(tmp_path: Path) -> None:
    extra = 7 * SAMPLE_RATE // 2
    first, second = _voice(1, SECONDS + 4)[:-1000], _voice(2, SECONDS + 4)[:-1000]
    both = first + second
    both[-extra:] += 2 * _voice(3, SECONDS)[:extra]
    assert _choose(tmp_path, both, first, second) == []


def test_silent_and_short_tracks_do_not_count(tmp_path: Path) -> None:
    silence = np.zeros(SECONDS * SAMPLE_RATE)
    assert _choose(tmp_path, _voice(0), silence) == []
    assert _choose(tmp_path, _voice(0), silence, _voice(1)) == [0, 2]
    assert _choose(tmp_path, *(_voice(seed)[: 80 * SAMPLE_RATE] for seed in (0, 1))) == []
    assert _choose(tmp_path) == []


def _record(path: Path, *tracks: np.ndarray, titles: tuple[str, ...] = ()) -> Path:
    command = ["ffmpeg", "-v", "error", "-y"]
    for index, values in enumerate(tracks):
        part = path.with_name(f"part{index}.wav")
        with wave.open(str(part), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(SAMPLE_RATE)
            stream.writeframes((values * 32767).astype("<i2").tobytes())
        command += ["-i", str(part)]
    for index in range(len(tracks)):
        command += ["-map", str(index)]
    for index, title in enumerate(titles):
        command += [f"-metadata:s:a:{index}", f"title={title}"]
    subprocess.run([*command, "-c:a", "aac", str(path)], check=True, timeout=60)
    return path


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_recorded_tracks_share_one_timeline_and_keep_their_names(tmp_path: Path) -> None:
    call = _voice(1)
    source = _record(tmp_path / "a.mkv", _voice(0)[: 60 * SAMPLE_RATE], call, titles=("Me", "Call"))
    with prepare_recording(source, 600, separate=True) as tracks:
        assert [name for name, _ in tracks] == ["Me", "Call"]
        assert tracks[0][1].samples == tracks[1][1].samples
        assert tracks[0][1].duration == pytest.approx(SECONDS, abs=0.2)
        assert np.abs(tracks[0][1].read(70, 80)).max() < 1e-3
        folder = tracks[0][1].path.parent
    assert not folder.exists()


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_leakage_and_the_setting_fall_back_to_one_mix(tmp_path: Path) -> None:
    call = _voice(1)
    source = _record(tmp_path / "a.mkv", _voice(0) + _leak(call, -20), call)
    with prepare_recording(source, 600, separate=True) as tracks:
        assert [name for name, _ in tracks] == [None]
    apart = _record(tmp_path / "b.mkv", _voice(0), call)
    with prepare_recording(apart, 600, separate=False) as tracks:
        assert [name for name, _ in tracks] == [None]


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_a_track_that_cannot_be_read_apart_uses_the_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _record(tmp_path / "a.mkv", _voice(0), _voice(1))
    monkeypatch.setattr(track_separation, "tracks_to_separate", MagicMock(side_effect=ValueError))
    with prepare_recording(source, 600, separate=True, even_loudness=True) as tracks:
        assert [name for name, _ in tracks] == [None]
        assert tracks[0][1].even_loudness


@pytest.mark.parametrize(
    ("titles", "names"),
    [
        (["Microphone", "Desktop Audio"], ["Microphone", "Desktop Audio"]),
        (["Track1", "simple_aac_recording1"], ["Track 1", "Track 2"]),
        (["", "[red]Sam:\n"], ["Track 1", "red Sam"]),
        (["Call", "Call"], ["Call", "Track 2"]),
    ],
)
def test_track_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, titles: list[str], names: list[str]
) -> None:
    tags = [{"title": title} for title in titles]
    monkeypatch.setattr(audio_tracks, "_audio_track_tags", lambda _path: tags)
    assert audio_tracks.audio_track_names(tmp_path / "a.mkv", [0, 1]) == names


@pytest.mark.requires_ffmpeg
@needs_ffmpeg
def test_names_set_in_obs_survive_the_conversion_to_mp4(tmp_path: Path) -> None:
    tone = _voice(0)[:SAMPLE_RATE]
    source = _record(tmp_path / "a.mkv", tone, tone, tone, titles=("Me", "Call"))
    target = tmp_path / "a.mp4"
    assert remux_mkv_to_mp4(str(source), str(target))
    for path in (source, target):
        assert audio_tracks.audio_track_names(path, [0, 1, 2]) == ["Me", "Call", "Track 3"]


def _word(start: float, text: str) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=start + 0.4, word=text, probability=0.9)


class _Engine:
    """Return each track's words, told apart by the level written to its spool."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(compute_type="int8", unload_model=MagicMock())

    def transcribe(self, audio: np.ndarray, **_options: object) -> tuple[list[object], None]:
        words = (
            [_word(1, " Shall"), _word(1.5, " we?"), _word(8, " Great.")]
            if audio[0] < 0.15
            else [_word(1.2, " Hold"), _word(4, " Yes.")]
        )
        scores = {"avg_logprob": -0.2, "no_speech_prob": 0.0, "compression_ratio": 1.0}
        text = "".join(word.word for word in words)
        whole = SimpleNamespace(
            start=words[0].start, end=words[-1].end, text=text, words=words, temperature=0, **scores
        )
        return [whole], None


def _separate_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from contextlib import contextmanager

    prepared = []
    for index, name in enumerate(("Me", "Call")):
        path = tmp_path / f"{index}.f32"
        path.write_bytes(np.full(10 * SAMPLE_RATE, 0.1 * (index + 1), "<f4").tobytes())
        prepared.append((name, PreparedAudio(path, 10 * SAMPLE_RATE, tmp_path / "a.mkv", "hash")))

    @contextmanager
    def ready(_source: Path, _seconds: float, *, separate: bool, **_options: object):
        assert separate
        yield prepared

    monkeypatch.setattr("scribe.core.review_engine.prepare_recording", ready)
    monkeypatch.setattr("scribe.core.review_engine.resolve_cached_checkpoint", lambda _name: "x")
    monkeypatch.setattr("scribe.core.local_whisper.check_model_memory", lambda *_a, **_k: None)
    windows = [LanguageWindow(0, 10, (("en", 0.99),), 5, "speech")]
    with (
        patch("faster_whisper.WhisperModel", return_value=_Engine()),
        patch("scribe.core.review_engine.scan_language", return_value=windows),
    ):
        return bounded_pass(tmp_path / "a.mkv", PassSettings("large-v3", separate_tracks=True))


def test_overlapping_speech_is_kept_labelled_and_in_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _separate_pass(tmp_path, monkeypatch)
    said = [(item.speaker, item.text.strip()) for item in result.transcript.segments]
    assert said == [("Me", "Shall we?"), ("Call", "Hold"), ("Call", "Yes."), ("Me", "Great.")]
    assert all(
        word.speaker == item.speaker for item in result.transcript.segments for word in item.words
    )
    assert result.transcript.metadata["separate_audio_tracks"] == ["Me", "Call"]
    assert [len(track.transcript.segments) for track in result.tracks] == [1, 1]

    pairs = _track_pairs(result, result)
    assert [name for name, *_ in pairs] == ["Me", "Call"]
    assert _track_pairs(None, result) == []


def test_only_real_pauses_split_a_segment() -> None:
    words = (TranscriptWord(0, 1, " One"), TranscriptWord(1.9, 2, " two"))
    segment = TranscriptSegment(0, 2, " One two", words=words)
    assert _split_at_pauses(segment) == [segment]
    plain = TranscriptSegment(0, 2, "No word times")
    assert _split_at_pauses(plain) == [plain]


@pytest.mark.parametrize("enabled", [True, False])
def test_the_setting_reaches_both_passes(tmp_path: Path, enabled: bool) -> None:
    config = ScribeConfig(
        _env_file=None,
        output_folder=tmp_path,
        log_folder=tmp_path,
        separate_audio_tracks=enabled,
    )
    for primary in (True, False):
        settings = pass_settings(config, GPUConfig(has_gpu=False), "large-v3", primary=primary)
        assert settings.separate_tracks is enabled


def test_people_sharing_a_track_are_numbered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("scribe.core.transcriber.tracks_to_mix", lambda _source: [0, 1])
    monkeypatch.setattr(
        "scribe.core.transcriber.audio_track_names", lambda _source, _tracks: ["Me", "Call"]
    )
    heard: list[int] = []

    def diarize(_audio: Path, transcript: Transcript) -> Transcript:
        shared = heard[-1] == 1
        return Transcript(
            [
                TranscriptSegment(item.start, item.end, item.text, f"S{index if shared else 0}")
                for index, item in enumerate(transcript.segments)
            ]
        )

    worker = Transcriber.__new__(Transcriber)
    worker.converter = MagicMock()
    worker.converter.combine_audio_tracks.side_effect = lambda _s, _o, tracks: heard.extend(tracks)
    said = [(0, "Me"), (1, "Call"), (2, "Me"), (3, "Call")]
    transcript = Transcript(
        [TranscriptSegment(start, start + 1, "Hi.", name) for start, name in said],
        metadata={"separate_audio_tracks": ["Me", "Call"]},
    )
    result = worker._label_people_within_tracks(
        tmp_path / "a.mkv", transcript, SimpleNamespace(apply=diarize)
    )
    assert heard == [0, 1]
    assert [item.speaker for item in result.segments] == ["Me", "Call 1", "Me", "Call 2"]

    worker.converter.combine_audio_tracks.side_effect = OSError("disk full")
    kept = worker._label_people_within_tracks(
        tmp_path / "a.mkv", transcript, SimpleNamespace(apply=diarize)
    )
    assert kept.segments == transcript.segments
