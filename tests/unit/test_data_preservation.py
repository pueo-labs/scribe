"""Regression tests for recordings and transcripts a user cannot recreate."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from rich.console import Console

from scribe.core import recording_media
from scribe.core.local_whisper import write_clean_transcript
from scribe.core.obs_monitor import RecordingStopResult, wait_for_stop_with_input
from scribe.core.openai_api import ChunkPlan, OpenAITranscriber
from scribe.core.openrouter_api import OpenRouterTranscriber
from scribe.core.recorder import OBSRecorder
from scribe.core.recording_media import (
    capture_media_identity,
    finalize_recording_media,
    low_recording_space_warning,
    refresh_media_identity,
    remux_mkv_to_mp4,
)
from scribe.evaluation import normalize_words
from scribe.exceptions import ProcessError
from scribe.models.transcript import Transcript, TranscriptSegment
from scribe.utils.files import default_transcript_path
from scribe.utils.safe_write import atomic_write


def test_remux_requests_every_stream(tmp_path: Path) -> None:
    commands: list[list[str]] = []
    target = tmp_path / "out.mp4"

    def run(command: list[str], **_kwargs: object) -> SimpleNamespace:
        commands.append(command)
        target.write_bytes(b"mp4")
        return SimpleNamespace(returncode=0, stderr=b"")

    assert remux_mkv_to_mp4(
        str(tmp_path / "in.mkv"), str(target), ffmpeg_path_fn=lambda: Path("ffmpeg"), run_fn=run
    )
    command = commands[0]
    assert command[command.index("-map") + 1] == "0"


@pytest.mark.requires_ffmpeg
@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg is not installed"
)
def test_remux_keeps_desktop_and_microphone_tracks(tmp_path: Path) -> None:
    source, target = tmp_path / "meeting.mkv", tmp_path / "meeting.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=440:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=880:d=1",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "aac",
            str(source),
        ],
        check=True,
    )
    assert remux_mkv_to_mp4(str(source), str(target))
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "json",
            str(target),
        ],
        check=True,
        capture_output=True,
    )
    assert [stream["codec_type"] for stream in json.loads(probe.stdout)["streams"]] == [
        "audio",
        "audio",
    ]


def test_failed_cross_drive_copy_leaves_no_truncated_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_dir, output = tmp_path / "obs", tmp_path / "output"
    source_dir.mkdir()
    output.mkdir()
    source = source_dir / "capture.mp4"
    source.write_bytes(b"recording")

    def full_disk(_source: object, target: object) -> None:
        Path(str(target)).write_bytes(b"rec")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(
        recording_media.os, "replace", MagicMock(side_effect=OSError("cross-drive"))
    )
    monkeypatch.setattr("scribe.utils.safe_write.shutil.copy2", full_disk)
    with pytest.raises(ProcessError, match="recording was kept at"):
        finalize_recording_media(source, ".mp4", "Meeting", 0.0, output)
    assert source.read_bytes() == b"recording"
    assert list(output.iterdir()) == []


def test_identity_refresh_accepts_growth_and_rejects_replacement(tmp_path: Path) -> None:
    media = tmp_path / "capture.mp4"
    media.write_bytes(b"start")
    identity = capture_media_identity(media)
    with media.open("ab") as handle:
        handle.write(b" and the final index")
    refreshed = refresh_media_identity(identity)
    assert refreshed.size > identity.size

    other = tmp_path / "other.mp4"
    other.write_bytes(b"different recording")
    media.unlink()
    other.rename(media)
    with pytest.raises(ProcessError, match="replaced by another file"):
        refresh_media_identity(identity)


def _recorder(tmp_path: Path) -> OBSRecorder:
    return OBSRecorder(
        SimpleNamespace(  # type: ignore[arg-type]
            obs_host="localhost",
            obs_port=4455,
            obs_password="",
            output_folder=tmp_path,
            max_recording_hours=1.0,
            recording_warning_fraction=0.9,
        )
    )


def test_emergency_recording_survives_the_last_obs_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "capture.mp4"
    media.write_bytes(b"start")
    recorder = _recorder(tmp_path)
    monkeypatch.setattr("scribe.core.recorder.OBS_AVAILABLE", False)
    monkeypatch.setattr("scribe.core.recorder.get_obs_executable_path", lambda: None)
    monkeypatch.setattr(recorder, "_obs_process_running", lambda: False)
    monkeypatch.setattr(recorder, "_obs_recording_process_running", lambda: False)
    monkeypatch.setattr(recorder, "_recording_media_snapshot", lambda _folder: set())
    monkeypatch.setattr(
        recorder, "_confirm_recording_file_progress", lambda *_a, **_k: (str(media), ".mp4")
    )
    monkeypatch.setattr(recorder, "_wait_for_stop_cli", lambda *_a: None)

    def finish_writing(path: str) -> bool:
        with open(path, "ab") as handle:
            handle.write(b" final packets")
        return True

    monkeypatch.setattr(recorder, "_wait_until_file_finalized", finish_writing)
    final = recorder._record_with_cli("Meeting", MagicMock(is_set=lambda: False))
    assert final.read_bytes() == b"start final packets"


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _monitor(
    client: object, clock: _Clock, stop_at: float, reconnect: object
) -> RecordingStopResult:
    stop = MagicMock(is_set=lambda: clock.now >= stop_at)
    return wait_for_stop_with_input(
        client,
        stop,
        reconnect_fn=reconnect,  # type: ignore[arg-type]
        check_duration_limit_fn=lambda _elapsed, _event, warned, announced: (warned, announced),
        write_status_fn=lambda _elapsed, _inline: None,
        clear_status_fn=lambda: None,
        console=Console(quiet=True),
        logger=logging.getLogger("test"),
        time_fn=clock.time,
        monotonic_fn=clock.time,
        sleep_fn=clock.sleep,
    )


def _dead_client() -> MagicMock:
    client = MagicMock()
    client.get_record_status.side_effect = ConnectionError("OBS is gone")
    client.stop_record.side_effect = ConnectionError("OBS is gone")
    return client


def test_lost_obs_is_never_reported_as_a_confirmed_stop() -> None:
    result = _monitor(_dead_client(), _Clock(), stop_at=60.0, reconnect=lambda: None)
    assert result.stop_unconfirmed


def test_capture_that_ended_while_obs_was_unreachable_is_unexpected() -> None:
    clock = _Clock()
    restarted = MagicMock()
    restarted.get_record_status.return_value = SimpleNamespace(output_active=False)
    restarted.stop_record.side_effect = ConnectionError("not recording")
    result = _monitor(
        _dead_client(),
        clock,
        stop_at=20.0,
        reconnect=lambda: restarted if clock.now >= 20.0 else None,
    )
    assert result.unexpected_stop


def test_accepted_stop_after_a_connection_gap_is_a_normal_stop() -> None:
    clock = _Clock()
    recovered = MagicMock()
    recovered.stop_record.return_value = SimpleNamespace(output_path="capture.mp4")
    recovered.get_record_status.side_effect = lambda: SimpleNamespace(
        output_active=not recovered.stop_record.called, output_bytes=clock.now
    )
    result = _monitor(
        _dead_client(),
        clock,
        stop_at=20.0,
        reconnect=lambda: recovered if clock.now >= 20.0 else None,
    )
    assert result == RecordingStopResult("capture.mp4")


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_transcripts_follow_the_umask_and_private_files_do_not(tmp_path: Path) -> None:
    previous = os.umask(0o022)
    try:
        write_clean_transcript(
            Transcript([TranscriptSegment(0, 1, "Hello.")], duration=1),
            tmp_path / "shared.txt",
            tmp_path / "shared.wav",
            [],
        )
        atomic_write(tmp_path / "secret.toml", "key")
    finally:
        os.umask(previous)
    assert (tmp_path / "shared.txt").stat().st_mode & 0o777 == 0o644
    assert (tmp_path / "secret.toml").stat().st_mode & 0o777 == 0o600


def test_acknowledged_stop_stays_confirmed_when_obs_exits_afterwards() -> None:
    clock = _Clock()
    client = MagicMock()

    def status() -> SimpleNamespace:
        if clock.now > 5.0:
            raise ConnectionError("OBS closed")
        return SimpleNamespace(output_active=True, output_bytes=clock.now)

    client.get_record_status.side_effect = status
    client.stop_record.return_value = SimpleNamespace(output_path="capture.mp4")
    result = _monitor(client, clock, stop_at=5.0, reconnect=lambda: None)
    assert result == RecordingStopResult("capture.mp4")


def test_unconfirmed_stop_keeps_the_file_and_fails_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    media = tmp_path / "capture.mp4"
    media.write_bytes(b"partial recording")
    recorder = _recorder(tmp_path)
    client = MagicMock()
    connection = MagicMock()
    connection.__enter__.return_value = client
    connection.__exit__.return_value = False
    monkeypatch.setattr(recorder, "_connect_obs", lambda: connection)
    monkeypatch.setattr(recorder, "_set_record_dir_if_possible", lambda *_a: None)
    monkeypatch.setattr(recorder, "_get_effective_record_dir", lambda *_a: str(tmp_path))
    monkeypatch.setattr(recorder, "_recording_media_snapshot", lambda _folder: set())
    monkeypatch.setattr(recorder, "_start_recording_if_needed", lambda _client: None)
    monkeypatch.setattr(
        recorder, "_confirm_recording_file_progress", lambda *_a, **_k: (str(media), ".mp4")
    )
    monkeypatch.setattr(
        recorder,
        "_wait_for_stop_with_input",
        lambda *_a: RecordingStopResult(stop_unconfirmed=True),
    )
    monkeypatch.setattr(recorder, "_wait_until_file_finalized", lambda _path: True)
    with pytest.raises(ProcessError, match="could not confirm when the recording ended"):
        recorder._record_with_websocket("Meeting", MagicMock())
    assert [path.read_bytes() for path in tmp_path.glob("*.mp4")] == [b"partial recording"]


@pytest.mark.parametrize("taken", ["Standup_transcription.txt", "Standup_transcription.docx"])
def test_rerun_never_reuses_an_existing_transcript_name(tmp_path: Path, taken: str) -> None:
    audio = tmp_path / "Standup_16k_mono.wav"
    assert default_transcript_path(audio).name == "Standup_transcription.txt"
    edited = tmp_path / taken
    edited.write_text("hand-corrected", encoding="utf-8")
    rerun = default_transcript_path(audio)
    assert rerun.stem.startswith("Standup_transcription_")
    assert not rerun.exists()
    assert edited.read_text(encoding="utf-8") == "hand-corrected"


def test_failed_transcript_rewrite_keeps_the_finished_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "Standup_transcription.txt"
    transcript = Transcript(
        segments=[TranscriptSegment(0.0, 1.0, "first text", speaker="SPEAKER_00")]
    )
    write_clean_transcript(transcript, output, tmp_path / "Standup.wav", [])
    finished = output.read_bytes()

    def full_disk(*_args: object) -> str:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("scribe.core.local_whisper.speaker_header", full_disk)
    with pytest.raises(OSError):
        write_clean_transcript(transcript, output, tmp_path / "Standup.wav", [])
    assert output.read_bytes() == finished
    assert list(tmp_path.iterdir()) == [output]


def _plans(paths: list[Path], hard_cut: bool) -> list[ChunkPlan]:
    last = len(paths) - 1
    return [
        ChunkPlan(
            index=index + 1,
            path=path,
            start_ms=index * 10_000,
            end_ms=(index + 1) * 10_000,
            hard_cut_before=hard_cut and index > 0,
            hard_cut_after=hard_cut and index < last,
        )
        for index, path in enumerate(paths)
    ]


def test_openai_times_stay_with_their_text_when_a_repeat_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = tmp_path / "meeting.mp3"
    audio.write_bytes(b"audio")
    chunks = [tmp_path / f"chunk{index}.mp3" for index in range(3)]
    texts = dict(
        zip(
            chunks,
            [
                "We are finished for the day. Thank you.",
                "Thank you.",
                "The next meeting begins " * 5,
            ],
            strict=True,
        )
    )
    transcriber = OpenAITranscriber(api_key="sk-test")
    transcriber.use_server_chunking = False
    monkeypatch.setattr("scribe.core.openai_api.get_audio_duration", lambda _path: 30.0)
    monkeypatch.setattr("scribe.core.openai_api.time.sleep", lambda _seconds: None)
    monkeypatch.setattr(transcriber, "standardize_audio", lambda path: path)

    def split(_path: Path) -> list[Path]:
        transcriber._last_chunk_plans = _plans(chunks, hard_cut=True)
        return chunks

    monkeypatch.setattr(transcriber, "split_audio_on_silence", split)
    monkeypatch.setattr(
        transcriber, "transcribe_chunk", lambda path, **_kwargs: (True, texts[path])
    )
    transcriber.transcribe(audio, cleanup_temp=False)
    assert transcriber.last_transcript is not None
    assert [(s.start, s.end, s.text[:8]) for s in transcriber.last_transcript.segments] == [
        (0.0, 10.0, "We are f"),
        (20.0, 30.0, "The next"),
    ]


@pytest.mark.parametrize(
    ("hard_cut", "second"), [(True, "for next year"), (False, "budget for next year")]
)
def test_openrouter_removes_words_repeated_across_a_hard_cut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hard_cut: bool, second: str
) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"audio")
    chunks = [tmp_path / "a.mp3", tmp_path / "b.mp3"]
    texts = {chunks[0]: "we need the new budget", chunks[1]: "budget for next year"}
    transcriber = OpenRouterTranscriber(api_key="sk-or-test")
    monkeypatch.setattr(
        transcriber,
        "_preflight_account",
        lambda: SimpleNamespace(checked=True, provider_limit_usd=1.0),
    )
    monkeypatch.setattr("scribe.core.openrouter_api.get_audio_duration", lambda _path: 20.0)
    monkeypatch.setattr(transcriber, "standardize_audio", lambda path, **_kwargs: path)

    def split(_path: Path, max_chunk_minutes: int) -> list[Path]:
        transcriber._last_chunk_plans = _plans(chunks, hard_cut=hard_cut)
        return chunks

    monkeypatch.setattr(transcriber, "split_audio_on_silence", split)
    monkeypatch.setattr(
        transcriber,
        "_transcribe_chunk",
        lambda path: SimpleNamespace(
            text=texts[path], seconds=10.6, generation_id=None, cost_usd=0.001
        ),
    )
    transcriber.transcribe(audio, cleanup_temp=False)
    assert transcriber.last_transcript is not None
    assert [(s.start, s.end, s.text) for s in transcriber.last_transcript.segments] == [
        (0.0, 10.0, "we need the new budget"),
        (10.0, 20.0, second),
    ]


@pytest.mark.parametrize(
    ("written", "spoken"),
    [("COVID-19", "covid 19"), ("2020-2021", "2020 2021"), ("10-20%", "10 20%")],
)
def test_hyphen_before_a_number_is_not_a_minus_sign(written: str, spoken: str) -> None:
    assert normalize_words(written) == normalize_words(spoken)


def test_real_signs_still_count() -> None:
    assert normalize_words("-3.5% and (-2) and -$5") == ("-3.5%", "and", "-2", "and", "-$5")


def test_low_space_warning_names_the_free_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(
        recording_media.shutil, "disk_usage", lambda _path: usage(100, 98, 2 * 1024**3)
    )
    warning = low_recording_space_warning(tmp_path / "not-created-yet")
    assert warning is not None and "2.0 GB free" in warning
    monkeypatch.setattr(
        recording_media.shutil, "disk_usage", lambda _path: usage(100, 0, 50 * 1024**3)
    )
    assert low_recording_space_warning(tmp_path) is None
