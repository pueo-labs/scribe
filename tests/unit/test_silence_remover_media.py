"""`scribe clean` on real files with several tracks and formats."""

import json
import subprocess
from pathlib import Path

import pytest

from scribe.utils.platform import get_ffmpeg_path, get_ffprobe_path
from scribe.utils.silence_remover import remove_silence, trim_file

FFMPEG, FFPROBE = get_ffmpeg_path(), get_ffprobe_path()
pytestmark = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="FFmpeg is not installed")


def _streams(path: Path) -> list[dict]:
    command = [str(FFPROBE), "-v", "error", "-show_streams", "-of", "json", str(path)]
    return json.loads(subprocess.run(command, capture_output=True, check=True).stdout)["streams"]


def _recording(path: Path) -> Path:
    """Video with B-frames, a tone from 0 to 4 s on one track and 8 to 12 s on the other."""
    tone = "sine=frequency={}:duration=12,volume='if(between(t,{},{}),1,0)':eval=frame"
    command = [str(FFMPEG), "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=12:size=64x64"]
    command += ["-f", "lavfi", "-i", tone.format(300, 0, 4)]
    command += ["-f", "lavfi", "-i", tone.format(900, 8, 12)]
    command += ["-map", "0", "-map", "1", "-map", "2", "-c:v", "mpeg4", "-bf", "2", str(path)]
    subprocess.run(command, check=True)
    return path


def test_clean_keeps_every_voice_and_writes_audio_only(tmp_path: Path):
    source = _recording(tmp_path / "meeting.mkv")
    (stream,) = _streams(remove_silence(source, tmp_path / "out.wav", silence_duration=1.0))
    assert stream["codec_type"] == "audio"
    assert 7 < float(stream["duration"]) < 11  # Both tones, without the gap between them.


def test_trim_keeps_every_track_and_the_first_seconds(tmp_path: Path):
    trimmed = trim_file(_recording(tmp_path / "meeting.mkv"), end_time="6")
    streams = _streams(trimmed)
    assert [stream["codec_type"] for stream in streams] == ["video", "audio", "audio"]
    command = [str(FFPROBE), "-v", "error", "-select_streams", "v", "-count_packets"]
    command += ["-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(trimmed)]
    packets = int(subprocess.run(command, capture_output=True, check=True).stdout.split()[0])
    assert packets >= 145


def test_trim_to_a_single_track_format(tmp_path: Path):
    trimmed = trim_file(_recording(tmp_path / "talk.mp4"), tmp_path / "out.aac", end_time="6")
    assert [stream["codec_type"] for stream in _streams(trimmed)] == ["audio"]


def test_clean_writes_ogg_at_a_low_sample_rate(tmp_path: Path):
    source = tmp_path / "talk.wav"
    make = [str(FFMPEG), "-v", "error", "-f", "lavfi", "-i", "sine=duration=3"]
    subprocess.run([*make, "-ar", "16000", "-ac", "1", str(source)], check=True)
    assert _streams(remove_silence(source, tmp_path / "out.ogg"))


@pytest.mark.parametrize("suffix", [".mp3", ".flac", ".ogg", ".webm", ".m4a", ".wav"])
def test_clean_writes_the_format_it_was_given(tmp_path: Path, suffix: str):
    source = tmp_path / f"talk{suffix}"
    make = [str(FFMPEG), "-v", "error", "-f", "lavfi", "-i", "sine=duration=3"]
    subprocess.run([*make, "-ar", "48000", str(source)], check=True)
    result = remove_silence(source)
    assert result == tmp_path / f"talk_cleaned{suffix}"
    assert _streams(result)


def test_clean_refuses_to_replace_the_source_or_an_unknown_format(tmp_path: Path):
    source = tmp_path / "talk.wav"
    source.write_bytes(b"x")
    with pytest.raises(ValueError, match="cannot replace"):
        remove_silence(source, source)
    with pytest.raises(ValueError, match="Cannot write"):
        remove_silence(source, tmp_path / "talk.txt")
