"""Tests for the structured-output writers (utils/transcript_writers.py)."""

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.models.transcript import Transcript, TranscriptSegment, TranscriptWord
from scribe.utils import transcript_writers as tw


def _sample() -> Transcript:
    return Transcript(
        segments=[
            TranscriptSegment(0.0, 1.5, "Hello there", speaker="SPEAKER_00"),
            TranscriptSegment(1.5, 3.25, "General Kenobi", speaker="SPEAKER_01"),
        ],
        language="en",
        duration=3.25,
        backend="faster-whisper",
        model="large-v3",
    )


def test_clock_formats_vtt_and_srt():
    assert tw._clock(3661.5, millis_sep=".") == "01:01:01.500"
    assert tw._clock(3661.5, millis_sep=",") == "01:01:01,500"
    assert tw._clock(-5.0, millis_sep=".") == "00:00:00.000"


# Bounded well under the 100-hour mark, where the HH field widens past two digits
# and string ordering no longer tracks time. Real transcripts never reach that.
@given(st.floats(min_value=0, max_value=86399, allow_nan=False, allow_infinity=False))
def test_clock_is_wellformed_and_monotonic(seconds):
    a = tw._clock(seconds, millis_sep=".")
    b = tw._clock(seconds + 1.0, millis_sep=".")
    assert len(a) == 12 and a[2] == ":" and a[5] == ":" and a[8] == "."
    assert b >= a  # one second later never sorts earlier


def test_json_round_trips(tmp_path):
    out = tw.write_json(_sample(), tmp_path / "t.json")
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == tw.JSON_SCHEMA
    assert data["backend"] == "faster-whisper"
    assert data["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert len(data["segments"]) == 2
    assert data["segments"][0] == {
        "start": 0.0,
        "end": 1.5,
        "text": "Hello there",
        "speaker": "SPEAKER_00",
        "confidence": None,
    }


def test_vtt_has_header_cues_and_speaker_voice(tmp_path):
    text = tw.write_vtt(_sample(), tmp_path / "t.vtt").read_text(encoding="utf-8")
    assert text.startswith("WEBVTT")
    assert "00:00:00.000 --> 00:00:01.500" in text
    assert "<v SPEAKER_00>Hello there" in text


def test_srt_is_numbered_with_comma_millis(tmp_path):
    text = tw.write_srt(_sample(), tmp_path / "t.srt").read_text(encoding="utf-8")
    assert text.startswith("1\n")
    assert "00:00:01,500 --> 00:00:03,250" in text
    assert "SPEAKER_01: General Kenobi" in text


def test_markdown_frontmatter_is_valid_yaml_for_special_speakers(tmp_path):
    # A speaker label beginning with a YAML indicator must be quoted so the
    # frontmatter stays parseable.
    t = Transcript(
        segments=[TranscriptSegment(0.0, 1.0, "hi", speaker="*VIP")],
        backend="faster-whisper",
        model="large-v3",
    )
    text = tw.write_markdown(t, tmp_path / "t.md").read_text(encoding="utf-8")
    front = text.split("---\n")[1]
    # The bare "*VIP" would be a YAML alias; it must appear quoted.
    assert '"*VIP"' in front


def test_markdown_has_frontmatter_and_turns(tmp_path):
    text = tw.write_markdown(_sample(), tmp_path / "t.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    assert 'backend: "faster-whisper"' in text
    assert 'speakers: ["SPEAKER_00", "SPEAKER_01"]' in text
    assert "**SPEAKER_00:** Hello there" in text


@pytest.mark.parametrize("value", ["null", "true", "2026-08-10", "001", "hello\tworld"])
def test_yaml_string_scalars_preserve_string_type(value):
    rendered = tw._yaml_scalar(value)

    assert json.loads(rendered) == value


def test_write_formats_writes_requested_and_skips_unknown(tmp_path):
    txt = tmp_path / "meeting.txt"
    txt.write_text("plain")
    written = tw.write_formats(_sample(), txt, ["json", "vtt", "txt", "bogus"])
    names = sorted(p.name for p in written)
    assert names == ["meeting.json", "meeting.vtt"]  # txt and bogus skipped
    assert all(p.exists() for p in written)


def test_transcript_to_dict_and_write_json_words_metadata_and_formatting(tmp_path):
    t = Transcript(
        segments=[
            TranscriptSegment(
                0.1234,
                1.5678,
                "  Caf\u00e9 time  ",
                speaker="SPEAKER_00",
                confidence=0.92,
                words=(
                    TranscriptWord(
                        0.1234, 0.7896, "Caf\u00e9", confidence=0.95, speaker="SPEAKER_00"
                    ),
                    TranscriptWord(0.8001, 1.5678, "time", confidence=0.88, speaker=None),
                ),
            )
        ],
        language="fr",
        duration=1.57,
        backend="mlx",
        model="whisper-large-v3",
        metadata={"source": "unit", "speaker_names": {"SPEAKER_00": {"name": "Alice"}}},
    )
    payload = tw.transcript_to_dict(t)
    assert payload == {
        "schema": tw.JSON_SCHEMA,
        "language": "fr",
        "duration": 1.57,
        "backend": "mlx",
        "model": "whisper-large-v3",
        "speakers": ["SPEAKER_00"],
        "metadata": {"source": "unit", "speaker_names": {"SPEAKER_00": {"name": "Alice"}}},
        "segments": [
            {
                "start": 0.123,
                "end": 1.568,
                "text": "Caf\u00e9 time",
                "speaker": "SPEAKER_00",
                "confidence": 0.92,
                "words": [
                    {
                        "start": 0.123,
                        "end": 0.79,
                        "text": "Caf\u00e9",
                        "speaker": "SPEAKER_00",
                        "confidence": 0.95,
                    },
                    {
                        "start": 0.8,
                        "end": 1.568,
                        "text": "time",
                        "speaker": None,
                        "confidence": 0.88,
                    },
                ],
            }
        ],
    }

    out = tw.write_json(t, tmp_path / "unicode.json")
    raw = out.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert '\n  "schema":' in raw
    assert "Caf\u00e9" in raw
    assert "\\u00e9" not in raw


def test_vtt_srt_and_markdown_skip_blanks_resolve_names_and_handle_unlabeled(tmp_path):
    t = Transcript(
        segments=[
            TranscriptSegment(0.0, 0.5, "   ", speaker="SPEAKER_00"),
            TranscriptSegment(0.5, 1.5, "  Hello  ", speaker="SPEAKER_00"),
            TranscriptSegment(1.5, 2.5, "world", speaker="SPEAKER_00"),
            TranscriptSegment(2.5, 3.0, "\t\n", speaker=None),
            TranscriptSegment(3.0, 4.0, "Narrator line", speaker=None),
        ],
        language="en",
        duration=4.0,
        backend="faster-whisper",
        model="small",
        metadata={"speaker_names": {"SPEAKER_00": {"name": "Alice"}}},
    )

    vtt = tw.write_vtt(t, tmp_path / "t.vtt").read_text(encoding="utf-8")
    assert vtt == (
        "WEBVTT\n"
        "\n"
        "00:00:00.500 --> 00:00:01.500\n"
        "<v Alice>Hello\n"
        "\n"
        "00:00:01.500 --> 00:00:02.500\n"
        "<v Alice>world\n"
        "\n"
        "00:00:03.000 --> 00:00:04.000\n"
        "Narrator line\n"
    )

    srt = tw.write_srt(t, tmp_path / "t.srt").read_text(encoding="utf-8")
    assert srt == (
        "1\n"
        "00:00:00,500 --> 00:00:01,500\n"
        "Alice: Hello\n"
        "\n"
        "2\n"
        "00:00:01,500 --> 00:00:02,500\n"
        "Alice: world\n"
        "\n"
        "3\n"
        "00:00:03,000 --> 00:00:04,000\n"
        "Narrator line\n"
    )

    md = tw.write_markdown(
        t,
        tmp_path / "t.md",
        extra={"flag_t": True, "flag_f": False, "empty_val": None, "count": 3, "tags": ["a", "b"]},
    ).read_text(encoding="utf-8")
    assert md == (
        "---\n"
        'backend: "faster-whisper"\n'
        'model: "small"\n'
        'language: "en"\n'
        "duration: 4.0\n"
        'speakers: ["SPEAKER_00"]\n'
        "flag_t: true\n"
        "flag_f: false\n"
        "empty_val: null\n"
        "count: 3\n"
        'tags: ["a", "b"]\n'
        "---\n"
        "\n"
        "**Alice:** Hello world\n"
        "\n"
        "Narrator line\n"
    )


def test_yaml_scalar_types_validate_output_formats_and_case_insensitive_write(tmp_path):
    assert tw._yaml_scalar(None) == "null"
    assert tw._yaml_scalar(True) == "true"
    assert tw._yaml_scalar(False) == "false"
    assert tw._yaml_scalar(42) == "42"
    assert tw._yaml_scalar(3.5) == "3.5"
    assert tw._yaml_scalar("caf\u00e9") == '"caf\u00e9"'

    assert tw.validate_output_formats(None) == []
    assert tw.validate_output_formats(" , ") == []
    assert tw.validate_output_formats(" JSON , vtt , json , TXT , md , srt ") == [
        "json",
        "vtt",
        "txt",
        "md",
        "srt",
    ]
    with pytest.raises(
        ValueError, match=r"Unknown format: foo, bar\. Choose from: json, vtt, srt, md"
    ):
        tw.validate_output_formats("foo, json, bar, foo")

    txt = tmp_path / "clip.txt"
    txt.write_text("hi", encoding="utf-8")
    written = tw.write_formats(_sample(), txt, ["JSON", "SRT", "MD"])
    assert [p.name for p in written] == ["clip.json", "clip.srt", "clip.md"]
