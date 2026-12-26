"""
Unit tests for OpenAITranscriber.
"""

import wave
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import httpx2
import numpy as np
import pytest
from pydub import AudioSegment

from scribe.core.openai_api import (
    ChunkPlan,
    OpenAITranscriber,
    _bounded_chunk_endpoints,
    _deduplicate_overlap,
    _join_chunk_texts,
)
from scribe.exceptions import CircuitBreakerOpen, TranscriptionError


class TestOpenAITranscriber:
    """Test OpenAITranscriber functionality."""

    def test_init(self):
        """Test initialization."""
        with patch("scribe.core.openai_api.OpenAI") as mock_openai:
            transcriber = OpenAITranscriber(api_key="sk-test", model="gpt-4o")
            assert transcriber.api_key == "sk-test"
            assert transcriber.model == "gpt-4o"
            mock_openai.assert_called_once_with(api_key="sk-test")

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.open", create=True)
    @patch("scribe.core.openai_api.verify_file_content")
    @patch("scribe.core.openai_api.get_audio_duration")
    def test_transcribe_success(
        self, mock_duration, mock_verify, mock_open, mock_openai_class, tmp_path: Path
    ):
        """Test successful transcription."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client

        # Mock transcription response
        mock_response = Mock()
        mock_response.text = "Transcribed text"
        # Avoid the 'int(response.duration)' TypeError
        if hasattr(mock_response, "duration"):
            del mock_response.duration
        mock_client.audio.transcriptions.create.return_value = mock_response

        # Mock duration
        mock_duration.return_value = 100.0

        transcriber = OpenAITranscriber(api_key="sk-test")

        # Mock file handle
        mock_file = Mock()
        mock_open.return_value.__enter__.return_value = mock_file

        audio_path = tmp_path / "test.wav"
        audio_path.write_bytes(b"audio")
        result = transcriber.transcribe(audio_path)

        assert result.name == "test_transcription.txt"
        assert mock_client.audio.transcriptions.create.called

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.open", create=True)
    @patch("scribe.core.openai_api.get_audio_duration")
    def test_transcribe_failure(self, mock_duration, mock_open, mock_openai_class, tmp_path: Path):
        """Test transcription failure."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        from openai import APIConnectionError

        mock_client.audio.transcriptions.create.side_effect = APIConnectionError(
            request=httpx2.Request("POST", "https://example.invalid/audio")
        )

        # Mock duration
        mock_duration.return_value = 100.0

        transcriber = OpenAITranscriber(api_key="sk-test")

        audio_path = tmp_path / "test.wav"
        audio_path.write_bytes(b"audio")
        with pytest.raises(TranscriptionError, match="OpenAI transcription failed"):
            transcriber.transcribe(audio_path)

    @patch("scribe.core.openai_api.OpenAI")
    def test_format_transcript_response_text(self, mock_openai):
        """Test formatting a text response."""
        transcriber = OpenAITranscriber(api_key="sk-test")
        response = Mock()
        response.text = "Hello world"
        if hasattr(response, "duration"):
            del response.duration

        formatted = transcriber._format_transcript_response(
            response, Path("meeting_2026-06-01.wav")
        )
        assert "Hello world" in formatted
        assert "meeting" in formatted
        assert "2026-06-01" in formatted

    @patch("scribe.core.openai_api.OpenAI")
    def test_format_transcript_response_json(self, mock_openai):
        """Test formatting a JSON response with segments."""
        transcriber = OpenAITranscriber(api_key="sk-test")
        response = Mock()
        response.text = '{"segments": [{"start": 0, "end": 1, "text": "Hi"}]}'
        response.duration = 60

        # Mocking segments as if it was a dict or object
        response.segments = [{"start": 0, "end": 1, "text": "Hi"}]

        formatted = transcriber._format_transcript_response(response, Path("test.wav"))
        assert "Hi" in formatted
        assert "[00:00:00]" in formatted

    @patch("scribe.core.openai_api.OpenAI")
    def test_diarize_model_merges_same_speaker_fragments(self, mock_openai):
        """diarized_json fragments from one speaker become one turn per speaker change."""
        transcriber = OpenAITranscriber(api_key="sk-test", model="gpt-4o-transcribe-diarize")
        response = Mock()
        response.duration = 12.0
        response.segments = [
            Mock(start=0.0, end=0.6, text=" Good morning,", speaker="A"),
            Mock(start=0.8, end=1.1, text=" everyone.", speaker="A"),
            Mock(start=4.6, end=5.0, text=" Thanks,", speaker="B"),
            Mock(start=5.1, end=5.4, text=" David.", speaker="B"),
            Mock(start=10.0, end=10.4, text=" Yes.", speaker="A"),
        ]

        transcript = transcriber._response_to_transcript(response)
        assert [(s.speaker, s.text) for s in transcript.segments] == [
            ("A", "Good morning, everyone."),
            ("B", "Thanks, David."),
            ("A", "Yes."),
        ]
        formatted = transcriber._format_transcript_response(response, Path("m.wav"))
        assert "[00:00:00] A: Good morning, everyone." in formatted
        assert "[00:00:04] B: Thanks, David." in formatted

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.open", create=True)
    @patch("scribe.core.openai_api.verify_file_content")
    @patch("scribe.core.openai_api.get_audio_duration", return_value=None)
    def test_diarize_model_requests_diarized_json(
        self, _duration, _verify, mock_open, mock_openai_class, tmp_path: Path
    ):
        """Speaker labels require diarized_json; granularities and prompts are rejected."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        response = Mock(segments=[], text="hi")
        del response.duration
        mock_client.audio.transcriptions.create.return_value = response

        transcriber = OpenAITranscriber(api_key="sk-test", model="gpt-4o-transcribe-diarize")
        audio_path = tmp_path / "test.wav"
        audio_path.write_bytes(b"audio")
        transcriber.transcribe_with_server_chunking(
            audio_path, tmp_path / "out.txt", prompt="glossary"
        )

        kwargs = mock_client.audio.transcriptions.create.call_args.kwargs
        assert kwargs["response_format"] == "diarized_json"
        assert kwargs["chunking_strategy"] == "auto"
        assert "timestamp_granularities" not in kwargs
        assert "prompt" not in kwargs

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.get_logger")
    @patch("scribe.core.openai_api.get_audio_duration")
    @patch("scribe.core.openai_api.OpenAITranscriber.standardize_audio")
    @patch("scribe.core.openai_api.OpenAITranscriber.split_audio_on_silence")
    @patch("scribe.core.openai_api.OpenAITranscriber.transcribe_chunk")
    @patch("scribe.core.openai_api.open", create=True)
    @patch("scribe.core.openai_api.verify_file_content")
    def test_transcribe_client_side_chunking_trigger(
        self,
        mock_verify,
        mock_open,
        mock_transcribe_chunk,
        mock_split,
        mock_standardize,
        mock_duration,
        mock_logger,
        mock_openai,
        tmp_path: Path,
    ):
        """Test that large files trigger client-side chunking."""
        transcriber = OpenAITranscriber(api_key="sk-test")

        # Mock duration to be > 1300 seconds
        mock_duration.return_value = 1400.0

        mock_standardize.return_value = Path("standardized.wav")
        mock_split.return_value = [Path("chunk1.wav"), Path("chunk2.wav")]
        mock_transcribe_chunk.return_value = (True, "Chunk text")

        audio_path = tmp_path / "large_audio.wav"
        audio_path.write_bytes(b"audio")
        result = transcriber.transcribe(audio_path)

        assert result.name == "large_audio_transcription.txt"
        assert transcriber.use_server_chunking is False
        assert mock_transcribe_chunk.call_count == 2

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.AudioSegment")
    def test_standardize_audio(self, mock_audio_segment, mock_openai):
        """Test audio standardization."""
        transcriber = OpenAITranscriber(api_key="sk-test")

        mock_audio = MagicMock()
        mock_audio_segment.from_file.return_value = mock_audio
        mock_audio.__len__.return_value = 10000
        mock_audio.channels = 1
        mock_audio.frame_rate = 44100
        mock_audio.dBFS = -20.0
        mock_audio.set_frame_rate.return_value = mock_audio
        mock_audio.set_channels.return_value = mock_audio
        mock_audio.normalize.return_value = mock_audio

        audio_path = Path("test.mp3")
        result = transcriber.standardize_audio(audio_path)

        assert result.name == "test_standardized.mp3"
        assert mock_audio.export.called

    def test_bounded_chunk_endpoints_enforces_cap_without_silence(self):
        """Hard boundaries balance chunks and protect the duration cap without silence."""
        assert _bounded_chunk_endpoints([], duration_ms=130_000, cap_ms=60_000) == [
            43_333,
            86_666,
            130_000,
        ]

    def test_bounded_chunk_endpoints_prefers_useful_silence(self):
        """Useful silence near each balanced target is preferred over an early split."""
        assert _bounded_chunk_endpoints(
            [5_000, 40_000, 90_000, 130_000, 130_000, 140_000],
            duration_ms=130_000,
            cap_ms=60_000,
        ) == [40_000, 90_000, 130_000]

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.subprocess.run")
    @patch("scribe.core.openai_api.get_ffmpeg_path", return_value=Path("ffmpeg"))
    @patch("scribe.core.openai_api.get_audio_duration", return_value=130.0)
    @patch("scribe.core.openai_api._load_native_audio_core", side_effect=ModuleNotFoundError)
    def test_split_audio_falls_back_and_enforces_cap(
        self,
        _mock_import,
        mock_duration,
        _mock_ffmpeg_path,
        mock_run,
        _mock_openai,
    ):
        """The portable root install chunks safely without the Rust extension."""
        transcriber = OpenAITranscriber(api_key="sk-test")

        chunks = transcriber.split_audio_on_silence(Path("long.mp3"), max_chunk_minutes=1)

        assert chunks == [
            Path("long_chunk_1.mp3"),
            Path("long_chunk_2.mp3"),
            Path("long_chunk_3.mp3"),
        ]
        assert mock_duration.call_count == 1
        assert mock_run.call_count == 3
        durations = [call.args[0][call.args[0].index("-t") + 1] for call in mock_run.call_args_list]
        assert durations == ["43.633", "43.933", "43.634"]
        assert all(float(duration) <= 60 for duration in durations)
        assert all("48k" in call.args[0] for call in mock_run.call_args_list)

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.subprocess.run")
    @patch("scribe.core.openai_api.get_ffmpeg_path", return_value=Path("ffmpeg"))
    @patch("scribe.core.openai_api.get_audio_duration", return_value=130.0)
    @patch("scribe.core.openai_api._load_native_audio_core")
    def test_split_audio_uses_native_silence_and_bounds_old_core_results(
        self,
        mock_import,
        mock_duration,
        _mock_ffmpeg_path,
        mock_run,
        _mock_openai,
    ):
        """Candidate timestamps from old native builds cannot bypass the hard cap."""
        native_core = Mock()
        native_core.get_audio_dbfs.return_value = -20.0
        native_core.get_split_timestamps.return_value = [45_000, 130_000]
        mock_import.return_value = native_core
        transcriber = OpenAITranscriber(api_key="sk-test")

        chunks = transcriber.split_audio_on_silence(
            Path("long.mp3"), max_chunk_minutes=1, keep_silence_ms=0
        )

        assert len(chunks) == 3
        mock_duration.assert_not_called()
        native_core.get_split_timestamps.assert_called_once_with(
            "long.mp3",
            min_silence_ms=500,
            silence_thresh_db=-50.0,
            max_duration_ms=59_750,
        )
        durations = [call.args[0][call.args[0].index("-t") + 1] for call in mock_run.call_args_list]
        assert durations == ["45.000", "42.500", "42.500"]

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.subprocess.run")
    @patch("scribe.core.openai_api.get_ffmpeg_path", return_value=Path("ffmpeg"))
    @patch("scribe.core.openai_api.get_audio_duration", return_value=130.0)
    @patch("scribe.core.openai_api._load_native_audio_core")
    def test_split_audio_recovers_from_native_analysis_failure(
        self,
        mock_import,
        mock_duration,
        _mock_ffmpeg_path,
        mock_run,
        _mock_openai,
        caplog,
    ):
        """A broken native extension degrades visibly to portable duration splits."""
        native_core = Mock()
        native_core.get_audio_dbfs.side_effect = RuntimeError("decoder rejected media")
        mock_import.return_value = native_core
        transcriber = OpenAITranscriber(api_key="sk-test")

        chunks = transcriber.split_audio_on_silence(
            Path("long.mp3"), max_chunk_minutes=1, keep_silence_ms=0
        )

        assert len(chunks) == 3
        mock_duration.assert_called_once_with(Path("long.mp3"))
        assert mock_run.call_count == 3
        assert "portable duration-based chunking" in caplog.text

    @patch("scribe.core.openai_api.OpenAI")
    @patch("scribe.core.openai_api.subprocess.run")
    @patch("scribe.core.openai_api.get_ffmpeg_path", return_value=Path("ffmpeg"))
    @patch("scribe.core.openai_api.get_audio_duration", return_value=None)
    @patch("scribe.core.openai_api._load_native_audio_core", side_effect=ModuleNotFoundError)
    def test_split_audio_fails_when_duration_is_unavailable(
        self,
        _mock_import,
        _mock_duration,
        _mock_ffmpeg_path,
        mock_run,
        _mock_openai,
    ):
        """Unknown duration is an actionable failure, never an empty success."""
        transcriber = OpenAITranscriber(api_key="sk-test")

        with pytest.raises(TranscriptionError, match="determine audio duration"):
            transcriber.split_audio_on_silence(Path("bad.mp3"))

        mock_run.assert_not_called()

    @patch("scribe.core.openai_api.OpenAITranscriber.transcribe")
    def test_transcribe_with_openai_function(self, mock_transcribe):
        """Test the transcribe_with_openai convenience function."""
        from scribe.core.openai_api import transcribe_with_openai

        mock_transcribe.return_value = Path("output.txt")

        result = transcribe_with_openai(Path("test.wav"), api_key="sk-test")
        assert result == Path("output.txt")
        mock_transcribe.assert_called_once()


def test_file_default_sends_languages_without_a_text_format(tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    response = type("Speech", (), {"text": "hola", "languages": [{"code": "es"}]})()
    with (
        patch("scribe.core.openai_api.OpenAI") as client_class,
        patch("scribe.core.openai_api.get_audio_duration", return_value=10.0),
        patch("scribe.core.openai_api.verify_file_content"),
    ):
        client_class.return_value.audio.transcriptions.create.return_value = response
        transcriber = OpenAITranscriber(api_key="sk-test", language="es")
        transcriber.transcribe_with_server_chunking(audio, tmp_path / "out.txt")
    request = client_class.return_value.audio.transcriptions.create.call_args.kwargs
    assert request["model"] == "gpt-transcribe"
    assert request["languages"] == ["es"]
    assert "language" not in request
    assert "response_format" not in request
    assert transcriber.last_transcript is not None
    assert transcriber.last_transcript.language == "es"


@pytest.mark.parametrize("language", [None, "es", "ja"])
@pytest.mark.parametrize("model", ["gpt-4o-transcribe", "gpt-4o-transcribe-diarize"])
def test_explicit_language_reaches_server_and_client_chunks(language, model, tmp_path):
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"audio")
    with (
        patch("scribe.core.openai_api.OpenAI") as client_class,
        patch("scribe.core.openai_api.get_audio_duration", return_value=10.0),
        patch("scribe.core.openai_api.verify_file_content"),
        patch("scribe.core.openai_api.ensure_api_circuit_closed"),
        patch("scribe.core.openai_api.record_api_success"),
    ):
        client_class.return_value.audio.transcriptions.create.return_value = "recognized speech"
        transcriber = OpenAITranscriber(api_key="sk-test", model=model, language=language)
        transcriber.transcribe_with_server_chunking(audio, tmp_path / "out.txt")
        assert transcriber.transcribe_chunk(audio, retries=1) == (True, "recognized speech")
    requests = client_class.return_value.audio.transcriptions.create.call_args_list
    assert len(requests) == 2
    for request in requests:
        if language is None:
            assert "language" not in request.kwargs
        else:
            assert request.kwargs["language"] == language
    assert transcriber.last_transcript.language == language
    assert transcriber.last_transcript.metadata["language_probability"] is None


@pytest.mark.parametrize(
    ("duration_ms", "expected_endpoints"),
    [
        (539_751, [269_875, 539_751]),
        (540_150, [270_075, 540_150]),
        (1_078_301, [359_433, 718_867, 1_078_301]),
        (1_078_305, [359_435, 718_870, 1_078_305]),
    ],
)
def test_bounded_chunk_endpoints_avoids_tiny_tail_chunks(
    duration_ms: int, expected_endpoints: list[int]
) -> None:
    """Boundary durations match Rust and keep every chunk at least 30 seconds."""
    cap_ms = 539_150
    endpoints = _bounded_chunk_endpoints([], duration_ms=duration_ms, cap_ms=cap_ms)
    assert endpoints == expected_endpoints
    starts = [0, *endpoints[:-1]]
    lengths = [end - start for start, end in zip(starts, endpoints, strict=True)]
    assert all(30_000 <= length <= cap_ms for length in lengths)


@pytest.mark.parametrize("bad_cap", [-5, 0, 1])
def test_bounded_chunk_endpoints_rejects_cap_below_two(bad_cap: int) -> None:
    with pytest.raises(ValueError, match="cap_ms must be at least 2"):
        _bounded_chunk_endpoints([1], duration_ms=3, cap_ms=bad_cap)


def test_bounded_chunk_endpoints_property_invariants() -> None:
    from hypothesis import given, settings
    from hypothesis import strategies as st

    @settings(deadline=None)
    @given(
        cap_ms=st.integers(min_value=2, max_value=600_000),
        multiplier=st.integers(min_value=1, max_value=40),
        extra_ms=st.integers(min_value=0, max_value=600_000),
        silences=st.lists(st.integers(min_value=-100, max_value=4_000_000), max_size=25),
    )
    def _check(cap_ms: int, multiplier: int, extra_ms: int, silences: list[int]) -> None:
        duration_ms = max(1, cap_ms * multiplier + (extra_ms % cap_ms))
        endpoints = _bounded_chunk_endpoints(silences, duration_ms=duration_ms, cap_ms=cap_ms)
        assert endpoints[-1] == duration_ms
        prev = 0
        for end in endpoints:
            assert prev < end <= duration_ms
            assert end - prev <= cap_ms
            prev = end

    _check()


@patch("scribe.core.openai_api.OpenAI")
@patch("scribe.core.openai_api.subprocess.run")
@patch("scribe.core.openai_api.get_ffmpeg_path", return_value=Path("ffmpeg"))
@patch("scribe.core.openai_api._load_native_audio_core")
def test_silence_cut_padding_stays_within_half_min_silence(
    mock_import,
    _mock_ffmpeg_path,
    mock_run,
    _mock_openai,
) -> None:
    """Padding around a silence midpoint never reaches past min_silence_len_ms / 2."""
    native_core = Mock()
    native_core.get_audio_dbfs.return_value = -20.0
    native_core.get_split_timestamps.return_value = [45_000, 90_000, 130_000]
    mock_import.return_value = native_core

    transcriber = OpenAITranscriber(api_key="sk-test")
    transcriber.split_audio_on_silence(
        Path("talk.mp3"),
        max_chunk_minutes=1,
        min_silence_len_ms=500,
        keep_silence_ms=300,
    )

    # First chunk ends at silence 45.000s, padded by 250ms (half of 500ms), not 300ms.
    first_args = mock_run.call_args_list[0].args[0]
    second_args = mock_run.call_args_list[1].args[0]
    assert first_args[first_args.index("-t") + 1] == "45.250"
    assert second_args[second_args.index("-ss") + 1] == "44.750"
    assert transcriber._last_chunk_plans[0].hard_cut_after is False


def test_hard_cut_overlap_deduplicates_boundary_words() -> None:
    assert _deduplicate_overlap(
        "we discussed the quarterly budget", "budget forecast for next"
    ) == ("forecast for next")
    assert _deduplicate_overlap("alpha beta gamma.", "Beta gamma delta") == "delta"
    joined = _join_chunk_texts(
        ["first chunk ends with overlap word", "overlap word starts second chunk"],
        hard_cut_boundaries=[True],
    )
    assert (
        " ".join(text for _, text in joined)
        == "first chunk ends with overlap word starts second chunk"
    )
    # Silence cuts do not strip intentional repeated words across chunks.
    silence_joined = _join_chunk_texts(
        ["chorus line", "chorus line"],
        hard_cut_boundaries=[False],
    )
    assert silence_joined == [(0, "chorus line"), (1, "chorus line")]


def test_openai_client_chunk_hard_cut_deduplicates_in_output(tmp_path: Path) -> None:
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    chunk1 = tmp_path / "talk_standardized_chunk_1.mp3"
    chunk2 = tmp_path / "talk_standardized_chunk_2.mp3"
    chunk1.write_bytes(b"chunk1")
    chunk2.write_bytes(b"chunk2")
    out = tmp_path / "talk_out.txt"

    class StubTranscriptions:
        def create(self, **kwargs):
            name = Path(kwargs["file"].name).name
            if name.endswith("_chunk_1.mp3"):
                text = "Start of meeting with a long sentence ending on sentinelword " + (
                    "ok " * 25
                )
                return type("R", (), {"text": text.strip() + " sentinelword"})()
            return type(
                "R",
                (),
                {"text": "sentinelword continues cleanly into the second half of the talk."},
            )()

    with (
        patch("scribe.core.openai_api.OpenAI") as mock_openai,
        patch("scribe.core.openai_api.get_audio_duration", return_value=1400.0),
        patch("scribe.core.openai_api.time.sleep"),
        patch("scribe.core.openai_api.ensure_api_circuit_closed"),
        patch("scribe.core.openai_api.record_api_success"),
    ):
        mock_openai.return_value = type(
            "Client", (), {"audio": type("Audio", (), {"transcriptions": StubTranscriptions()})()}
        )()
        transcriber = OpenAITranscriber(api_key="sk-test")

        def fake_split(_path: Path, **_kw):
            transcriber._last_chunk_plans = [
                ChunkPlan(1, chunk1, 0, 700_000, hard_cut_before=False, hard_cut_after=True),
                ChunkPlan(
                    2, chunk2, 700_000, 1_400_000, hard_cut_before=True, hard_cut_after=False
                ),
            ]
            return [chunk1, chunk2]

        with (
            patch.object(transcriber, "standardize_audio", return_value=tmp_path / "talk_std.mp3"),
            patch.object(transcriber, "split_audio_on_silence", side_effect=fake_split),
        ):
            result = transcriber.transcribe(audio, out, cleanup_temp=False)

    content = result.read_text(encoding="utf-8")
    assert content.count("sentinelword") == 2  # once mid-chunk1, once at boundary (not doubled)
    assert "sentinelword sentinelword" not in content
    assert "continues cleanly into the second half" in content


def test_openai_middle_chunk_failure_produces_partial_transcript_and_raises(tmp_path: Path) -> None:
    """Issue #106: a failed middle chunk preserves partial text and never reports complete."""
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    chunks = [tmp_path / f"talk_standardized_chunk_{idx}.mp3" for idx in (1, 2, 3)]
    for chunk in chunks:
        chunk.write_bytes(b"chunk")
    out = tmp_path / "talk_out.txt"

    class StubTranscriptions:
        def create(self, **kwargs):
            name = Path(kwargs["file"].name).name
            if name.endswith("_chunk_2.mp3"):
                raise ValueError("simulated provider failure")
            return type("R", (), {"text": f"text of {name}"})()

    with (
        patch("scribe.core.openai_api.OpenAI") as mock_openai,
        patch("scribe.core.openai_api.get_audio_duration", return_value=1400.0),
        patch("scribe.core.openai_api.time.sleep"),
        patch("scribe.core.openai_api.ensure_api_circuit_closed"),
        patch("scribe.core.openai_api.record_api_success"),
    ):
        mock_openai.return_value = type(
            "Client", (), {"audio": type("Audio", (), {"transcriptions": StubTranscriptions()})()}
        )()
        transcriber = OpenAITranscriber(api_key="sk-test")

        def fake_split(_path: Path, **_kw):
            transcriber._last_chunk_plans = [
                ChunkPlan(1, chunks[0], 0, 466_000, hard_cut_after=True),
                ChunkPlan(
                    2, chunks[1], 466_000, 933_000, hard_cut_before=True, hard_cut_after=True
                ),
                ChunkPlan(3, chunks[2], 933_000, 1_400_000, hard_cut_before=True),
            ]
            return chunks

        with (
            patch.object(transcriber, "standardize_audio", return_value=tmp_path / "talk_std.mp3"),
            patch.object(transcriber, "split_audio_on_silence", side_effect=fake_split),
            pytest.raises(TranscriptionError, match="00:07:46-00:15:33") as exc_info,
        ):
            transcriber.transcribe(audio, out, cleanup_temp=False)

    assert not out.exists()
    partial = tmp_path / "talk_out.partial.txt"
    assert partial.exists()
    body = partial.read_text(encoding="utf-8")
    assert "INCOMPLETE TRANSCRIPT" in body
    assert "text of talk_standardized_chunk_1.mp3" in body
    assert "text of talk_standardized_chunk_3.mp3" in body
    assert "00:07:46 to 00:15:33" in body
    assert exc_info.value.context["outcome"] == "partial"
    assert exc_info.value.context["failed_chunks"] == [2]
    assert exc_info.value.context["missing_ranges"] == ["00:07:46-00:15:33"]
    assert exc_info.value.context["partial_transcript"] == str(partial)
    assert transcriber.last_transcript is not None
    assert transcriber.last_transcript.metadata["partial"] is True


def test_openai_all_chunks_failing_raises_without_partial_file(tmp_path: Path) -> None:
    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    chunks = [tmp_path / f"talk_chunk_{idx}.mp3" for idx in (1, 2)]
    for chunk in chunks:
        chunk.write_bytes(b"chunk")
    out = tmp_path / "talk_out.txt"

    with (
        patch("scribe.core.openai_api.OpenAI") as mock_openai,
        patch("scribe.core.openai_api.get_audio_duration", return_value=1400.0),
        patch("scribe.core.openai_api.time.sleep"),
        patch("scribe.core.openai_api.ensure_api_circuit_closed"),
    ):
        mock_openai.return_value.audio.transcriptions.create.side_effect = ValueError("boom")
        transcriber = OpenAITranscriber(api_key="sk-test")
        with (
            patch.object(transcriber, "standardize_audio", return_value=tmp_path / "talk_std.mp3"),
            patch.object(transcriber, "split_audio_on_silence", return_value=chunks),
            pytest.raises(TranscriptionError, match="No transcripts generated"),
        ):
            transcriber.transcribe(audio, out, cleanup_temp=False)

    assert not out.exists()
    assert not (tmp_path / "talk_out.partial.txt").exists()


def test_openai_auth_error_stops_chunk_loop_early(tmp_path: Path) -> None:
    from openai import AuthenticationError

    audio = tmp_path / "talk.wav"
    audio.write_bytes(b"audio")
    chunks = [tmp_path / f"talk_chunk_{idx}.mp3" for idx in (1, 2, 3)]
    for chunk in chunks:
        chunk.write_bytes(b"chunk")

    calls = 0

    def fail_auth(**_kwargs):
        nonlocal calls
        calls += 1
        response = httpx2.Response(
            401, request=httpx2.Request("POST", "https://example.invalid/audio")
        )
        raise AuthenticationError("invalid api key", response=response, body=None)

    with (
        patch("scribe.core.openai_api.OpenAI") as mock_openai,
        patch("scribe.core.openai_api.get_audio_duration", return_value=1400.0),
        patch("scribe.core.openai_api.time.sleep"),
        patch("scribe.core.openai_api.ensure_api_circuit_closed"),
    ):
        mock_openai.return_value.audio.transcriptions.create.side_effect = fail_auth
        transcriber = OpenAITranscriber(api_key="sk-test")
        with (
            patch.object(transcriber, "standardize_audio", return_value=tmp_path / "talk_std.mp3"),
            patch.object(transcriber, "split_audio_on_silence", return_value=chunks),
            pytest.raises(TranscriptionError, match="No transcripts generated"),
        ):
            transcriber.transcribe(audio, tmp_path / "out.txt", cleanup_temp=False)

    assert calls == 1


def test_cli_openai_partial_chunk_failure_exits_one_with_partial_session_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from typer.testing import CliRunner

    from scribe.cli.main import app
    from scribe.models.config import ScribeConfig

    archive = tmp_path / "archive"
    audio = tmp_path / "long_talk.wav"
    audio.write_bytes(b"RIFF" + b"\x00" * 64)
    partial_file = tmp_path / "long_talk_transcription.partial.txt"
    partial_file.write_text(
        "Status: INCOMPLETE TRANSCRIPT (partial)\nChunk 1 ok\n", encoding="utf-8"
    )

    monkeypatch.setattr("scribe.config_file.CONFIG_PATH", tmp_path / "absent.toml")
    monkeypatch.setitem(ScribeConfig.model_config, "env_file", None)
    monkeypatch.setenv("SCRIBE_OUTPUT_FOLDER", str(archive))
    monkeypatch.setenv("SCRIBE_LOG_FOLDER", str(tmp_path / "logs"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")

    def fake_openai_transcribe(self, _audio_path, **_kwargs):
        raise TranscriptionError(
            "OpenAI transcription incomplete: 1 of 3 chunks failed (missing 00:08:59-00:17:58); "
            "partial transcript saved",
            context={
                "outcome": "partial",
                "completed_chunks": 2,
                "total_chunks": 3,
                "failed_chunks": [2],
                "missing_ranges": ["00:08:59-00:17:58"],
                "partial_transcript": str(partial_file),
            },
        )

    monkeypatch.setattr("scribe.core.transcriber.Converter", Mock())
    monkeypatch.setattr("scribe.core.transcriber.validate_audio_file", lambda *_a, **_kw: None)
    monkeypatch.setattr("scribe.utils.audio.get_audio_duration", lambda *_a: 1400.0)
    monkeypatch.setattr(
        "scribe.core.openai_api.OpenAITranscriber.transcribe", fake_openai_transcribe
    )
    monkeypatch.setattr("scribe.cli.main.setup_logging", Mock())

    result = CliRunner().invoke(
        app,
        ["transcribe", str(audio), "--method", "openai", "--no-docx", "--quality", "accurate"],
    )

    assert result.exit_code == 1
    summaries = list(archive.glob("*_session_summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["outcome"] == "partial"
    assert summary["success"] is False
    assert str(partial_file) in summary["files_created"]
    assert "00:08:59-00:17:58" in summary["error_message"]


def _run_chunks(tmp_path: Path, answers: list[object]) -> OpenAITranscriber:
    """Transcribe one stub chunk per answer; an exception answer is raised."""
    audio = tmp_path / "talk.mp3"
    audio.write_bytes(b"x" * 200)
    chunks = [tmp_path / f"c{index}.mp3" for index in range(len(answers))]
    for chunk in chunks:
        chunk.write_bytes(b"x")
    with patch("scribe.core.openai_api.OpenAI"):
        transcriber = OpenAITranscriber(api_key="sk-test", use_server_chunking=False)
    with (
        patch.object(transcriber, "standardize_audio", return_value=chunks[0]),
        patch.object(transcriber, "split_audio_on_silence", return_value=chunks),
        patch.object(transcriber, "transcribe_chunk", side_effect=answers),
        patch("scribe.core.openai_api.get_audio_duration", return_value=30.0),
        patch("scribe.core.openai_api.time.sleep"),
    ):
        transcriber.transcribe(audio, tmp_path / "out.txt")
    return transcriber


def test_an_outage_keeps_the_chunks_already_transcribed(tmp_path: Path) -> None:
    with pytest.raises(TranscriptionError, match="partial transcript saved") as raised:
        _run_chunks(tmp_path, [(True, "Paid words."), CircuitBreakerOpen("OpenAI is unavailable")])
    assert raised.value.context["missing_ranges"]
    assert "Paid words." in (tmp_path / "out.partial.txt").read_text(encoding="utf-8")


def test_a_silent_chunk_is_not_a_failure(tmp_path: Path) -> None:
    long = "Words spoken before the break and long enough to be a real transcript file."
    transcriber = _run_chunks(tmp_path, [(True, long), (True, ""), (True, "Back again now.")])
    text = (tmp_path / "out.txt").read_text(encoding="utf-8")
    assert long in text
    assert "Back again now." in text
    assert transcriber.last_transcript is not None
    assert [item.text for item in transcriber.last_transcript.segments] == [long, "Back again now."]


@pytest.mark.requires_ffmpeg
def test_a_person_on_one_channel_is_kept(tmp_path: Path) -> None:
    rate, second = 16000, 16000
    tone = (8000 * np.sin(np.arange(20 * second) / 5)).astype(np.int16)
    left, right = tone.copy(), tone.copy()
    left[10 * second :] = 0
    right[: 10 * second] = 0
    source = tmp_path / "call.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(np.column_stack([left, right]).tobytes())
    with patch("scribe.core.openai_api.OpenAI"):
        transcriber = OpenAITranscriber(api_key="sk-test")
    result = AudioSegment.from_file(str(transcriber.standardize_audio(source)))
    assert result[2000:8000].dBFS > -30
    assert result[12000:18000].dBFS > -30


def test_words_after_a_silent_part_are_not_taken_for_overlap() -> None:
    texts = ["we agreed to ship on friday", "", "ship on friday is what bob said"]
    joined = _join_chunk_texts(texts, hard_cut_boundaries=[True, True])
    assert joined == [(0, texts[0]), (2, texts[2])]
