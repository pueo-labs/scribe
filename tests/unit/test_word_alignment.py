"""Tests for word-level speaker alignment and transcript resegmentation."""

from hypothesis import given
from hypothesis import strategies as st

from scribe.core.diarization.alignment import (
    align_diarization,
    align_words,
    resegment_by_words,
    resegment_transcript,
    word_speaker_support,
)
from scribe.core.diarization.base import DiarizationResult, SpeakerTurn
from scribe.models.transcript import Transcript, TranscriptSegment, TranscriptWord
from scribe.utils.transcript_writers import transcript_to_dict


def test_align_words_labels_each_word() -> None:
    words = (
        TranscriptWord(start=0.0, end=1.0, text="hello"),
        TranscriptWord(start=1.0, end=2.0, text="world"),
        TranscriptWord(start=5.0, end=6.0, text="later"),
    )
    turns = (
        SpeakerTurn(start=0.0, end=1.2, speaker="SPEAKER_00"),
        SpeakerTurn(start=1.2, end=3.0, speaker="SPEAKER_01"),
    )
    aligned = align_words(words, turns)
    assert len(aligned) == 3
    assert aligned[0].speaker == "SPEAKER_00"
    assert aligned[1].speaker == "SPEAKER_01"
    assert aligned[2].speaker is None


def test_resegment_by_words_splits_multi_speaker_segment() -> None:
    # A single segment where two speakers speak
    words = (
        # Whisper word tokens carry their own leading whitespace.
        TranscriptWord(start=0.0, end=0.8, text=" Can"),
        TranscriptWord(start=0.8, end=1.2, text=" we"),
        TranscriptWord(start=1.2, end=1.8, text=" ship?"),
        TranscriptWord(start=3.0, end=3.5, text=" No,"),
        TranscriptWord(start=3.5, end=4.2, text=" Friday."),
    )
    segment = TranscriptSegment(
        start=0.0,
        end=4.5,
        text="Can we ship? No, Friday.",
        words=words,
    )
    turns = (
        SpeakerTurn(start=0.0, end=2.0, speaker="NICK"),
        SpeakerTurn(start=2.5, end=5.0, speaker="SARAH"),
    )

    subsegments = resegment_by_words(segment, turns)
    assert len(subsegments) == 2
    assert subsegments[0].speaker == "NICK"
    assert subsegments[0].text == "Can we ship?"
    assert subsegments[0].start == 0.0
    assert subsegments[0].end == 1.8

    assert subsegments[1].speaker == "SARAH"
    assert subsegments[1].text == "No, Friday."
    assert subsegments[1].start == 3.0
    assert subsegments[1].end == 4.2


def test_gap_words_inherit_neighbor_speaker_instead_of_splitting() -> None:
    # "the" falls in the silence between two turns of the same speaker.
    words = (
        TranscriptWord(start=0.0, end=0.5, text=" Ship"),
        TranscriptWord(start=0.55, end=0.7, text=" the"),
        TranscriptWord(start=0.8, end=1.2, text=" build."),
    )
    segment = TranscriptSegment(start=0.0, end=1.2, text=" Ship the build.", words=words)
    turns = (
        SpeakerTurn(start=0.0, end=0.52, speaker="SPEAKER_00"),
        SpeakerTurn(start=0.75, end=1.3, speaker="SPEAKER_00"),
    )
    result = resegment_by_words(segment, turns)
    assert len(result) == 1
    assert result[0].speaker == "SPEAKER_00"
    assert all(w.speaker == "SPEAKER_00" for w in result[0].words or ())


def test_single_speaker_segment_keeps_original_text_and_timing() -> None:
    words = (
        TranscriptWord(start=0.1, end=0.5, text=" Hello"),
        TranscriptWord(start=0.5, end=0.9, text=" there."),
    )
    segment = TranscriptSegment(start=0.0, end=1.0, text=" Hello there.", words=words)
    turns = (SpeakerTurn(start=0.0, end=1.0, speaker="SPEAKER_01"),)
    (only,) = resegment_by_words(segment, turns)
    assert only.text == " Hello there."
    assert (only.start, only.end) == (0.0, 1.0)
    assert only.speaker == "SPEAKER_01"


def test_split_text_has_no_spaces_injected_between_cjk_tokens() -> None:
    words = (
        TranscriptWord(start=0.0, end=0.4, text="你好"),
        TranscriptWord(start=0.4, end=0.8, text="世界。"),
        TranscriptWord(start=2.0, end=2.4, text="谢谢"),
    )
    segment = TranscriptSegment(start=0.0, end=2.4, text="你好世界。谢谢", words=words)
    turns = (
        SpeakerTurn(start=0.0, end=1.0, speaker="SPEAKER_00"),
        SpeakerTurn(start=1.5, end=3.0, speaker="SPEAKER_01"),
    )
    first, second = resegment_by_words(segment, turns)
    assert first.text == "你好世界。"
    assert second.text == "谢谢"


def test_resegment_falls_back_gracefully_without_words() -> None:
    segment = TranscriptSegment(
        start=0.0,
        end=3.0,
        text="Whole segment without word timestamps",
        words=None,
    )
    turns = (SpeakerTurn(start=0.0, end=2.5, speaker="SPEAKER_00"),)
    transcript = Transcript(
        segments=[segment],
        duration=3.0,
        backend="faster-whisper",
    )
    resegmented = resegment_transcript(transcript, turns)
    assert len(resegmented.segments) == 1
    assert resegmented.segments[0].speaker == "SPEAKER_00"


def test_align_diarization_records_metadata() -> None:
    segment = TranscriptSegment(start=0.0, end=1.0, text="test")
    transcript = Transcript(segments=[segment], duration=1.0)
    result = DiarizationResult(
        turns=(SpeakerTurn(0.0, 1.0, "SPEAKER_00"),),
        backend="nemotron",
        model="nvidia/Nemotron-3-Diarization",
        speaker_count=1,
        speaker_limit_reached=False,
        metadata={"mode": "offline"},
    )
    aligned = align_diarization(transcript, result)
    assert aligned.segments[0].speaker == "SPEAKER_00"
    assert "diarization" in aligned.metadata
    assert aligned.metadata["diarization"]["backend"] == "nemotron"
    assert aligned.metadata["diarization"]["model"] == "nvidia/Nemotron-3-Diarization"
    assert aligned.metadata["diarization"]["speaker_count"] == 1


def test_transcript_to_dict_serializes_words() -> None:
    words = (
        TranscriptWord(start=0.0, end=0.5, text="Hello", speaker="SPEAKER_00"),
        TranscriptWord(start=0.5, end=1.0, text="world", speaker="SPEAKER_00"),
    )
    segment = TranscriptSegment(
        start=0.0,
        end=1.0,
        text="Hello world",
        speaker="SPEAKER_00",
        words=words,
    )
    transcript = Transcript(segments=[segment], duration=1.0)
    d = transcript_to_dict(transcript)
    seg_data = d["segments"][0]
    assert "words" in seg_data
    assert len(seg_data["words"]) == 2
    assert seg_data["words"][0]["text"] == "Hello"
    assert seg_data["words"][0]["speaker"] == "SPEAKER_00"


@given(
    words_data=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=50.0),
            st.floats(min_value=0.1, max_value=2.0),
            st.sampled_from(["cat", "dog", "fox"]),
        ),
        min_size=1,
        max_size=10,
    ),
    turns_data=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=60.0),
            st.floats(min_value=0.1, max_value=5.0),
            st.sampled_from(["SPEAKER_00", "SPEAKER_01"]),
        ),
        min_size=0,
        max_size=5,
    ),
)
def test_word_resegmentation_is_total_and_deterministic(
    words_data: list[tuple[float, float, str]],
    turns_data: list[tuple[float, float, str]],
) -> None:
    # Construct strictly monotonic non-overlapping words
    words: list[TranscriptWord] = []
    curr = 0.0
    for offset, dur, text in words_data:
        start = curr + offset
        end = start + dur
        words.append(TranscriptWord(start=start, end=end, text=text))
        curr = end + 0.01

    turns = [
        SpeakerTurn(start=start, end=start + dur, speaker=spk) for start, dur, spk in turns_data
    ]

    segment = TranscriptSegment(
        start=words[0].start,
        end=words[-1].end,
        text=" ".join(w.text for w in words),
        words=tuple(words),
    )
    transcript = Transcript(segments=[segment], duration=words[-1].end)

    resegmented1 = resegment_transcript(transcript, turns)
    resegmented2 = resegment_transcript(transcript, turns)

    assert len(resegmented1.segments) >= 1
    # No word is dropped or duplicated by resegmentation.
    out_words = [w for s in resegmented1.segments for w in (s.words or ())]
    assert [(w.start, w.text) for w in out_words] == [(w.start, w.text) for w in words]
    # Determinism
    assert [s.speaker for s in resegmented1.segments] == [s.speaker for s in resegmented2.segments]
    assert [s.text for s in resegmented1.segments] == [s.text for s in resegmented2.segments]


def _w(start: float, end: float, text: str, speaker: str | None) -> TranscriptWord:
    return TranscriptWord(start=start, end=end, text=text, speaker=speaker)


def test_short_sentence_split_between_speakers_takes_majority() -> None:
    from scribe.core.diarization.alignment import smooth_word_speakers

    words = [
        _w(0.0, 0.4, " That", "B"),
        _w(0.4, 0.7, " sounds", "B"),
        _w(0.7, 0.9, " like", "B"),
        _w(0.9, 1.0, " a", "A"),
        _w(1.0, 1.4, " great", "A"),
        _w(1.4, 2.4, " idea.", "A"),
    ]
    assert {w.speaker for w in smooth_word_speakers(words)} == {"A"}


def test_island_inside_long_sentence_is_absorbed() -> None:
    from scribe.core.diarization.alignment import smooth_word_speakers

    words = [_w(i * 0.3, i * 0.3 + 0.25, f" w{i}", "A") for i in range(12)]
    words[6] = _w(1.8, 2.05, " think", "B")
    words[-1] = _w(3.3, 3.55, " done.", "A")
    assert {w.speaker for w in smooth_word_speakers(words)} == {"A"}


def test_real_turn_inside_long_sentence_is_kept() -> None:
    from scribe.core.diarization.alignment import smooth_word_speakers

    words = [_w(i * 0.3, i * 0.3 + 0.25, f" a{i}", "A") for i in range(8)]
    words += [_w(2.4 + i * 0.3, 2.65 + i * 0.3, f" b{i}", "B") for i in range(8)]
    smoothed = smooth_word_speakers(words)
    assert [w.speaker for w in smoothed] == ["A"] * 8 + ["B"] * 8


def test_one_word_backchannel_sentence_is_kept() -> None:
    from scribe.core.diarization.alignment import smooth_word_speakers

    words = [
        _w(0.0, 0.3, " We", "A"),
        _w(0.3, 0.6, " shipped", "A"),
        _w(0.6, 1.0, " it.", "A"),
        _w(1.1, 1.3, " Yeah.", "B"),
        _w(1.4, 1.8, " Great.", "A"),
    ]
    assert [w.speaker for w in smooth_word_speakers(words)] == ["A", "A", "A", "B", "A"]


def test_smoothing_crosses_segment_boundaries() -> None:
    first = TranscriptSegment(
        start=0.0, end=0.4, text=" Is", words=(TranscriptWord(start=0.0, end=0.4, text=" Is"),)
    )
    second = TranscriptSegment(
        start=0.4,
        end=1.6,
        text=" he? Sure.",
        words=(
            TranscriptWord(start=0.4, end=0.8, text=" he?"),
            TranscriptWord(start=1.2, end=1.6, text=" Sure."),
        ),
    )
    turns = (
        SpeakerTurn(start=0.0, end=0.42, speaker="A"),
        SpeakerTurn(start=0.42, end=1.0, speaker="B"),
        SpeakerTurn(start=1.1, end=1.7, speaker="A"),
    )
    result = resegment_transcript(Transcript(segments=[first, second]), turns)
    words = [w for seg in result.segments for w in (seg.words or ())]
    # "Is" and "he?" straddle a segment boundary but form one sentence: one speaker.
    assert words[0].speaker == words[1].speaker
    assert words[2].speaker == "A"


def _interjection_words() -> tuple[TranscriptWord, ...]:
    return (
        TranscriptWord(start=0.0, end=0.35, text=" We"),
        TranscriptWord(start=0.35, end=0.70, text=" should"),
        TranscriptWord(start=0.70, end=1.05, text=" go"),
        TranscriptWord(start=1.05, end=1.35, text=" no"),
        TranscriptWord(start=1.35, end=1.70, text=" wait"),
        TranscriptWord(start=1.70, end=2.20, text=" here."),
    )


def _export_words(transcript: Transcript) -> list[TranscriptWord]:
    return [word for segment in transcript.segments for word in (segment.words or ())]


def test_unique_short_interjection_stays_with_its_speaker() -> None:
    words = _interjection_words()
    turns = (
        SpeakerTurn(start=0.0, end=1.05, speaker="A"),
        SpeakerTurn(start=1.05, end=1.35, speaker="B"),
        SpeakerTurn(start=1.35, end=2.20, speaker="A"),
    )
    raw = align_words(words, turns)
    assert [word.speaker for word in raw] == ["A", "A", "A", "B", "A", "A"]
    assert word_speaker_support(words[3].start, words[3].end, turns) == ("B", "strong")

    segment = TranscriptSegment(
        start=0.0,
        end=2.20,
        text="We should go no wait here.",
        words=words,
    )
    exported = resegment_transcript(Transcript(segments=[segment], duration=2.20), turns)
    exported_words = _export_words(exported)
    assert [word.speaker for word in exported_words] == ["A", "A", "A", "B", "A", "A"]
    assert [(word.start, word.end, word.text) for word in exported_words] == [
        (word.start, word.end, word.text) for word in words
    ]
    structured = transcript_to_dict(exported)
    speakers = [word["speaker"] for segment in structured["segments"] for word in segment["words"]]
    assert speakers[3] == "B"
    assert "no" in structured["segments"][1]["text"]


def test_boundary_straddle_does_not_invent_a_second_speaker() -> None:
    words = _interjection_words()
    # Most of "no" belongs to A. B only covers the last 20 ms.
    turns = (
        SpeakerTurn(start=0.0, end=1.33, speaker="A"),
        SpeakerTurn(start=1.33, end=1.37, speaker="B"),
        SpeakerTurn(start=1.37, end=2.20, speaker="A"),
    )
    assert word_speaker_support(words[3].start, words[3].end, turns) == ("A", "weak")
    segment = TranscriptSegment(start=0.0, end=2.20, text="We should go no wait here.", words=words)
    exported = resegment_transcript(Transcript(segments=[segment], duration=2.20), turns)
    assert {word.speaker for word in _export_words(exported)} == {"A"}


def test_tie_and_missing_overlap_are_not_strong_attribution() -> None:
    word = TranscriptWord(start=1.0, end=1.4, text=" no")
    tie_turns = (
        SpeakerTurn(start=1.0, end=1.2, speaker="A"),
        SpeakerTurn(start=1.2, end=1.4, speaker="B"),
    )
    assert word_speaker_support(word.start, word.end, tie_turns) == ("A", "tie")

    gap_turns = (SpeakerTurn(start=0.0, end=0.4, speaker="A"),)
    assert word_speaker_support(word.start, word.end, gap_turns) == (None, "none")

    words = (
        TranscriptWord(start=0.0, end=0.4, text=" We"),
        word,
        TranscriptWord(start=1.4, end=1.9, text=" wait."),
    )
    segment = TranscriptSegment(start=0.0, end=1.9, text="We no wait.", words=words)
    exported = resegment_transcript(Transcript(segments=[segment], duration=1.9), tie_turns)
    # The tie is not protected, so the export does not positively attribute it to B.
    assert word_speaker_support(word.start, word.end, tie_turns)[1] != "strong"
    assert "B" not in [item.speaker for item in _export_words(exported)]


def test_punctuated_backchannel_keeps_text_and_time_anchors() -> None:
    words = (
        TranscriptWord(start=0.0, end=0.3, text=" We"),
        TranscriptWord(start=0.3, end=0.6, text=" shipped"),
        TranscriptWord(start=0.6, end=1.0, text=" it."),
        TranscriptWord(start=1.2, end=1.5, text=" Yeah."),
        TranscriptWord(start=1.6, end=2.0, text=" Great."),
    )
    turns = (
        SpeakerTurn(start=0.0, end=1.05, speaker="A"),
        SpeakerTurn(start=1.15, end=1.55, speaker="B"),
        SpeakerTurn(start=1.55, end=2.05, speaker="A"),
    )
    segment = TranscriptSegment(start=0.0, end=2.0, text="We shipped it. Yeah. Great.", words=words)
    exported = resegment_transcript(Transcript(segments=[segment], duration=2.0), turns)
    exported_words = _export_words(exported)
    assert [word.speaker for word in exported_words] == ["A", "A", "A", "B", "A"]
    assert [(word.start, word.end, word.text) for word in exported_words] == [
        (word.start, word.end, word.text) for word in words
    ]
