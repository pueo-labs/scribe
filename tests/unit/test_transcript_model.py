"""Tests for the shared Transcript domain model (models/transcript.py)."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.models.transcript import Transcript, TranscriptSegment, TranscriptWord


def test_segment_rejects_end_before_start():
    with pytest.raises(ValueError, match="must be >= start"):
        TranscriptSegment(start=5.0, end=1.0, text="x")


def test_segment_rejects_negative_start():
    with pytest.raises(ValueError, match="non-negative"):
        TranscriptSegment(start=-1.0, end=1.0, text="x")


@pytest.mark.parametrize("bad", [-0.1, 1.1, 2.0])
def test_confidence_out_of_range_rejected(bad):
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        TranscriptSegment(start=0.0, end=1.0, text="x", confidence=bad)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        TranscriptWord(start=0.0, end=1.0, text="x", confidence=bad)


def test_speakers_first_appearance_order_and_dedup():
    t = Transcript(
        segments=[
            TranscriptSegment(0.0, 1.0, "a", speaker="S2"),
            TranscriptSegment(1.0, 2.0, "b", speaker="S1"),
            TranscriptSegment(2.0, 3.0, "c", speaker="S2"),
            TranscriptSegment(3.0, 4.0, "d", speaker=None),
        ]
    )
    assert t.speakers == ["S2", "S1"]
    assert t.has_speakers is True


def test_text_joins_nonblank_segments():
    t = Transcript(
        segments=[
            TranscriptSegment(0.0, 1.0, "  hello "),
            TranscriptSegment(1.0, 2.0, "   "),
            TranscriptSegment(2.0, 3.0, "world"),
        ]
    )
    assert t.text() == "hello world"


def test_iter_speaker_turns_groups_consecutive():
    segs = [
        TranscriptSegment(0.0, 1.0, "a", speaker="S1"),
        TranscriptSegment(1.0, 2.0, "b", speaker="S1"),
        TranscriptSegment(2.0, 3.0, "c", speaker="S2"),
        TranscriptSegment(3.0, 4.0, "d", speaker="S1"),
    ]
    turns = list(Transcript(segments=segs).iter_speaker_turns())
    assert [(spk, len(group)) for spk, group in turns] == [("S1", 2), ("S2", 1), ("S1", 1)]
    # Every segment appears exactly once across the turns.
    assert sum(len(group) for _, group in turns) == len(segs)


@st.composite
def _segments(draw):
    n = draw(st.integers(min_value=0, max_value=12))
    out = []
    for _ in range(n):
        start = draw(st.floats(min_value=0, max_value=1000, allow_nan=False, allow_infinity=False))
        length = draw(st.floats(min_value=0, max_value=60, allow_nan=False, allow_infinity=False))
        speaker = draw(st.sampled_from([None, "S1", "S2", "S3"]))
        out.append(TranscriptSegment(start=start, end=start + length, text="word", speaker=speaker))
    return out


@given(_segments())
def test_speakers_is_subset_in_order(segs):
    t = Transcript(segments=segs)
    # Distinct, in first-appearance order, and a subset of the labels present.
    assert len(t.speakers) == len(set(t.speakers))
    present = [s.speaker for s in segs if s.speaker]
    for label in t.speakers:
        assert label in present


@given(_segments())
def test_speaker_turns_cover_all_segments_once(segs):
    t = Transcript(segments=segs)
    flat = [s for _, group in t.iter_speaker_turns() for s in group]
    assert flat == segs


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (float("nan"), 1.0),
        (0.0, float("nan")),
        (float("inf"), float("inf")),
        (0.0, float("inf")),
    ],
)
def test_segment_rejects_non_finite_bounds(start: float, end: float):
    with pytest.raises(ValueError, match="finite"):
        TranscriptSegment(start=start, end=end, text="x")


def test_within_duration_trims_and_drops_eof_padding():
    w1 = TranscriptWord(0.5, 1.5, "hello")
    w2 = TranscriptWord(1.5, 3.0, "world")
    w3 = TranscriptWord(2.5, 3.5, "tail")
    seg = TranscriptSegment(0.5, 3.5, "hello world tail", words=(w1, w2, w3))

    # Segment starting at or past duration is dropped
    assert seg.within_duration(0.5) is None
    assert seg.within_duration(0.25) is None

    # Unchanged segment within duration returns the exact same object
    assert seg.within_duration(3.5) is seg
    assert seg.within_duration(10.0) is seg

    # Segment and words straddling duration are clamped; words at/past EOF are dropped
    trimmed = seg.within_duration(2.5)
    assert trimmed is not None
    assert trimmed.start == 0.5
    assert trimmed.end == 2.5
    assert trimmed.words == (
        TranscriptWord(0.5, 1.5, "hello"),
        TranscriptWord(1.5, 2.5, "world"),
    )

    # Word end exceeding duration when segment end <= duration still trims word
    word_overflow = TranscriptSegment(
        0.0,
        2.0,
        "a b",
        words=(TranscriptWord(0.0, 2.5, "a"),),
    )
    trimmed_word_only = word_overflow.within_duration(2.0)
    assert trimmed_word_only is not None
    assert trimmed_word_only.end == 2.0
    assert trimmed_word_only.words == (TranscriptWord(0.0, 2.0, "a"),)

    # Segment without words clamps end and preserves words=None
    plain = TranscriptSegment(1.0, 4.0, "plain")
    trimmed_plain = plain.within_duration(2.0)
    assert trimmed_plain is not None
    assert trimmed_plain.end == 2.0
    assert trimmed_plain.words is None


def test_speaker_name_has_speakers_and_empty_turns():
    empty = Transcript(segments=[])
    assert empty.has_speakers is False
    assert list(empty.iter_speaker_turns()) == []
    assert empty.speaker_name(None) is None
    assert empty.speaker_name("SPEAKER_00") == "SPEAKER_00"

    t = Transcript(
        segments=[TranscriptSegment(0.0, 1.0, "hi", speaker=None)],
        metadata={
            "speaker_names": {
                "SPEAKER_00": {"name": "Alice"},
                "SPEAKER_01": {"name": ""},
                "SPEAKER_02": "raw-string-not-dict",
                "SPEAKER_03": {"name": 42},
            }
        },
    )
    assert t.has_speakers is False
    assert t.speaker_name("SPEAKER_00") == "Alice"
    assert t.speaker_name("SPEAKER_01") == "SPEAKER_01"
    assert t.speaker_name("SPEAKER_02") == "SPEAKER_02"
    assert t.speaker_name("SPEAKER_03") == "42"
    assert t.speaker_name("SPEAKER_99") == "SPEAKER_99"
    assert t.speaker_name(None) is None
    assert t.speaker_name("") == ""
