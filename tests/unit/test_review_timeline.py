"""Numeric meaning, time index equivalence, and long-recording comparison work."""

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.core.language_evidence import scan_bounds
from scribe.models.transcript import Transcript, TranscriptSegment, TranscriptWord
from scribe.models.transcription_review import AcousticPass, LanguageWindow
from scribe.utils.review_timeline import TimedTextIndex
from scribe.utils.transcript_review import _tokens, compare_passes
from tests.unit.test_transcription_review import acoustic, audio_file, transcript


@pytest.mark.parametrize(
    "first,second",
    [
        ("-15", "15"),
        ("+15", "-15"),
        ("15%", "15"),
        ("$15", "15"),
        ("€15", "$15"),
        ("€15", "15"),
        ("15€", "15"),
        ("15€", "15$"),
        ("15\u066a", "15"),
        ("-$15", "+$15"),
        ("±15", "15"),
        ("15‰", "15%"),
        ("₹15.5", "₹15.6"),
        ("\u221215", "15"),
    ],
)
def test_attached_numeric_semantics_require_review(tmp_path, first, second):
    source = audio_file(tmp_path / "source.wav")
    spans = compare_passes(
        transcript("The value is " + first), acoustic(source, "The value is " + second)
    )
    assert any("numeric disagreement" in span.reasons for span in spans)


@pytest.mark.parametrize(
    "first,second",
    [
        ("Hello, world!", "hello world"),
        ("The value is $15.", "the value is $15"),
        ("The value is \u221215", "the value is -15"),
        ("The value is \uff04\uff11\uff15\uff05", "the value is $15%"),
        ("The value is 15€.", "the value is 15€"),
        ("The value is \uff11\uff15\uff04", "the value is 15$"),
    ],
)
def test_ordinary_punctuation_and_unicode_numeric_controls(tmp_path, first, second):
    source = audio_file(tmp_path / "source.wav")
    assert compare_passes(transcript(first), acoustic(source, second)) == []


@given(
    st.lists(
        st.tuples(
            st.integers(0, 300),
            st.integers(0, 40),
            st.sampled_from(["one", "two", "", " "]),
            st.booleans(),
        ),
        max_size=30,
    ),
    st.integers(0, 300),
    st.integers(1, 50),
)
def test_index_preserves_midpoint_order_and_exact_overlap(items, start, length):
    end = start + length
    fragments = [(a, a + duration, text) for a, duration, text, _ in items]
    primary = Transcript(
        [
            TranscriptSegment(
                a,
                a + duration,
                text,
                words=(TranscriptWord(a, a + duration, text),) if words else None,
            )
            for a, duration, text, words in items
        ]
    )
    index = TimedTextIndex.build(primary)
    expected_text = " ".join(text for a, b, text in fragments if start <= (a + b) / 2 < end).strip()
    expected_overlap = any(text.strip() and a < end and b > start for a, b, text in fragments)
    assert index.text_at(start, end) == expected_text
    assert index.has_text(start, end) == expected_overlap


def test_four_hour_comparison_reads_each_source_segment_once(tmp_path):
    class CountedSegments(list):
        visits = 0

        def __iter__(self):
            for segment in super().__iter__():
                self.visits += 1
                yield segment

    duration = 4 * 3600
    segments = [
        TranscriptSegment(
            start,
            start + 5,
            " ".join(f"word{i}" for i in range(10)),
            words=tuple(
                TranscriptWord(start + i / 2, start + (i + 1) / 2, f"word{i}") for i in range(10)
            ),
        )
        for start in range(0, duration, 5)
    ]
    left, right = CountedSegments(segments), CountedSegments(segments)
    primary = Transcript(left, duration=duration)
    secondary = replace(
        acoustic(audio_file(tmp_path / "source.wav")),
        transcript=Transcript(right, duration=duration),
        normalized_seconds=duration,
        windows=[
            LanguageWindow(start, end, (("en", 0.95),), end - start, "speech", ((start, end),))
            for start, end in scan_bounds(duration)
        ],
    )
    assert compare_passes(primary, secondary) == []
    assert left.visits == right.visits == len(segments)


def test_tokens_preserve_combining_marks_and_unspaced_scripts() -> None:
    """Issue #108: Devanagari, Arabic, and SE-Asian combining marks stay attached."""
    assert _tokens("दुनिया") != _tokens("दूनिया")
    assert _tokens("किताब") != _tokens("कीताब")
    assert _tokens("नमस्ते दुनिया") == ["नमस्ते", "दुनिया"]
    assert len(_tokens("مرحبا")) == len(_tokens("مَرْحَبًا")) == 1
    assert _tokens("costs -3.5% or €20") == ["costs", "-3.5%", "or", "€20"]

    thai_tokens = _tokens("พรุ่งนี้")
    assert "".join(thai_tokens) == "พรุ่งนี้"
    assert len(thai_tokens) == 4


@pytest.mark.parametrize(
    "word",
    [
        "दुनिया",  # Hindi
        "दूनिया",  # Hindi long vowel
        "বাংলাদেশ",  # Bengali
        "தமிழ்நாடு",  # Tamil
        "مَرْحَبًا",  # Arabic with harakat
        "พรุ่งนี้",  # Thai
        "မြန်မာ",  # Burmese
    ],
)
def test_tokens_never_drop_code_points_on_multilingual_words(word: str) -> None:
    import unicodedata

    expected = unicodedata.normalize("NFKC", word).casefold()
    pieces = _tokens(word)
    assert pieces
    assert "".join(pieces) == expected


def test_edge_timing_shift_across_15s_boundary_does_not_flag() -> None:
    """Issue #109 repro: identical word shifting midpoint from 14.99 to 15.02 flags nothing."""

    def make_transcript(a: float, b: float, middle: str = "meeting") -> Transcript:
        words = (
            TranscriptWord(13.5, 14.2, "the"),
            TranscriptWord(a, b, middle),
            TranscriptWord(15.5, 16.0, "starts"),
        )
        return Transcript(
            segments=[TranscriptSegment(13.5, 16.0, f"the {middle} starts", words=words)],
            duration=30.0,
        )

    secondary = AcousticPass(make_transcript(14.62, 15.42), [], [], 0.0, "", "", 30.0)
    assert compare_passes(make_transcript(14.60, 15.38), secondary) == []

    # A genuine substitution straddling the 15 s boundary is flagged exactly once.
    changed_secondary = AcousticPass(
        make_transcript(14.62, 15.42, "briefing"), [], [], 0.0, "", "", 30.0
    )
    spans = compare_passes(make_transcript(14.60, 15.38, "meeting"), changed_secondary)
    assert len(spans) == 1
    assert "replace" in spans[0].reasons
    assert "meeting" in spans[0].primary
    assert "briefing" in spans[0].secondary


def test_segment_level_primary_and_word_level_secondary_across_edge_do_not_double_flag() -> None:
    """Issue #109: segment-level primary spanning 15 s edge aligns cleanly with secondary words."""
    primary = Transcript(
        segments=[TranscriptSegment(13.5, 16.0, "the meeting starts")],
        duration=30.0,
    )
    secondary_words = (
        TranscriptWord(13.5, 14.2, "the"),
        TranscriptWord(14.62, 15.42, "meeting"),
        TranscriptWord(15.5, 16.0, "starts"),
    )
    secondary = AcousticPass(
        Transcript(
            segments=[TranscriptSegment(13.5, 16.0, "the meeting starts", words=secondary_words)],
            duration=30.0,
        ),
        [],
        [],
        0.0,
        "",
        "",
        30.0,
    )
    assert compare_passes(primary, secondary) == []

    # Distant identical words (2 s vs 28 s) remain genuine coverage disagreements in both buckets.
    distant_primary = Transcript(segments=[TranscriptSegment(1.5, 2.5, "hello")], duration=30.0)
    distant_secondary = AcousticPass(
        Transcript(segments=[TranscriptSegment(27.5, 28.5, "hello")], duration=30.0),
        [],
        [],
        0.0,
        "",
        "",
        30.0,
    )
    distant_spans = compare_passes(distant_primary, distant_secondary)
    assert len(distant_spans) == 2


def test_token_limit_refusal_unchanged_after_edge_reconciliation() -> None:
    huge = " ".join(f"w{i}" for i in range(2050))
    primary = Transcript(segments=[TranscriptSegment(1.0, 10.0, huge)], duration=15.0)
    secondary = AcousticPass(
        Transcript(segments=[TranscriptSegment(1.0, 10.0, "short")], duration=15.0),
        [],
        [],
        0.0,
        "",
        "",
        15.0,
    )
    spans = compare_passes(primary, secondary)
    assert len(spans) == 1
    assert spans[0].reasons == ("comparison token limit; requires source review",)


@given(
    status=st.sampled_from(["speech", "no_speech", "uncertain"]),
    top_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    runner_fraction=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
def test_stable_language_threshold_has_no_redundant_clause(
    status: str, top_score: float, runner_fraction: float
) -> None:
    """Issue #113: stable_language depends solely on status == 'speech' and score >= 0.8."""
    runner_up = min(top_score, (1.0 - top_score) * runner_fraction)
    window = LanguageWindow(
        0.0,
        15.0,
        (("es", top_score), ("en", runner_up)),
        5.0,
        status,  # type: ignore[arg-type]
    )
    expected = "es" if status == "speech" and top_score >= 0.8 else None
    assert window.stable_language == expected
