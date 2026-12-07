"""Tests for deterministic transcription evaluation metrics."""

import json

import pytest

from scribe.evaluation import (
    NORMALIZATION_VERSION,
    EvaluationSample,
    NormalizationConfig,
    align_edit_counts,
    compare_evaluations,
    evaluate_samples,
    normalize_chars,
    normalize_words,
    wilson_interval,
    word_edit_distance,
)


def test_normalize_words_has_explicit_unicode_case_and_punctuation_policy() -> None:
    assert normalize_words("Hello, WORLD!") == ("hello", "world")
    assert normalize_words(
        "Hello, WORLD!",
        NormalizationConfig(case_sensitive=True, strip_punctuation=False),
    ) == ("Hello,", "WORLD!")


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        (("the", "cat"), ("the", "cat"), 0),
        (("the", "cat"), ("the", "dog"), 1),
        (("the", "cat"), ("the", "small", "cat"), 1),
        (("the", "small", "cat"), ("the", "cat"), 1),
        ((), ("unexpected",), 1),
    ],
)
def test_word_edit_distance(reference, hypothesis, expected) -> None:
    assert word_edit_distance(reference, hypothesis) == expected


def test_evaluate_samples_micro_averages_wer_and_real_time_factor() -> None:
    evaluation = evaluate_samples(
        [
            EvaluationSample("a", "the cat sat", "the dog sat", 10.0, 1.0),
            EvaluationSample(
                "b",
                "hello world",
                "hello brave world",
                5.0,
                0.5,
                metadata={"backend": "local"},
            ),
        ]
    )

    assert evaluation.sample_count == 2
    assert evaluation.reference_words == 5
    assert evaluation.word_errors == 2
    assert evaluation.word_error_rate == pytest.approx(0.4)
    assert evaluation.real_time_factor == pytest.approx(0.1)
    assert evaluation.exact_match_rate == 0.0
    assert evaluation.samples[1].metadata == {"backend": "local"}
    json.dumps(evaluation.to_dict())


def test_empty_reference_is_reported_without_non_finite_json() -> None:
    evaluation = evaluate_samples(
        [
            EvaluationSample("silence", "", "noise", 1.0, 0.1),
            EvaluationSample("speech", "hello", "hello", 1.0, 0.1),
        ]
    )

    assert evaluation.samples[0].word_error_rate is None
    assert evaluation.word_error_rate == 1.0


def test_evaluation_sample_rejects_invalid_measurements() -> None:
    with pytest.raises(ValueError, match="sample_id"):
        EvaluationSample("", "a", "a", 1.0, 1.0)
    with pytest.raises(ValueError, match="audio_seconds"):
        EvaluationSample("a", "a", "a", 0.0, 1.0)
    with pytest.raises(ValueError, match="processing_seconds"):
        EvaluationSample("a", "a", "a", 1.0, -1.0)
    with pytest.raises(ValueError, match="audio_seconds"):
        EvaluationSample("a", "a", "a", float("nan"), 1.0)
    with pytest.raises(ValueError, match="processing_seconds"):
        EvaluationSample("a", "a", "a", 1.0, float("inf"))


def test_evaluate_samples_requires_reference_evidence() -> None:
    with pytest.raises(ValueError, match="at least one evaluation sample"):
        evaluate_samples([])
    with pytest.raises(ValueError, match="at least one reference word"):
        evaluate_samples([EvaluationSample("silence", "", "", 1.0, 0.1)])


def test_number_safe_and_contraction_normalization_v2() -> None:
    """Issue #107: contractions, currency, decimals, and times stay single tokens."""
    assert normalize_words("Don't pay $3.50 for e-mail, it's 10:30.") == (
        "don't",
        "pay",
        "$3.50",
        "for",
        "e",
        "mail",
        "it's",
        "10:30",
    )
    assert normalize_words("I don't know") == ("i", "don't", "know")
    assert len(normalize_words("I don't know")) == 3
    assert normalize_words("costs -3.5% or €20 and \u221215") == (
        "costs",
        "-3.5%",
        "or",
        "€20",
        "and",
        "-15",
    )
    assert normalize_words("नमस्ते दुनिया") == ("नमस्ते", "दुनिया")
    assert NormalizationConfig().identity == NORMALIZATION_VERSION
    assert (
        NormalizationConfig(case_sensitive=True, strip_punctuation=False).identity
        == f"{NORMALIZATION_VERSION};case=sensitive;punct=keep"
    )


def test_cer_and_unspaced_scripts_primary_metric() -> None:
    """Issue #107: CER on base-plus-marks units gives 0.1 on the Chinese repro."""
    evaluation = evaluate_samples(
        [
            EvaluationSample(
                "zh-1",
                "我们明天早上九点开会",
                "我们明天早上十点开会",
                3.0,
                0.3,
                metadata={"language": "zh-CN"},
            ),
            EvaluationSample(
                "ja-1",
                "今日は良い天気です",
                "今日は良い元気です",
                2.5,
                0.25,
                metadata={"language": "ja"},
            ),
            EvaluationSample(
                "en-1",
                "I don't know",
                "I do not know",
                2.0,
                0.2,
                metadata={"language": "en"},
            ),
        ],
        resamples=200,
        seed=7,
    )
    zh, ja, en = evaluation.samples
    assert zh.primary_metric == "cer"
    assert zh.char_error_rate == pytest.approx(0.1)
    assert zh.char_edits.substitutions == 1
    assert zh.char_edits.deletions == 0
    assert zh.char_edits.insertions == 0

    assert ja.primary_metric == "cer"
    assert ja.char_error_rate == pytest.approx(1 / 9)
    assert en.primary_metric == "wer"
    assert en.reference_words == 3
    assert en.word_edits.substitutions == 1
    assert en.word_edits.insertions == 1
    assert en.word_edits.deletions == 0

    assert evaluation.by_language["zh"].primary_metric == "cer"
    assert evaluation.by_language["ja"].primary_metric == "cer"
    assert evaluation.by_language["en"].primary_metric == "wer"
    # Combining marks stay attached to their base in CER units.
    assert normalize_chars("नमस्ते") == ("न", "म", "स्", "ते")


def test_edit_counts_sdi_invariants_and_bootstrap_reproducibility() -> None:
    from hypothesis import given
    from hypothesis import strategies as st

    @given(
        ref=st.lists(st.sampled_from(["a", "b", "c", "d"]), max_size=12),
        hyp=st.lists(st.sampled_from(["a", "b", "c", "d"]), max_size=12),
    )
    def _check(ref: list[str], hyp: list[str]) -> None:
        edits = align_edit_counts(ref, hyp)
        assert edits.distance == edits.substitutions + edits.deletions + edits.insertions
        assert len(ref) - edits.deletions + edits.insertions == len(hyp)

    _check()

    samples = [
        EvaluationSample(
            f"s{i}",
            "alpha beta gamma",
            "alpha beta delta" if i % 2 else "alpha beta gamma",
            2.0,
            0.2,
        )
        for i in range(10)
    ]
    run_a = evaluate_samples(samples, resamples=500, seed=1234)
    run_b = evaluate_samples(samples, resamples=500, seed=1234)
    assert run_a.word_error_rate_ci == run_b.word_error_rate_ci
    assert run_a.char_error_rate_ci == run_b.char_error_rate_ci
    assert run_a.word_error_rate_ci.seed == 1234
    assert (
        0.0
        <= run_a.word_error_rate_ci.low
        <= run_a.word_error_rate
        <= run_a.word_error_rate_ci.high
    )

    ci = wilson_interval(5, 10)
    assert ci.method == "wilson"
    assert 0.2 < ci.low < 0.5 < ci.high < 0.8


def test_paired_comparison_computes_interval_and_refuses_mismatched_ids() -> None:
    baseline = [
        EvaluationSample("s1", "one two three", "one two four", 2.0, 0.4),
        EvaluationSample("s2", "red green blue", "red yellow blue", 2.0, 0.4),
        EvaluationSample("s3", "alpha beta", "alpha gamma", 2.0, 0.4),
    ]
    candidate = [
        EvaluationSample("s1", "one two three", "one two three", 2.0, 0.3),
        EvaluationSample("s2", "red green blue", "red green blue", 2.0, 0.3),
        EvaluationSample("s3", "alpha beta", "alpha beta", 2.0, 0.3),
    ]
    comp1 = compare_evaluations(baseline, candidate, resamples=500, seed=99)
    comp2 = compare_evaluations(baseline, candidate, resamples=500, seed=99)
    assert comp1 == comp2
    assert comp1.wer_diff < 0
    assert comp1.wer_diff_ci.high <= 0.0
    assert comp1.cer_diff < 0

    with pytest.raises(ValueError, match="identical sample ids"):
        compare_evaluations(baseline, candidate[:2], resamples=50, seed=1)
