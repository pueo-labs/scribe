"""Synthetic quiet intervals with no audio, model or provider dependency."""

import hashlib
import json
from dataclasses import replace

import pytest

from scribe.evaluation import EvaluationSample, NormalizationConfig
from scribe.evaluation.quiet_gaps import quiet_gap_metrics
from scripts.evaluate_transcripts import main

POLICY = NormalizationConfig()


def gap(key, text="", recording="synthetic-1", seconds=6):
    return EvaluationSample(
        key, "", text, seconds, 0, {"quiet_gap": "true", "recording_id": recording}
    )


def test_same_insertions_different_review_burden():
    burst = [gap(str(i), "yes " * 10 if not i else "") for i in range(10)]
    spread = [gap(str(i), "yes") for i in reversed(range(10))]
    result = quiet_gap_metrics(burst, POLICY, candidate=spread)
    assert result["baseline"] == {
        "total_gaps": 10,
        "affected_gaps": 1,
        "affected_fraction": 0.1,
        "inserted_words": 10,
        "quiet_seconds": 60,
        "inserted_words_per_quiet_minute": 10,
        "most_insertions_in_one_gap": 10,
        "recordings": 1,
    }
    assert result["candidate"]["affected_gaps"] == 10
    assert result["candidate"]["most_insertions_in_one_gap"] == 1
    assert result["candidate"]["inserted_words_per_quiet_minute"] == 10
    assert result["affected_fraction_delta"] == 0.9
    assert result["paired_recording_bootstrap_ci"] is None


def test_resample_by_recording_and_require_stable_pairing():
    rows = [gap("1", "yes"), gap("2", "yes"), gap("3", recording="synthetic-2")]
    other = [replace(x, hypothesis="") for x in rows]
    result = quiet_gap_metrics(rows, POLICY, candidate=other, seed=42, resamples=100)
    ci = result["paired_recording_bootstrap_ci"]
    assert result["affected_fraction_delta"] == pytest.approx(-2 / 3)
    assert (ci["low"], ci["high"], ci["seed"]) == (-1, 0, 42)
    assert result == quiet_gap_metrics(
        reversed(rows), POLICY, candidate=other, seed=42, resamples=100
    )


def test_no_annotated_gaps_is_not_a_perfect_result():
    rows = [replace(gap("a", "yes"), metadata={})]
    result = quiet_gap_metrics(rows, POLICY, candidate=rows)
    assert result["baseline"]["total_gaps"] == 0
    assert result["baseline"]["affected_fraction"] is None
    assert result["baseline"]["inserted_words_per_quiet_minute"] is None
    assert result["affected_fraction_delta"] is None


def test_policy_handles_punctuation_and_numeric_units():
    rows = [gap("a", "..."), gap("b", "$3.50"), gap("c", "東京")]
    assert quiet_gap_metrics(rows, POLICY)["baseline"]["affected_gaps"] == 2
    keep = NormalizationConfig(strip_punctuation=False)
    assert quiet_gap_metrics(rows, keep)["baseline"]["affected_gaps"] == 3


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([gap("a"), gap("a")], "duplicate"),
        ([replace(gap("a"), reference="soft speech")], "empty reference"),
        ([replace(gap("a"), metadata={"quiet_gap": "maybe"})], "true or false"),
        ([gap("a", recording=" ")], "recording_id"),
        ([gap("a", "word", seconds=1e-310)], "non-finite"),
    ],
)
def test_invalid_annotations(rows, message):
    with pytest.raises(ValueError, match=message):
        quiet_gap_metrics(rows, POLICY)


@pytest.mark.parametrize("other", [gap("b"), gap("a", seconds=2), gap("a", recording="other")])
def test_pair_mismatch_is_not_silently_dropped(other):
    with pytest.raises(ValueError, match=r"identifiers|identical"):
        quiet_gap_metrics([gap("a")], POLICY, candidate=[other])


def test_resampling_requires_a_positive_count():
    with pytest.raises(ValueError, match="resamples"):
        quiet_gap_metrics([], POLICY, resamples=0)


def test_command_keeps_report_free_of_transcript_and_ids(tmp_path, capsys):
    source = tmp_path / "private.jsonl"
    row = {
        "id": "private-sample",
        "reference": "",
        "hypothesis": "private content",
        "audio_seconds": 4,
        "processing_seconds": 0,
        "metadata": {"quiet_gap": "true", "recording_id": "private-recording"},
    }
    source.write_text(json.dumps(row), encoding="utf-8")
    original = source.read_bytes()
    args = [str(source), "--quiet-gaps"]
    assert main(args) == 0
    raw = capsys.readouterr().out
    assert "private" not in raw
    report = json.loads(raw)
    assert report["schema"] == "scribe.evaluation.quiet-gaps/v1"
    assert report["manifest_sha256"] == [hashlib.sha256(original).hexdigest()]
    assert report["baseline"]["inserted_words"] == 2
    assert "candidate" not in report
    second = tmp_path / "second.jsonl"
    second.write_text(json.dumps({**row, "hypothesis": ""}), encoding="utf-8")
    args += ["--compare", str(second)]
    output = tmp_path / "summary.json"
    assert main([*args, "--output", str(output)]) == 0
    assert json.loads(output.read_bytes())["affected_fraction_delta"] == -1
    for path in (source, second):
        assert main([*args, "--output", str(path)]) == 2
        assert "overwrite" in capsys.readouterr().err
    assert original == source.read_bytes()
