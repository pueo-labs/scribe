"""Archive search finds moments by meaning-bearing words, not one exact substring."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scribe.cli.main import app
from scribe.cli.query import find_moments, parse_terms, search_transcripts
from scribe.models.transcript import Transcript, TranscriptSegment, TranscriptWord
from scribe.utils.transcript_writers import write_json

Row = tuple[float, str, str]


def _write(folder: Path, name: str, *rows: Row) -> Path:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    segments = [TranscriptSegment(start, start + 4, text, speaker=who) for start, who, text in rows]
    write_json(Transcript(segments=segments, backend="synthetic"), path)
    return path


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    _write(
        tmp_path,
        "2026-03-02_planning.json",
        (0, "Ana", "Welcome everyone."),
        (5, "Ben", "We still need approval for the travel budget."),
        (10, "Ana", "I will send the revised figures"),
        (15, "Ana", "to finance before Friday."),
        (900, "Ben", "Finance closes early this week."),
    )
    _write(
        tmp_path,
        "2026-05-20_review.json",
        (0, "Ana", "Budget approval came through yesterday."),
        (60, "Chen", "The budgets for next year are open."),
    )
    _write(tmp_path, "2026-06-01_ja.json", (0, "Aoi", "来週の予算会議は火曜日です。"))
    return tmp_path


# Question, and the recording and time a person would expect. The old search needed
# the whole question as one substring of one segment.
QUESTIONS = [
    ("budget approval", "2026-05-20_review.json", 0),
    ("approval budget", "2026-05-20_review.json", 0),
    ("travel approval", "2026-03-02_planning.json", 5),
    ("figures finance", "2026-03-02_planning.json", 10),
    ("Friday revised", "2026-03-02_planning.json", 10),
    ("when is the travel budget approval due?", "2026-03-02_planning.json", 5),
    ("budgets next year", "2026-05-20_review.json", 60),
    ("予算会議", "2026-06-01_ja.json", 0),
    ("welcome", "2026-03-02_planning.json", 0),
]


@pytest.mark.parametrize(("question", "name", "start"), QUESTIONS)
def test_best_match_is_the_expected_moment(
    archive: Path, question: str, name: str, start: float
) -> None:
    best = find_moments(archive, question).moments[0]
    assert (best.path.name, best.lines[0].start) == (name, start)


def test_words_spread_over_neighbouring_segments_but_not_across_the_meeting(archive: Path) -> None:
    moment = find_moments(archive, "revised finance").moments[0]
    assert [line.start for line in moment.lines] == [10, 15]

    result = find_moments(archive, "welcome closes")
    assert result.match == "closest"
    assert all(len(moment.lines) == 1 for moment in result.moments)


def test_quoted_words_must_appear_as_typed(archive: Path) -> None:
    result = find_moments(archive, '"budget approval"')
    assert [moment.path.name for moment in result.moments] == ["2026-05-20_review.json"]
    assert find_moments(archive, '"approval budget"').match == "none"


def test_whole_words_rank_above_parts_and_ties_put_the_newest_first(tmp_path: Path) -> None:
    _write(tmp_path, "2026-01-01_a.json", (0, "A", "The plan is ready."))
    _write(tmp_path, "2026-02-01_b.json", (0, "A", "The plan is ready."))
    _write(tmp_path, "2026-03-01_c.json", (0, "A", "The planet is ready."))
    names = [moment.path.name[:7] for moment in find_moments(tmp_path, "plan").moments]
    assert names == ["2026-02", "2026-01", "2026-03"]


def test_a_repeated_word_gives_separate_non_overlapping_moments(tmp_path: Path) -> None:
    rows = [(index * 2.0, "A", "alpha" if index % 2 == 0 else "beta") for index in range(6)]
    _write(tmp_path, "m.json", *rows)
    moments = find_moments(tmp_path, "alpha beta").moments
    spans = sorted((moment.lines[0].start, moment.lines[-1].start) for moment in moments)
    assert spans == [(0, 2), (4, 6), (8, 10)]


def test_closest_matches_prefer_the_rarer_word_and_are_bounded(tmp_path: Path) -> None:
    for index in range(15):
        _write(tmp_path, f"m{index:02}.json", (0, "A", "The usual status update."))
    _write(tmp_path, "z.json", (0, "A", "Discuss the zeppelin."))
    result = find_moments(tmp_path, "zeppelin status", limit=0)
    assert result.match == "closest"
    assert result.moments[0].path.name == "z.json"
    assert len(result.moments) == 10
    assert search_transcripts(tmp_path, "zeppelin status") == []


def test_dates_come_from_names_then_the_file(archive: Path) -> None:
    result = find_moments(archive, "budget", since=date(2026, 5, 1), until=date(2026, 5, 20))
    assert {moment.path.name for moment in result.moments} == {"2026-05-20_review.json"}
    assert result.moments[0].date_source == "name"

    nested = _write(archive, "2026-07-04/standup.json", (0, "Ana", "budget"))
    assert find_moments(nested.parents[1], "budget", since=date(2026, 7, 4)).moments

    undated = _write(archive, "undated.json", (0, "Ana", "zebra"))
    os.utime(undated, (1_600_000_000, 1_600_000_000))
    moment = find_moments(archive, "zebra").moments[0]
    assert (moment.recorded.year, moment.date_source) == (2020, "modified")


def test_context_and_speaker_filter_use_the_real_neighbours(archive: Path) -> None:
    moment = find_moments(archive, "approval", speaker="ben", context=1).moments[0]
    assert [line.text for line in moment.before] == ["Welcome everyone."]
    assert [line.text for line in moment.after] == ["I will send the revised figures"]


def test_json_output_is_only_the_versioned_document(archive: Path) -> None:
    before = {path: path.read_bytes() for path in archive.iterdir()}
    args = ["query", "travel approval", "--folder", str(archive), "--json", "--context", "1"]
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 0
    document = json.loads(result.stdout)
    assert document["schema"] == "scribe.query/v1"
    assert (document["match"], document["truncated"]) == ("all", False)
    match = document["results"][0]
    assert (match["file"], match["date"]) == ("2026-03-02_planning.json", "2026-03-02")
    assert (match["start"], match["end"]) == (5, 9)
    assert [segment["context"] for segment in match["segments"]] == [True, False, True]
    assert {path: path.read_bytes() for path in archive.iterdir()} == before


def test_json_output_stays_parseable_without_results(tmp_path: Path) -> None:
    missing = CliRunner().invoke(app, ["query", "x", "--folder", str(tmp_path / "no"), "--json"])
    assert json.loads(missing.stdout)["match"] == "none"
    assert "not found" in missing.stderr


def test_command_labels_closest_matches_and_rejects_reversed_dates(archive: Path) -> None:
    runner = CliRunner()
    closest = runner.invoke(app, ["query", "welcome zebra", "--folder", str(archive)])
    assert "closest matches" in closest.output
    reversed_dates = ["--since", "2026-02-01", "--until", "2026-01-01"]
    result = runner.invoke(app, ["query", "x", "--folder", str(archive), *reversed_dates])
    assert result.exit_code == 2


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        (None, []),
        ("  ", []),
        ("Budget budget?", ["budget"]),
        ('"Action Item" now', ["action item", "now"]),
        ("[today]", ["today"]),
        ("\uff21\uff22\uff23", ["abc"]),
        ("?", ["?"]),
    ],
)
def test_parse_terms(text: str | None, terms: list[str]) -> None:
    assert parse_terms(text) == terms


@pytest.mark.parametrize(
    "text", ['say "words": [1, 2] aloud', "odd ] [ brackets", "back\\slash", "end]"]
)
def test_skipping_word_timings_never_changes_the_text(tmp_path: Path, text: str) -> None:
    words = [TranscriptWord(0, 1, part) for part in (text, "[x]", '"words": []')]
    segment = TranscriptSegment(0, 4, text, speaker="Ana", words=words)
    write_json(Transcript(segments=[segment], backend="synthetic"), tmp_path / "m.json")
    for indent in (None, 4):
        document = json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))
        (tmp_path / "m.json").write_text(json.dumps(document, indent=indent), encoding="utf-8")
        assert [line.text for line in find_moments(tmp_path).moments[0].lines] == [text]


def test_a_limited_search_gives_the_start_of_the_full_ranking(tmp_path: Path) -> None:
    for day in range(1, 13):
        text = ["the plan", "a planet", "plan", "no match"][day % 4]
        rows = [(index * 40.0, "A", text) for index in range(3)]
        _write(tmp_path, f"2026-01-{day:02}_m.json", *rows)
    everything = find_moments(tmp_path, "plan", limit=0)
    assert not everything.truncated
    for limit in range(1, len(everything.moments) + 1):
        limited = find_moments(tmp_path, "plan", limit=limit)
        assert limited.moments == everything.moments[:limit]
        assert limited.truncated or limit == len(everything.moments)
