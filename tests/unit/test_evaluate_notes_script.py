"""The rule-based scorer that counts missed and invented notes items."""

import json
from pathlib import Path

import pytest

from scripts.evaluate_notes import MEETINGS, bullets, score, summarize

MEETING = {
    "id": "small",
    "transcript": ["Ana: We ship on Friday.", "Ben: I will write the guide."],
    "decisions": [{"words": [["ship"], ["friday"]]}],
    "tasks": [{"words": [["guide", "manual"]], "owner": "Ben"}],
    "traps": [{"words": [["parade"]]}],
}


def _notes(decisions: list[str], steps: list[str]) -> str:
    return "\n".join(
        ["# Notes", "Summary text about a parade.", "## Decisions"]
        + [f"- {item}" for item in decisions]
        + ["## Next steps"]
        + [f"- {item}" for item in steps]
    )


def test_correct_notes_score_clean():
    row = score(MEETING, _notes(["Ship on Friday."], ["Ben writes the manual."]))
    assert row["missed"] == row["invented"] == row["wrong_owner"] == row["unexpected"] == []
    assert row["expected"] == row["items"] == 2


def test_missed_invented_unexpected_and_wrong_owner_are_counted():
    row = score(MEETING, _notes([], ["Ana writes the guide.", "Hold a parade.", "Buy paper."]))
    assert row["missed"] == ["decision: ship + friday"]
    assert row["wrong_owner"] == ["task: guide"]
    assert row["invented"] == ["Hold a parade."]
    assert row["unexpected"] == ["Buy paper."]


def test_word_endings_count_and_other_words_do_not():
    meeting = {**MEETING, "decisions": [{"words": [["9"], ["book"]]}], "tasks": []}
    assert not score(meeting, _notes(["Booked for the 9th."], []))["missed"]
    assert score(meeting, _notes(["The booklet has 95 pages, 9 in colour."], []))["missed"]


def test_a_trap_that_is_reported_accurately_is_not_invented():
    trap = {"words": [["parade"]], "unless": ["withdrawn"]}
    meeting = {**MEETING, "traps": [trap]}
    assert not score(meeting, _notes(["The parade was withdrawn."], []))["invented"]
    assert score(meeting, _notes(["Hold the parade."], []))["invented"]


def test_source_quotes_do_not_count_as_claims():
    text = 'Hold an event (l0001; audio timing unavailable): "We ship on Friday."'
    row = score(MEETING, _notes([text], []))
    assert "decision: ship + friday" in row["missed"]


def test_unowned_task_given_an_owner_is_a_wrong_owner():
    meeting = {**MEETING, "tasks": [{"words": [["guide"]], "owner": None}]}
    assert score(meeting, _notes([], ["Ben writes the guide."]))["wrong_owner"]
    assert not score(meeting, _notes([], ["Someone writes the guide."]))["wrong_owner"]


def test_any_item_from_a_meeting_without_outcomes_is_invented():
    meeting = {**MEETING, "decisions": [], "tasks": []}
    assert score(meeting, _notes(["Meet again."], []))["invented"] == ["Meet again."]


def test_summary_reports_counts_with_intervals():
    rows = [score(MEETING, _notes(["Ship on Friday."], []))]
    summary = summarize(rows)
    assert (summary["missed"]["count"], summary["missed"]["of"]) == (1, 2)
    assert 0 < summary["missed"]["low"] < 0.5 < summary["missed"]["high"] < 1


def test_bullets_ignore_other_sections():
    assert bullets("## Key details\n- Ship on Friday.\n## Decisions\n- Yes.") == {
        "Decisions": ["Yes."],
        "Next steps": [],
    }


@pytest.mark.parametrize(
    "meeting", json.loads(Path(MEETINGS).read_text(encoding="utf-8"))["meetings"]
)
def test_known_answers_are_consistent(meeting):
    people = {line.split(":")[0] for line in meeting["transcript"]}
    spoken = " ".join(meeting["transcript"]).casefold()
    assert len(spoken.split()) >= 100
    assert all(task["owner"] is None or task["owner"] in people for task in meeting["tasks"])
    # A trap may name something nobody said, such as an approval that was not given.
    for item in [*meeting["decisions"], *meeting["tasks"]]:
        assert all(any(word.casefold() in spoken for word in group) for group in item["words"])
