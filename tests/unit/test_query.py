"""Tests for `scribe query` transcript search (cli/query.py)."""

from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from scribe.cli import query
from scribe.cli.main import app
from scribe.cli.query import run_query, search_transcripts
from scribe.models.transcript import Transcript, TranscriptSegment
from scribe.utils.transcript_writers import write_json


def _make(tmp_path):
    write_json(
        Transcript(
            segments=[
                TranscriptSegment(0.0, 1.0, "the budget is tight", speaker="SPEAKER_00"),
                TranscriptSegment(1.0, 2.0, "agreed on the plan", speaker="SPEAKER_01"),
            ],
            backend="faster-whisper",
        ),
        tmp_path / "m1.json",
    )


def test_search_by_text(tmp_path):
    _make(tmp_path)
    results = search_transcripts(tmp_path, text="BUDGET")  # case-insensitive
    assert len(results) == 1
    _path, _start, speaker, text = results[0]
    assert speaker == "SPEAKER_00"
    assert "budget" in text


def test_search_by_speaker(tmp_path):
    _make(tmp_path)
    results = search_transcripts(tmp_path, speaker="SPEAKER_01")
    assert len(results) == 1
    assert "plan" in results[0][3]


def test_search_by_speaker_is_case_insensitive_substring(tmp_path):
    _make(tmp_path)
    # Lowercase substring matches the stored "SPEAKER_01", mirroring text search.
    assert len(search_transcripts(tmp_path, speaker="speaker_01")) == 1
    assert len(search_transcripts(tmp_path, speaker="01")) == 1


def test_malformed_start_does_not_crash_search(tmp_path):
    (tmp_path / "bad.json").write_text(
        '{"schema": "scribe.transcript/v1", "segments": '
        '[{"start": "oops", "text": "hello world", "speaker": null}]}',
        encoding="utf-8",
    )
    results = search_transcripts(tmp_path, text="hello")
    assert len(results) == 1
    assert results[0][1] == 0.0  # coerced safely


def test_non_positive_limit_returns_all(tmp_path):
    _make(tmp_path)
    assert len(search_transcripts(tmp_path, limit=0)) == 2
    assert len(search_transcripts(tmp_path, limit=-1)) == 2


def test_search_no_match_and_limit(tmp_path):
    _make(tmp_path)
    assert search_transcripts(tmp_path, text="zzz") == []
    assert len(search_transcripts(tmp_path, limit=1)) == 1


def test_search_ignores_foreign_json(tmp_path):
    (tmp_path / "other.json").write_text('{"foo": 1}', encoding="utf-8")
    assert search_transcripts(tmp_path, text="x") == []


def test_search_ignores_corrupt_json(tmp_path):
    (tmp_path / "broken.json").write_text("{not valid", encoding="utf-8")
    assert search_transcripts(tmp_path, text="anything") == []


def test_search_ignores_oversized_json(tmp_path, monkeypatch):
    from scribe.cli import query as query_mod

    (tmp_path / "huge.json").write_text('{"schema": "scribe.transcript/v1"}', encoding="utf-8")
    monkeypatch.setattr(query_mod, "_MAX_TRANSCRIPT_BYTES", 10)
    assert search_transcripts(tmp_path, text="schema") == []


def test_query_command_runs(tmp_path):
    _make(tmp_path)
    result = CliRunner().invoke(app, ["query", "plan", "--folder", str(tmp_path)])
    assert result.exit_code == 0
    assert "SPEAKER_01" in result.stdout


def test_cli_search_skips_review_passes_and_preserves_literal_text(tmp_path):
    archive = tmp_path / "day"
    archive.mkdir()
    review = archive / "sample_review_0123456789"
    review.mkdir()
    transcript = Transcript(segments=[TranscriptSegment(1, 2, "agree [today]", speaker="[Guest]")])
    for path in (
        archive / "secondary.json",
        review / "secondary.json",
        review / "primary-acoustic.json",
    ):
        write_json(transcript, path)
    result = CliRunner().invoke(app, ["query", "agree", "--folder", str(tmp_path)])
    assert result.exit_code == 0
    assert result.output.count("agree [today]") == 1
    assert "[Guest]" in result.output
    assert "secondary.json" in result.output


def test_malformed_records_do_not_hide_valid_matches(tmp_path):
    import json

    for name, segments in (
        ("a", None),
        ("b", [None, 1, {"text": ["wrong"]}, {"start": "nan", "text": "valid"}]),
    ):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"schema": "scribe.transcript/v1", "segments": segments})
        )
    result = CliRunner().invoke(app, ["query", "valid", "--folder", str(tmp_path)])
    assert result.exit_code == 0
    assert "00:00:00 valid" in result.output


def test_speaker_names_use_the_theme_role(tmp_path):
    _make(tmp_path)
    output = StringIO()
    console = Console(file=output, force_terminal=True, color_system="standard", width=200)
    assert run_query(console, tmp_path, text="budget") == 1
    rendered = output.getvalue()
    assert "\x1b[1m SPEAKER_00\x1b[0m" in rendered
    assert "\x1b[35m" not in rendered


@pytest.mark.parametrize("env", [{"TERM": "dumb"}, {"FORCE_COLOR": "1"}, {"NO_COLOR": "1"}])
def test_speaker_search_works_in_every_colour_mode(tmp_path, env):
    _make(tmp_path)
    result = CliRunner().invoke(app, ["query", "budget", "--folder", str(tmp_path)], env=env)
    assert result.exit_code == 0
    assert "SPEAKER_00" in result.output


def test_source_has_no_magenta():
    root = Path(query.__file__).resolve().parents[1]
    offenders = [p.name for p in root.rglob("*.py") if "magenta" in p.read_text(encoding="utf-8")]
    assert offenders == []
