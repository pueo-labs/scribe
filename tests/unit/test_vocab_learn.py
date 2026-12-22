"""Glossary entries learned from hand-corrected transcripts (issue #160)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scribe.cli.main import app
from scribe.evaluation import normalize_words
from scribe.evaluation.metrics import word_edit_distance
from scribe.utils.term_normalize import build_replacements, normalize_text
from scribe.utils.vocab_learn import Proposal, accept, append_lines, learn, load_words
from scribe.utils.vocabulary import CustomVocabulary

HEARD = """We moved the data to post gray sequel last week. Then post gray sequel was slow.
Ask maria nowak about it, because Maria Novak wrote the plan. I will go to the store today.
The good result came from the team. Uh, the kubernetis cluster failed and kubernetis restarted.
"""
FIXED = """We moved the data to PostgreSQL last week. Then PostgreSQL was slow!
Ask Maria Nowak about it, because Maria Nowak wrote the plan. I will walk to the shop today.
The great result came from the team. The Kubernetes cluster failed and Kubernetes restarted.
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _learn(tmp_path: Path, heard: str, fixed: str, **options: int) -> list[Proposal]:
    original = load_words(_write(tmp_path / "heard.txt", heard))
    corrected = load_words(_write(tmp_path / "fixed.txt", fixed))
    return learn(original, corrected, **options).proposals


def test_repeated_name_and_term_fixes_are_proposed(tmp_path: Path) -> None:
    found = {(item.heard, item.term): item for item in _learn(tmp_path, HEARD, FIXED)}
    assert found[("post gray sequel", "PostgreSQL")].count == 2
    assert found[("post gray sequel", "PostgreSQL")].caution is None
    assert found[("Novak", "Nowak")].term == "Nowak"
    assert found[("kubernetis", "Kubernetes")].caution == "may be an ordinary word"


def test_rewording_punctuation_and_deletions_are_not_proposed(tmp_path: Path) -> None:
    terms = {item.term for item in _learn(tmp_path, HEARD, FIXED, min_count=1)}
    assert terms <= {"PostgreSQL", "Maria", "Nowak", "Kubernetes"}
    assert _learn(tmp_path, "We met on Monday there.", "We met on Friday there.", min_count=1) == []
    assert _learn(tmp_path, "the plan is good", "The plan is good.", min_count=1) == []


def test_a_word_that_is_also_right_elsewhere_carries_a_caution(tmp_path: Path) -> None:
    heard = "Ask Marc today. Then Marc left. We saw Marc Bloch, and he knows."
    fixed = "Ask Mark today. Then Mark left. We saw Marc Bloch, and he knows."
    (item,) = _learn(tmp_path, heard, fixed)
    assert (item.heard, item.term) == ("Marc", "Mark")
    assert item.caution == "also used correctly in this transcript"


def test_a_name_that_is_also_an_ordinary_word_carries_a_caution(tmp_path: Path) -> None:
    (case,) = _learn(tmp_path, "We asked will. She told will.", "We asked Will. She told Will.")
    assert case.caution == "may be an ordinary word"
    (name,) = _learn(tmp_path, "Ask Marc. Tell Marc too.", "Ask Mark. Tell Mark too.")
    assert name.caution == "would also change the ordinary word mark, if there is one"


def test_scripts_without_capitals_are_proposed_with_a_caution(tmp_path: Path) -> None:
    (item,) = _learn(
        tmp_path,
        "\uae40\ubbfc\uc900 left. Then \uae40\ubbfc\uc900 came.",
        "\uae40\ubbfc\uc218 left. Then \uae40\ubbfc\uc218 came.",
    )
    assert item.term == "\uae40\ubbfc\uc218"
    assert item.caution == "may be an ordinary word"
    # A Hindi vowel sign is part of its word.
    result = learn(
        *(load_words(_write(tmp_path / "h.txt", w)) for w in ("\u0915\u093f", "\u0915\u0940"))
    )
    assert (result.original_words, result.changed_words) == (1, 1)


def test_an_accent_stored_apart_is_not_a_correction(tmp_path: Path) -> None:
    composed, apart = "Ask Jos\u00e9 now. Jos\u00e9 left.", "Ask Jose\u0301 now. Jose\u0301 left."
    assert _learn(tmp_path, composed, apart, min_count=1) == []


def test_generated_headers_and_speaker_labels_are_not_speech(tmp_path: Path) -> None:
    rule = "\u2500" * 80
    text = "Meeting: x\nDate: May 1, 2026\nDuration: 1 minutes\n\nSpeakers: {0}\n\n" + rule
    text += "\n\n{0}: Hello there.\n\n[NO AUDIO FOR 3 MINUTES - 0:10 to 3:10]\n\n{0}: Goodbye.\n"
    before = load_words(_write(tmp_path / "a.txt", text.format("SPEAKER_00")))
    after = load_words(_write(tmp_path / "b.txt", text.format("Sam")))
    assert [token.text for token in before] == ["Hello", "there", "Goodbye"]
    assert learn(before, after, min_count=1).proposals == []


def test_structured_transcripts_are_read_and_other_json_is_refused(tmp_path: Path) -> None:
    good = _write(tmp_path / "a.json", json.dumps({"segments": [{"text": " Hi Sam."}, 3]}))
    assert [token.text for token in load_words(good)] == ["Hi", "Sam"]
    with pytest.raises(ValueError, match="not a Scribe transcript"):
        load_words(_write(tmp_path / "b.json", "[]"))


def test_existing_entries_are_never_changed(tmp_path: Path) -> None:
    glossary = _write(tmp_path / "mine.txt", "# mine\nMark = Marc\nGraphQL")
    chosen = [
        Proposal("Marcus", "marc", 2),
        Proposal("Mark", "Marck", 2),
        Proposal("Mark", "Marc", 2),
        Proposal("graphql", "graph QL", 2),
        Proposal("A=B", "ab", 2),
    ]
    lines, skipped = accept(CustomVocabulary.from_file(glossary), chosen)
    assert lines == ["Mark = Marck"]
    assert len(skipped) == 3
    append_lines(glossary, lines)
    assert glossary.read_text(encoding="utf-8") == "# mine\nMark = Marc\nGraphQL\nMark = Marck\n"
    loaded = CustomVocabulary.from_file(glossary)
    assert loaded.words == ["Mark", "GraphQL"]
    assert loaded.aliases == {"Mark": ["Marc", "Marck"]}


def test_learned_terms_help_a_new_transcript_without_other_changes(tmp_path: Path) -> None:
    wanted = {"PostgreSQL", "Nowak"}
    chosen = [item for item in _learn(tmp_path, HEARD, FIXED) if item.term in wanted]
    lines, _ = accept(CustomVocabulary(), chosen)
    append_lines(tmp_path / "learned.txt", lines)
    aliases = CustomVocabulary.from_file(tmp_path / "learned.txt").aliases
    said = "The PostgreSQL backup finished. A gray sequel post was good, Nowak said."
    heard = "The post gray sequel backup finished. A gray sequel post was good, Novak said."
    result = normalize_text(heard, build_replacements(aliases))
    assert result == said
    before = word_edit_distance(normalize_words(said), normalize_words(heard))
    after = word_edit_distance(normalize_words(said), normalize_words(result))
    assert (before, after) == (4, 0)


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    monkeypatch.setattr("scribe.paths.vocabulary_dirs", lambda *_args: (tmp_path / "vocab",))
    heard = _write(tmp_path / "heard.txt", HEARD)
    return _write(tmp_path / "fixed.txt", FIXED), heard, tmp_path / "vocab" / "learned.txt"


def test_nothing_is_saved_without_consent(files: tuple[Path, Path, Path]) -> None:
    fixed, heard, target = files
    result = CliRunner().invoke(app, ["vocab", "learn", str(fixed), "--against", str(heard)])
    assert result.exit_code == 0
    assert "PostgreSQL" in result.output
    assert "Nothing was saved" in result.output
    assert not target.exists()


def test_yes_saves_only_entries_without_a_caution(files: tuple[Path, Path, Path]) -> None:
    fixed, heard, target = files
    command = ["vocab", "learn", str(fixed), "--against", str(heard), "--yes"]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0
    saved = target.read_text(encoding="utf-8")
    assert "PostgreSQL = post gray sequel" in saved
    assert "Kubernetes" not in saved
    assert CliRunner().invoke(app, command).exit_code == 0
    assert target.read_text(encoding="utf-8") == saved


@pytest.mark.parametrize(
    ("arguments", "code", "message"),
    [
        (["vocab", "learn", "{fixed}"], 2, "Use: scribe vocab learn"),
        (["vocab", "other", "{fixed}", "--against", "{heard}"], 2, "Use: scribe vocab learn"),
        (["vocab", "learn", "{fixed}", "--against", "{heard}", "--to", "../x"], 1, "--to needs"),
        (["vocab", "learn", "{fixed}", "--against", "missing.txt"], 1, "missing.txt"),
    ],
)
def test_wrong_use_is_explained(
    files: tuple[Path, Path, Path], arguments: list[str], code: int, message: str
) -> None:
    fixed, heard, _ = files
    filled = [item.format(fixed=fixed, heard=heard) for item in arguments]
    result = CliRunner().invoke(app, filled)
    assert result.exit_code == code
    assert message in result.output


def test_unrelated_transcripts_are_refused(files: tuple[Path, Path, Path]) -> None:
    fixed, _, target = files
    other = _write(fixed.with_name("other.txt"), "Completely different words about sailing boats.")
    result = CliRunner().invoke(app, ["vocab", "learn", str(fixed), "--against", str(other), "-y"])
    assert result.exit_code == 1
    assert "do not look like" in result.output
    assert not target.exists()


def test_a_glossary_found_later_in_the_search_is_not_hidden(
    files: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed, heard, target = files
    legacy = target.parent.with_name("legacy")
    legacy.mkdir()
    _write(legacy / "work.txt", "GraphQL\n")
    monkeypatch.setattr("scribe.paths.vocabulary_dirs", lambda *_args: (target.parent, legacy))
    command = ["vocab", "learn", str(fixed), "--against", str(heard), "--yes", "--to"]
    assert CliRunner().invoke(app, [*command, "work"]).exit_code == 0
    assert "GraphQL\nPostgreSQL" in (legacy / "work.txt").read_text(encoding="utf-8")
    result = CliRunner().invoke(app, [*command, "finance"])
    assert result.exit_code == 1
    assert "comes with Scribe" in result.output
