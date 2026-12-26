"""Propose glossary entries from a transcript someone corrected by hand.

Only sound-alike fixes of names and terms are proposed. Rewording, punctuation, and
deletions are left out, and nothing is written until the user accepts it.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from scribe.utils.notes_content import transcript_body_start
from scribe.utils.safe_write import atomic_write
from scribe.utils.transcript_loader import load_transcript_text, read_transcript_bytes
from scribe.utils.vocabulary import CustomVocabulary

_LINE_LABEL = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(?:[^\s:][^:]{0,40}:\s+)?")
_SENTENCE_END = re.compile(r"[.!?:\u2026][\"'\u201d\u2019)\]]*\s*$")
_MAX_WORDS = 4
_SOUND_ALIKE = 0.55


@lru_cache(maxsize=1)
def _word_pattern() -> re.Pattern[str]:
    """Words, keeping the vowel signs that Hindi, Arabic, and others write as marks."""
    marks = "".join(
        chr(code) for code in range(0x300, 0x20000) if unicodedata.category(chr(code))[0] == "M"
    )
    part = rf"[\w{re.escape(marks)}]+"
    return re.compile(rf"{part}(?:['\u2019.+-]{part})*[+#]*")


@dataclass(frozen=True)
class Token:
    text: str
    starts_sentence: bool


@dataclass(frozen=True)
class Proposal:
    """One heard spelling and the term it was corrected to."""

    term: str
    heard: str
    count: int
    caution: str | None = None


@dataclass(frozen=True)
class LearnResult:
    proposals: list[Proposal]
    original_words: int
    corrected_words: int
    changed_words: int


def load_words(path: Path) -> list[Token]:
    """Read the spoken words of a structured or plain transcript."""
    if path.suffix.lower() == ".json":
        document = json.loads(read_transcript_bytes(path).decode("utf-8-sig"))
        segments = document.get("segments") if isinstance(document, dict) else None
        if not isinstance(segments, list):
            raise ValueError(f"{path.name} is not a Scribe transcript")
        lines = [str(item.get("text", "")) for item in segments if isinstance(item, dict)]
    else:
        text = load_transcript_text(path).splitlines()
        rule = "\u2500" * 80
        start = text.index(rule) + 1 if rule in text[:200] else transcript_body_start(text)
        body = [line for line in text[start:] if not line.startswith("[NO AUDIO FOR ")]
        # A speaker label is not speech: renaming SPEAKER_01 must not become a term.
        lines = [_LINE_LABEL.sub("", line) for line in body]
    tokens: list[Token] = []
    for raw in lines:
        # Editors may store an accent apart from its letter; that is not a correction.
        line = unicodedata.normalize("NFC", raw)
        cursor = 0
        for match in _word_pattern().finditer(line):
            before = line[cursor : match.start()]
            starts = cursor == 0 or bool(_SENTENCE_END.search(before))
            tokens.append(Token(match.group(), starts))
            cursor = match.end()
    return tokens


def _joined(words: Iterable[str]) -> str:
    return "".join(re.sub(r"\W", "", word) for word in words).casefold()


def _is_term(tokens: list[Token]) -> bool:
    """Names and terms carry a digit or a capital that a sentence start does not explain.

    Scripts without capital letters give no such sign, so any word there may be one.
    """
    return any(
        token.text.lower() == token.text.upper()
        or any(ch.isdigit() for ch in token.text)
        or any(ch.isupper() for ch in token.text[1:])
        or (token.text[0].isupper() and not token.starts_sentence and token.text != "I")
        for token in tokens
    )


def _contains(words: list[str], phrase: str) -> bool:
    parts = phrase.casefold().split()
    return any(words[i : i + len(parts)] == parts for i in range(len(words) - len(parts) + 1))


def learn(original: list[Token], corrected: list[Token], *, min_count: int = 2) -> LearnResult:
    """Compare two versions of one transcript and propose repeated term fixes."""
    # Matching on lowercase text finds the wording; case-only fixes are read afterwards.
    before = [token.text.casefold() for token in original]
    after = [token.text.casefold() for token in corrected]
    pairs: Counter[tuple[str, str]] = Counter()
    changed = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, before, after).get_opcodes():
        if tag == "equal":
            for old, new in zip(original[i1:i2], corrected[j1:j2], strict=True):
                if old.text != new.text and _is_term([new]):
                    pairs[(new.text, old.text)] += 1
            continue
        changed += max(i2 - i1, j2 - j1)
        if tag != "replace" or max(i2 - i1, j2 - j1) > _MAX_WORDS:
            continue
        said, meant = original[i1:i2], corrected[j1:j2]
        old_words, new_words = ([token.text for token in side] for side in (said, meant))
        alike = SequenceMatcher(None, _joined(old_words), _joined(new_words)).ratio()
        if alike >= _SOUND_ALIKE and _is_term(meant):
            pairs[(" ".join(new_words), " ".join(old_words))] += 1

    totals: Counter[str] = Counter()
    for (term, _), count in pairs.items():
        totals[term] += count
    proposals = [
        Proposal(term, heard, count, _caution(term, heard, after))
        for (term, heard), count in pairs.items()
        if totals[term] >= min_count
    ]
    proposals.sort(key=lambda item: (-totals[item.term], item.term, -item.count, item.heard))
    return LearnResult(proposals, len(original), len(corrected), changed)


def _caution(term: str, heard: str, corrected: list[str]) -> str | None:
    """Why replacing this spelling everywhere could damage correct text."""
    if heard.casefold() != term.casefold() and _contains(corrected, heard):
        return "also used correctly in this transcript"
    if " " not in heard and not any(ch.isupper() or ch.isdigit() for ch in heard):
        return "may be an ordinary word"
    # A glossary term is also applied to its own lowercase spelling.
    if " " not in term and term[1:].islower():
        return f"would also change the ordinary word {term.lower()}, if there is one"
    return None


def accept(existing: CustomVocabulary, chosen: Iterable[Proposal]) -> tuple[list[str], list[str]]:
    """Return new glossary lines, and the reasons for entries that were left out."""
    owner = {
        variant.casefold(): term
        for term, variants in existing.aliases.items()
        for variant in [term, *variants]
    }
    known = {word.casefold(): word for word in existing.words}
    additions: dict[str, list[str]] = {}
    skipped: list[str] = []
    for item in chosen:
        if any(mark in item.term + item.heard for mark in "=,\n") or item.term.startswith("#"):
            skipped.append(f"{item.term}: contains a character glossaries cannot store")
            continue
        stored = known.get(item.term.casefold())
        if stored is not None and stored != item.term:
            skipped.append(f"{item.term}: already stored as {stored}")
            continue
        current = owner.get(item.heard.casefold())
        if current is not None:
            if current != item.term:
                skipped.append(f"{item.heard}: already becomes {current}")
            continue
        owner[item.heard.casefold()] = item.term
        additions.setdefault(item.term, []).append(item.heard)
    return [f"{term} = {', '.join(heard)}" for term, heard in additions.items()], skipped


def append_lines(path: Path, lines: Iterable[str]) -> None:
    """Add lines to a glossary without changing anything already in it."""
    before = path.read_text(encoding="utf-8") if path.exists() else ""
    if before and not before.endswith("\n"):
        before += "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, before + "".join(f"{line}\n" for line in lines))
