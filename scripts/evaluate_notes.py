#!/usr/bin/env python3
"""Count missed, invented, and misattributed items in notes from synthetic meetings.

Scoring uses fixed key words, not a model's opinion. A decision or task counts as found
when one bullet contains its key words. Every other bullet under Decisions or Next steps
is listed as unexpected for a person to read; it may still be correct.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from scribe import __version__
from scribe.evaluation.metrics import wilson_interval
from scribe.utils.safe_write import atomic_write_json

SCHEMA = "scribe.notes-benchmark.result/v1"
MEETINGS = Path(__file__).resolve().parents[1] / "tests/benchmarks/notes/meetings.json"
SECTIONS = ("Decisions", "Next steps")


def bullets(markdown: str) -> dict[str, list[str]]:
    """Read the bullets under each section of generated notes."""
    found: dict[str, list[str]] = {name: [] for name in SECTIONS}
    current: str | None = None
    for line in markdown.splitlines():
        heading = re.match(r"#+\s*(.+?)\s*$", line)
        if heading:
            current = heading.group(1)
        elif current in found and (item := re.match(r"\s*[-*]\s+(.*)", line)):
            found[current].append(item.group(1))
    return found


def _claim(bullet: str) -> str:
    """The generated wording, without the source quote that --evidence appends."""
    return re.split(r" \((?:[sl]\d{4}|no matching quote)", bullet)[0]


def _has(text: str, word: str) -> bool:
    """Match a whole word, with the common endings: book, books, booked, booking, 9th."""
    ending = "(?:s|es|d|ed|ing|age|st|nd|rd|th)?"
    return re.search(rf"(?<!\w){re.escape(word)}{ending}(?!\w)", text, re.IGNORECASE) is not None


def _matches(text: str, groups: list[list[str]]) -> bool:
    return all(any(_has(text, word) for word in group) for group in groups)


def score(meeting: dict[str, Any], markdown: str) -> dict[str, Any]:
    """Compare one set of notes with the known answers."""
    people = {line.split(":")[0] for line in meeting["transcript"]}
    sections = bullets(markdown)
    claims = [_claim(item) for name in SECTIONS for item in sections[name]]
    claims = [item for item in claims if not item.startswith(("Audio timing", "A matching quote"))]
    used: set[int] = set()
    missed: list[str] = []
    wrong_owner: list[str] = []
    for kind in ("decisions", "tasks"):
        for answer in meeting[kind]:
            hits = [i for i, text in enumerate(claims) if _matches(text, answer["words"])]
            used.update(hits)
            label = f"{kind[:-1]}: {' + '.join(group[0] for group in answer['words'])}"
            if not hits:
                missed.append(label)
            elif kind == "tasks":
                named = [{person for person in people if _has(claims[i], person)} for i in hits]
                owner = answer["owner"]
                if owner is None:
                    if all(named):
                        wrong_owner.append(label)
                elif any(named) and not any(owner in names for names in named):
                    wrong_owner.append(label)
    invented = [
        text
        for text in claims
        if any(
            _matches(text, trap["words"])
            and not any(_has(text, word) for word in trap.get("unless", []))
            for trap in meeting["traps"]
        )
    ]
    # A meeting without outcomes should have none, whatever the bullet says.
    rest = [text for i, text in enumerate(claims) if i not in used and text not in invented]
    if not meeting["decisions"] and not meeting["tasks"]:
        invented, rest = [*invented, *rest], []
    return {
        "meeting": meeting["id"],
        "expected": len(meeting["decisions"]) + len(meeting["tasks"]),
        "tasks": len(meeting["tasks"]),
        "items": len(claims),
        "missed": missed,
        "invented": invented,
        "wrong_owner": wrong_owner,
        "unexpected": rest,
        "unverified": sum("[unverified]" in text for text in claims),
    }


def _rate(count: int, total: int) -> dict[str, Any]:
    if not total:
        return {"count": count, "of": total}
    interval = wilson_interval(min(count, total), total)
    return {"count": count, "of": total, "low": interval.low, "high": interval.high}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    items = sum(row["items"] for row in rows)
    return {
        "missed": _rate(sum(len(r["missed"]) for r in rows), sum(r["expected"] for r in rows)),
        "invented": _rate(sum(len(r["invented"]) for r in rows), items),
        "wrong_owner": _rate(
            sum(len(r["wrong_owner"]) for r in rows), sum(r["tasks"] for r in rows)
        ),
        "unexpected": _rate(sum(len(r["unexpected"]) for r in rows), items),
        "unverified": _rate(sum(r["unverified"] for r in rows), items),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Installed Ollama model")
    parser.add_argument("--revision", default="", help="Model digest to record")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--evidence", action="store_true", help="Ask for source quotes")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    from scribe.utils.notes_generator import NotesGenerator

    meetings = json.loads(MEETINGS.read_text(encoding="utf-8"))["meetings"]
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="scribe-notes-eval-") as folder:
        for run in range(1, args.runs + 1):
            for meeting in meetings:
                source = Path(folder) / f"{meeting['id']}-{run}.txt"
                source.write_text("\n\n".join(meeting["transcript"]) + "\n", encoding="utf-8")
                started = time.monotonic()
                generator = NotesGenerator(provider_name="ollama", model=args.model)
                notes = generator.generate_notes(source, evidence=args.evidence)
                text = notes.read_text(encoding="utf-8")
                row = {**score(meeting, text), "run": run, "notes": text}
                row["seconds"] = round(time.monotonic() - started, 1)
                rows.append(row)
                print(
                    f"run {run} {meeting['id']}: missed {row['missed']} invented "
                    f"{row['invented']} wrong owner {row['wrong_owner']}",
                    flush=True,
                )
    result = {
        "schema": SCHEMA,
        "scribe": __version__,
        "provider": "ollama",
        "model": args.model,
        "revision": args.revision,
        "evidence": args.evidence,
        "runs": args.runs,
        "summary": summarize(rows),
        "rows": rows,
    }
    atomic_write_json(args.output, result)
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
