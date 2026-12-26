"""Aggregate manually annotated non-speech intervals without exporting their content."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from scribe.evaluation.metrics import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    EvaluationSample,
    NormalizationConfig,
    bootstrap_ratio_interval,
    normalize_words,
)


@dataclass(frozen=True)
class _Gap:
    recording: str
    seconds: float
    words: int


def _gaps(samples: Iterable[EvaluationSample], policy: NormalizationConfig) -> dict[str, _Gap]:
    result = {}
    seen = set()
    for row in samples:
        if row.sample_id in seen:
            raise ValueError("duplicate sample id in quiet-gap input")
        seen.add(row.sample_id)
        marker = row.metadata.get("quiet_gap", "false")
        if marker == "false":
            continue
        if marker != "true":
            raise ValueError("quiet_gap must be the string true or false")
        if row.reference.strip():
            raise ValueError("a quiet gap must have an empty reference")
        recording = row.metadata.get("recording_id", "").strip()
        if not recording:
            raise ValueError("a quiet gap requires a recording_id")
        result[row.sample_id] = _Gap(
            recording, row.audio_seconds, len(normalize_words(row.hypothesis, policy))
        )
    return result


def _summary(gaps: dict[str, _Gap]) -> dict[str, int | float | None]:
    seconds = math.fsum(gap.seconds for gap in gaps.values())
    words = sum(gap.words for gap in gaps.values())
    affected = sum(gap.words > 0 for gap in gaps.values())
    per_minute = 60 * words / seconds if seconds else None
    if per_minute is not None and not math.isfinite(per_minute):
        raise ValueError("non-finite quiet-gap insertion rate")
    return {
        "recordings": len({gap.recording for gap in gaps.values()}),
        "total_gaps": len(gaps),
        "affected_gaps": affected,
        "affected_fraction": affected / len(gaps) if gaps else None,
        "quiet_seconds": seconds,
        "inserted_words": words,
        "inserted_words_per_quiet_minute": per_minute,
        "most_insertions_in_one_gap": max((g.words for g in gaps.values()), default=None),
    }


def quiet_gap_metrics(
    samples: Iterable[EvaluationSample],
    policy: NormalizationConfig,
    *,
    candidate: Iterable[EvaluationSample] | None = None,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Pair gaps by ID and resample whole recordings to preserve within-call dependence."""
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    baseline = _gaps(samples, policy)
    report: dict[str, Any] = {"baseline": _summary(baseline)}
    if candidate is None:
        return report
    other = _gaps(candidate, policy)
    if baseline.keys() != other.keys():
        raise ValueError("quiet-gap identifiers differ between manifests")
    totals: Counter[str] = Counter()
    deltas: Counter[str] = Counter()
    for key, gap in baseline.items():
        paired = other[key]
        if gap.recording != paired.recording or gap.seconds != paired.seconds:
            raise ValueError("paired quiet gaps require identical recording IDs and durations")
        totals[gap.recording] += 1
        deltas[gap.recording] += int(paired.words > 0) - int(gap.words > 0)
    recordings = sorted(totals)
    report["candidate"] = _summary(other)
    report["affected_fraction_delta"] = sum(deltas.values()) / len(baseline) if baseline else None
    report["paired_recording_bootstrap_ci"] = (
        bootstrap_ratio_interval(
            [deltas[key] for key in recordings],
            [totals[key] for key in recordings],
            resamples=resamples,
            seed=seed,
        ).to_dict()
        if len(recordings) >= 2
        else None
    )
    return report
