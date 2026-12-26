#!/usr/bin/env python3
"""Score JSONL transcription manifests with reproducible WER, CER, S/D/I, and intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scribe import __version__
from scribe.evaluation import (
    DEFAULT_BOOTSTRAP_RESAMPLES,
    DEFAULT_BOOTSTRAP_SEED,
    EvaluationSample,
    NormalizationConfig,
    compare_evaluations,
    evaluate_samples,
)
from scribe.evaluation.quiet_gaps import quiet_gap_metrics
from scribe.utils.safe_write import atomic_write_json

EVALUATION_SCHEMA = "scribe.evaluation/v2"
COMPARISON_SCHEMA = "scribe.evaluation.comparison/v2"


def _sample_from_record(record: dict[str, Any], line_number: int) -> EvaluationSample:
    required = ("id", "reference", "hypothesis", "audio_seconds", "processing_seconds")
    missing = [key for key in required if key not in record]
    if missing:
        raise ValueError(f"line {line_number}: missing fields: {', '.join(missing)}")

    for field_name in ("id", "reference", "hypothesis"):
        if not isinstance(record[field_name], str):
            raise ValueError(f"line {line_number}: {field_name} must be a string")
    for field_name in ("audio_seconds", "processing_seconds"):
        value = record[field_name]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"line {line_number}: {field_name} must be a number")

    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in metadata.items()
    ):
        raise ValueError(f"line {line_number}: metadata must map strings to strings")

    return EvaluationSample(
        sample_id=record["id"],
        reference=record["reference"],
        hypothesis=record["hypothesis"],
        audio_seconds=float(record["audio_seconds"]),
        processing_seconds=float(record["processing_seconds"]),
        metadata=metadata,
    )


def load_manifest(path: Path) -> tuple[EvaluationSample, ...]:
    """Load and validate the documented JSONL evaluation schema."""
    return _parse_manifest(path.read_bytes())


def _parse_manifest(data: bytes) -> tuple[EvaluationSample, ...]:
    samples: list[EvaluationSample] = []
    for line_number, raw_line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"line {line_number}: invalid JSON: {error.msg}") from error
        if not isinstance(record, dict):
            raise ValueError(f"line {line_number}: each JSONL value must be an object")
        samples.append(_sample_from_record(record, line_number))
    if not samples:
        raise ValueError("manifest contains no evaluation samples")
    return tuple(samples)


def build_report(
    manifest: Path,
    *,
    case_sensitive: bool = False,
    keep_punctuation: bool = False,
    revision: str | None = None,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build a versioned, machine-readable evaluation report."""
    raw_manifest = manifest.read_bytes()
    policy = NormalizationConfig(
        case_sensitive=case_sensitive,
        strip_punctuation=not keep_punctuation,
    )
    evaluation = evaluate_samples(
        _parse_manifest(raw_manifest),
        policy,
        resamples=resamples,
        seed=seed,
    )
    return {
        "schema": EVALUATION_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_revision": revision or os.getenv("GITHUB_SHA") or "unknown",
        "manifest": {
            "path": str(manifest.resolve()),
            "sha256": hashlib.sha256(raw_manifest).hexdigest(),
        },
        "environment": {
            "scribe_version": __version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "normalization": policy.to_dict(),
        "results": evaluation.to_dict(),
    }


def build_comparison_report(
    baseline_manifest: Path,
    candidate_manifest: Path,
    *,
    case_sensitive: bool = False,
    keep_punctuation: bool = False,
    revision: str | None = None,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Build a versioned paired bootstrap comparison report for two manifests."""
    raw_baseline = baseline_manifest.read_bytes()
    raw_candidate = candidate_manifest.read_bytes()
    policy = NormalizationConfig(
        case_sensitive=case_sensitive,
        strip_punctuation=not keep_punctuation,
    )
    comparison = compare_evaluations(
        _parse_manifest(raw_baseline),
        _parse_manifest(raw_candidate),
        policy,
        resamples=resamples,
        seed=seed,
    )
    return {
        "schema": COMPARISON_SCHEMA,
        "generated_at": datetime.now(UTC).isoformat(),
        "source_revision": revision or os.getenv("GITHUB_SHA") or "unknown",
        "baseline_manifest": {
            "path": str(baseline_manifest.resolve()),
            "sha256": hashlib.sha256(raw_baseline).hexdigest(),
        },
        "candidate_manifest": {
            "path": str(candidate_manifest.resolve()),
            "sha256": hashlib.sha256(raw_candidate).hexdigest(),
        },
        "environment": {
            "scribe_version": __version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "normalization": policy.to_dict(),
        "comparison": comparison.to_dict(),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSONL evaluation manifest (baseline)")
    parser.add_argument(
        "--compare",
        type=Path,
        help="Second JSONL manifest (candidate) for paired bootstrap comparison",
    )
    parser.add_argument("--output", type=Path, help="Write the JSON report atomically")
    parser.add_argument(
        "--quiet-gaps",
        action="store_true",
        help="Score only annotated non-speech intervals and emit aggregate counts",
    )
    parser.add_argument("--revision", help="Source revision associated with the hypotheses")
    parser.add_argument("--case-sensitive", action="store_true")
    parser.add_argument("--keep-punctuation", action="store_true")
    parser.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_BOOTSTRAP_RESAMPLES,
        help="Number of bootstrap resamples for 95 percent intervals (default: 2000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_BOOTSTRAP_SEED,
        help="Deterministic random seed for bootstrap intervals (default: 2026)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        inputs = [args.manifest] + ([args.compare] if args.compare is not None else [])
        if args.output and any(args.output.resolve() == source.resolve() for source in inputs):
            raise ValueError("output would overwrite an input manifest")
        if args.quiet_gaps:
            policy = NormalizationConfig(
                case_sensitive=args.case_sensitive, strip_punctuation=not args.keep_punctuation
            )
            data = [source.read_bytes() for source in inputs]
            report = {
                "schema": "scribe.evaluation.quiet-gaps/v1",
                "scribe_version": __version__,
                "source_revision": args.revision or os.getenv("GITHUB_SHA") or "unknown",
                "manifest_sha256": [hashlib.sha256(raw).hexdigest() for raw in data],
                "normalization": policy.to_dict(),
                **quiet_gap_metrics(
                    _parse_manifest(data[0]),
                    policy,
                    candidate=_parse_manifest(data[1]) if args.compare is not None else None,
                    seed=args.seed,
                    resamples=args.resamples,
                ),
            }
        elif args.compare is not None:
            report = build_comparison_report(
                args.manifest,
                args.compare,
                case_sensitive=args.case_sensitive,
                keep_punctuation=args.keep_punctuation,
                revision=args.revision,
                resamples=args.resamples,
                seed=args.seed,
            )
        else:
            report = build_report(
                args.manifest,
                case_sensitive=args.case_sensitive,
                keep_punctuation=args.keep_punctuation,
                revision=args.revision,
                resamples=args.resamples,
                seed=args.seed,
            )
    except (OSError, OverflowError, TypeError, ValueError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2

    if args.output:
        atomic_write_json(args.output, report)
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
