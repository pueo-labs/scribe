"""Deterministic corpus metrics for transcription evaluation.

The evaluator deliberately separates measurement from model execution. A run
records reference text, hypothesis text, audio duration, and processing time;
this module then computes micro-averaged word error rate (WER), character error
rate (CER), substitution/deletion/insertion (S/D/I) counts, bootstrap and Wilson
confidence intervals, and paired run comparisons without loading any backend.
"""

from __future__ import annotations

import math
import random
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

NORMALIZATION_VERSION = "scribe.norm/v3"
EDIT_TIE_BREAK_ORDER = "equal < substitution < deletion < insertion"
UNSPACED_SCRIPT_LANGUAGES = frozenset({"zh", "ja", "th", "lo", "km", "my"})
DEFAULT_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_SEED = 2026
_Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class NormalizationConfig:
    """Explicit text normalization policy used before word and character alignment."""

    case_sensitive: bool = False
    strip_punctuation: bool = True

    @property
    def identity(self) -> str:
        """Stable, versioned identifier recorded in every evaluation report."""
        parts = [NORMALIZATION_VERSION]
        if self.case_sensitive:
            parts.append("case=sensitive")
        if not self.strip_punctuation:
            parts.append("punct=keep")
        return ";".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "identity": self.identity,
            "unicode": "NFKC",
            "case_sensitive": self.case_sensitive,
            "strip_punctuation": self.strip_punctuation,
        }


@dataclass(frozen=True, slots=True)
class EditCounts:
    """Exact substitution, deletion, and insertion counts for one alignment."""

    substitutions: int
    deletions: int
    insertions: int

    @property
    def distance(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def to_dict(self) -> dict[str, int]:
        return {
            "substitutions": self.substitutions,
            "deletions": self.deletions,
            "insertions": self.insertions,
        }


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Bounded 95 percent interval for an evaluation metric or paired difference."""

    low: float
    high: float
    confidence: float = 0.95
    method: str = "bootstrap"
    resamples: int | None = None
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "low": self.low,
            "high": self.high,
            "confidence": self.confidence,
            "method": self.method,
        }
        if self.resamples is not None:
            payload["resamples"] = self.resamples
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload


@dataclass(frozen=True, slots=True)
class EvaluationSample:
    """One measured transcription and the timing needed to reproduce its score."""

    sample_id: str
    reference: str
    hypothesis: str
    audio_seconds: float
    processing_seconds: float
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id must not be blank")
        if not math.isfinite(self.audio_seconds) or self.audio_seconds <= 0:
            raise ValueError("audio_seconds must be finite and greater than zero")
        if not math.isfinite(self.processing_seconds) or self.processing_seconds < 0:
            raise ValueError("processing_seconds must be finite and not negative")


@dataclass(frozen=True, slots=True)
class SampleEvaluation:
    """Word- and character-level accuracy and performance result for one sample."""

    sample_id: str
    reference_words: int
    hypothesis_words: int
    word_errors: int
    word_error_rate: float | None
    word_edits: EditCounts
    reference_chars: int
    hypothesis_chars: int
    char_errors: int
    char_error_rate: float | None
    char_edits: EditCounts
    primary_metric: Literal["wer", "cer"]
    real_time_factor: float
    exact_match: bool
    metadata: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.sample_id,
            "primary_metric": self.primary_metric,
            "reference_words": self.reference_words,
            "hypothesis_words": self.hypothesis_words,
            "word_errors": self.word_errors,
            "word_error_rate": self.word_error_rate,
            "word_edits": self.word_edits.to_dict(),
            "reference_chars": self.reference_chars,
            "hypothesis_chars": self.hypothesis_chars,
            "char_errors": self.char_errors,
            "char_error_rate": self.char_error_rate,
            "char_edits": self.char_edits.to_dict(),
            "real_time_factor": self.real_time_factor,
            "exact_match": self.exact_match,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class LanguageEvaluation:
    """Micro-averaged accuracy slice for one language tag."""

    language: str
    primary_metric: Literal["wer", "cer"]
    sample_count: int
    reference_words: int
    word_errors: int
    word_error_rate: float | None
    word_edits: EditCounts
    reference_chars: int
    char_errors: int
    char_error_rate: float | None
    char_edits: EditCounts

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "primary_metric": self.primary_metric,
            "sample_count": self.sample_count,
            "reference_words": self.reference_words,
            "word_errors": self.word_errors,
            "word_error_rate": self.word_error_rate,
            "word_edits": self.word_edits.to_dict(),
            "reference_chars": self.reference_chars,
            "char_errors": self.char_errors,
            "char_error_rate": self.char_error_rate,
            "char_edits": self.char_edits.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CorpusEvaluation:
    """Micro-averaged corpus result with S/D/I, CER, intervals, and per-sample evidence."""

    sample_count: int
    reference_words: int
    word_errors: int
    word_error_rate: float
    word_edits: EditCounts
    word_error_rate_ci: ConfidenceInterval
    reference_chars: int
    char_errors: int
    char_error_rate: float
    char_edits: EditCounts
    char_error_rate_ci: ConfidenceInterval
    audio_seconds: float
    processing_seconds: float
    real_time_factor: float
    exact_match_rate: float
    exact_match_rate_ci: ConfidenceInterval
    normalization_identity: str
    edit_tie_break: str
    bootstrap_seed: int
    bootstrap_resamples: int
    by_language: dict[str, LanguageEvaluation]
    samples: tuple[SampleEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "normalization_identity": self.normalization_identity,
            "edit_tie_break": self.edit_tie_break,
            "bootstrap_seed": self.bootstrap_seed,
            "bootstrap_resamples": self.bootstrap_resamples,
            "sample_count": self.sample_count,
            "reference_words": self.reference_words,
            "word_errors": self.word_errors,
            "word_error_rate": self.word_error_rate,
            "word_edits": self.word_edits.to_dict(),
            "word_error_rate_ci": self.word_error_rate_ci.to_dict(),
            "reference_chars": self.reference_chars,
            "char_errors": self.char_errors,
            "char_error_rate": self.char_error_rate,
            "char_edits": self.char_edits.to_dict(),
            "char_error_rate_ci": self.char_error_rate_ci.to_dict(),
            "audio_seconds": self.audio_seconds,
            "processing_seconds": self.processing_seconds,
            "real_time_factor": self.real_time_factor,
            "exact_match_rate": self.exact_match_rate,
            "exact_match_rate_ci": self.exact_match_rate_ci.to_dict(),
            "by_language": {lang: item.to_dict() for lang, item in self.by_language.items()},
            "samples": [sample.to_dict() for sample in self.samples],
        }


@dataclass(frozen=True, slots=True)
class PairedEvaluationComparison:
    """Paired bootstrap comparison between baseline and candidate runs on identical sample IDs."""

    sample_count: int
    normalization_identity: str
    bootstrap_seed: int
    bootstrap_resamples: int
    baseline_wer: float
    candidate_wer: float
    wer_diff: float
    wer_diff_ci: ConfidenceInterval
    baseline_cer: float
    candidate_cer: float
    cer_diff: float
    cer_diff_ci: ConfidenceInterval
    baseline_rtf: float
    candidate_rtf: float
    rtf_diff: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "normalization_identity": self.normalization_identity,
            "bootstrap_seed": self.bootstrap_seed,
            "bootstrap_resamples": self.bootstrap_resamples,
            "baseline_wer": self.baseline_wer,
            "candidate_wer": self.candidate_wer,
            "wer_diff": self.wer_diff,
            "wer_diff_ci": self.wer_diff_ci.to_dict(),
            "baseline_cer": self.baseline_cer,
            "candidate_cer": self.candidate_cer,
            "cer_diff": self.cer_diff,
            "cer_diff_ci": self.cer_diff_ci.to_dict(),
            "baseline_rtf": self.baseline_rtf,
            "candidate_rtf": self.candidate_rtf,
            "rtf_diff": self.rtf_diff,
        }


def _primary_language_code(metadata: dict[str, str]) -> str | None:
    raw = metadata.get("language", "").strip()
    if not raw:
        return None
    primary = raw.lower().replace("_", "-").split("-", 1)[0]
    return primary or None


def primary_metric_for_language(language: str | None) -> Literal["wer", "cer"]:
    """Return ``cer`` for unspaced scripts (zh, ja, th, lo, km, my), else ``wer``."""
    if language:
        subtag = language.strip().lower().replace("_", "-").split("-", 1)[0]
        if subtag in UNSPACED_SCRIPT_LANGUAGES:
            return "cer"
    return "wer"


def _is_token_core(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category[0] in {"L", "N", "M"}


def normalize_words(text: str, config: NormalizationConfig | None = None) -> tuple[str, ...]:
    """Normalize text into the explicit versioned token stream used for WER scoring.

    Default policy (``scribe.norm/v3``):
    - Unicode NFKC normalization and case folding.
    - Combining marks (``M*``) remain attached to their base characters.
    - Punctuation and symbols split tokens except inside numbers (``$3.50``,
      ``-3.5%``, ``10:30``, ``1,200``) and contractions (``don't``, ``it's``).
    - A sign belongs to a number only when no letter, digit, or mark precedes it,
      so the hyphen in ``covid-19`` or ``2020-2021`` separates tokens.
    """
    policy = config or NormalizationConfig()
    normalized = unicodedata.normalize("NFKC", text)
    if not policy.case_sensitive:
        normalized = normalized.casefold()
    if not policy.strip_punctuation:
        return tuple(normalized.split())

    n = len(normalized)
    tokens: list[str] = []
    i = 0
    while i < n:
        ch = normalized[i]
        if not _is_token_core(ch):
            i += 1
            continue
        start = i
        i += 1
        while i < n:
            cur = normalized[i]
            if (
                _is_token_core(cur)
                or (
                    cur in ".,:"
                    and normalized[i - 1].isdigit()
                    and i + 1 < n
                    and normalized[i + 1].isdigit()
                )
                or (
                    cur in {"'", "\u2019"}
                    and unicodedata.category(normalized[i - 1])[0] in {"L", "M"}
                    and i + 1 < n
                    and unicodedata.category(normalized[i + 1])[0] == "L"
                )
            ):
                i += 1
            else:
                break
        end = i
        token = normalized[start:end].replace("\u2019", "'")
        if token[0].isdigit():
            prefix_start = start
            while prefix_start > 0 and (
                (
                    normalized[prefix_start - 1] in "+-±\u2212"
                    and (prefix_start < 2 or not _is_token_core(normalized[prefix_start - 2]))
                )
                or unicodedata.category(normalized[prefix_start - 1]) == "Sc"
            ):
                prefix_start -= 1
            suffix_end = end
            while suffix_end < n and (
                normalized[suffix_end] in "%‰‱\u066a"
                or unicodedata.category(normalized[suffix_end]) == "Sc"
            ):
                suffix_end += 1
            token = normalized[prefix_start:suffix_end].replace("\u2212", "-")
            i = suffix_end
        tokens.append(token)
    return tuple(tokens)


def normalize_chars(text: str, config: NormalizationConfig | None = None) -> tuple[str, ...]:
    """Normalize text into base-plus-combining-marks units with whitespace excluded."""
    joined = "".join(normalize_words(text, config))
    units: list[str] = []
    for ch in joined:
        if unicodedata.category(ch).startswith("M") and units:
            units[-1] += ch
        else:
            units.append(ch)
    return tuple(units)


def align_edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> EditCounts:
    """Return exact Levenshtein S/D/I counts in O(len(hypothesis)) memory.

    Deterministic tie-break order on equal total edit distance:
    ``equal < substitution < deletion < insertion``.
    """
    m = len(hypothesis)
    # Each entry stores (distance, substitutions, deletions, insertions).
    previous: list[tuple[int, int, int, int]] = [(j, 0, 0, j) for j in range(m + 1)]
    for i, ref_item in enumerate(reference, start=1):
        current: list[tuple[int, int, int, int]] = [(i, 0, i, 0)]
        for j, hyp_item in enumerate(hypothesis, start=1):
            diag_dist, diag_s, diag_d, diag_i = previous[j - 1]
            if ref_item == hyp_item:
                sub_cand = (diag_dist, diag_s, diag_d, diag_i)
            else:
                sub_cand = (diag_dist + 1, diag_s + 1, diag_d, diag_i)

            up_dist, up_s, up_d, up_i = previous[j]
            del_cand = (up_dist + 1, up_s, up_d + 1, up_i)

            left_dist, left_s, left_d, left_i = current[-1]
            ins_cand = (left_dist + 1, left_s, left_d, left_i + 1)

            if sub_cand[0] <= del_cand[0] and sub_cand[0] <= ins_cand[0]:
                current.append(sub_cand)
            elif del_cand[0] <= ins_cand[0]:
                current.append(del_cand)
            else:
                current.append(ins_cand)
        previous = current
    _, subs, dels, ins = previous[m]
    return EditCounts(substitutions=subs, deletions=dels, insertions=ins)


def word_edit_distance(reference: tuple[str, ...], hypothesis: tuple[str, ...]) -> int:
    """Return Levenshtein distance between two normalized token sequences."""
    return align_edit_counts(reference, hypothesis).distance


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    weight = pos - lo
    return float(sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight)


def wilson_interval(successes: int, total: int, *, confidence: float = 0.95) -> ConfidenceInterval:
    """Return the closed-form 95 percent Wilson score interval for a proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes must lie between 0 and total")
    if abs(confidence - 0.95) > 1e-9:
        raise ValueError("only 0.95 confidence is supported for Wilson intervals")
    z = _Z_95
    z2 = z * z
    p = successes / total
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return ConfidenceInterval(
        low=max(0.0, center - margin),
        high=min(1.0, center + margin),
        confidence=confidence,
        method="wilson",
    )


def bootstrap_ratio_interval(
    numerators: Sequence[int],
    denominators: Sequence[int],
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> ConfidenceInterval:
    """Return a reproducible 95 percent percentile bootstrap CI for micro-averaged ratios."""
    if len(numerators) != len(denominators) or not numerators:
        raise ValueError("numerators and denominators must be non-empty and equal length")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    total_denom = sum(denominators)
    if total_denom <= 0:
        raise ValueError("total denominator must be positive")
    point = sum(numerators) / total_denom

    n = len(numerators)
    rng = random.Random(seed)  # noqa: S311 - deterministic statistical resampling
    estimates: list[float] = []
    for _ in range(resamples):
        num_sum = 0
        den_sum = 0
        for _ in range(n):
            idx = rng.randrange(n)
            num_sum += numerators[idx]
            den_sum += denominators[idx]
        if den_sum > 0:
            estimates.append(num_sum / den_sum)
    if not estimates:
        estimates.append(point)
    estimates.sort()
    return ConfidenceInterval(
        low=_quantile(estimates, 0.025),
        high=_quantile(estimates, 0.975),
        confidence=0.95,
        method="bootstrap",
        resamples=resamples,
        seed=seed,
    )


def evaluate_samples(
    samples: Iterable[EvaluationSample],
    normalization: NormalizationConfig | None = None,
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> CorpusEvaluation:
    """Compute micro WER, CER, S/D/I, intervals, and RTF for a non-empty corpus."""
    materialized = tuple(samples)
    if not materialized:
        raise ValueError("at least one evaluation sample is required")
    if resamples < 1:
        raise ValueError("resamples must be at least 1")

    policy = normalization or NormalizationConfig()
    results: list[SampleEvaluation] = []
    total_reference_words = 0
    total_word_subs = 0
    total_word_dels = 0
    total_word_ins = 0
    total_reference_chars = 0
    total_char_subs = 0
    total_char_dels = 0
    total_char_ins = 0
    total_audio_seconds = 0.0
    total_processing_seconds = 0.0
    exact_matches = 0
    lang_buckets: dict[str, list[SampleEvaluation]] = {}

    for sample in materialized:
        ref_words = normalize_words(sample.reference, policy)
        hyp_words = normalize_words(sample.hypothesis, policy)
        w_edits = align_edit_counts(ref_words, hyp_words)
        w_errors = w_edits.distance
        w_ref_count = len(ref_words)

        ref_chars = normalize_chars(sample.reference, policy)
        hyp_chars = normalize_chars(sample.hypothesis, policy)
        c_edits = align_edit_counts(ref_chars, hyp_chars)
        c_errors = c_edits.distance
        c_ref_count = len(ref_chars)

        lang_code = _primary_language_code(sample.metadata)
        primary_metric = primary_metric_for_language(lang_code)
        is_exact = ref_chars == hyp_chars if primary_metric == "cer" else ref_words == hyp_words

        sample_result = SampleEvaluation(
            sample_id=sample.sample_id,
            reference_words=w_ref_count,
            hypothesis_words=len(hyp_words),
            word_errors=w_errors,
            word_error_rate=w_errors / w_ref_count if w_ref_count else None,
            word_edits=w_edits,
            reference_chars=c_ref_count,
            hypothesis_chars=len(hyp_chars),
            char_errors=c_errors,
            char_error_rate=c_errors / c_ref_count if c_ref_count else None,
            char_edits=c_edits,
            primary_metric=primary_metric,
            real_time_factor=sample.processing_seconds / sample.audio_seconds,
            exact_match=is_exact,
            metadata=dict(sample.metadata),
        )
        results.append(sample_result)
        if lang_code is not None:
            lang_buckets.setdefault(lang_code, []).append(sample_result)

        total_reference_words += w_ref_count
        total_word_subs += w_edits.substitutions
        total_word_dels += w_edits.deletions
        total_word_ins += w_edits.insertions
        total_reference_chars += c_ref_count
        total_char_subs += c_edits.substitutions
        total_char_dels += c_edits.deletions
        total_char_ins += c_edits.insertions
        total_audio_seconds += sample.audio_seconds
        total_processing_seconds += sample.processing_seconds
        exact_matches += int(is_exact)

    if total_reference_words == 0:
        raise ValueError("the corpus must contain at least one reference word")

    total_word_edits = EditCounts(total_word_subs, total_word_dels, total_word_ins)
    total_char_edits = EditCounts(total_char_subs, total_char_dels, total_char_ins)
    wer_ci = bootstrap_ratio_interval(
        [item.word_errors for item in results],
        [item.reference_words for item in results],
        resamples=resamples,
        seed=seed,
    )
    cer_ci = bootstrap_ratio_interval(
        [item.char_errors for item in results],
        [item.reference_chars for item in results],
        resamples=resamples,
        seed=seed,
    )
    em_ci = wilson_interval(exact_matches, len(materialized))

    by_language: dict[str, LanguageEvaluation] = {}
    for lang_code in sorted(lang_buckets):
        items = lang_buckets[lang_code]
        lw_ref = sum(item.reference_words for item in items)
        lw_edits = EditCounts(
            sum(item.word_edits.substitutions for item in items),
            sum(item.word_edits.deletions for item in items),
            sum(item.word_edits.insertions for item in items),
        )
        lc_ref = sum(item.reference_chars for item in items)
        lc_edits = EditCounts(
            sum(item.char_edits.substitutions for item in items),
            sum(item.char_edits.deletions for item in items),
            sum(item.char_edits.insertions for item in items),
        )
        by_language[lang_code] = LanguageEvaluation(
            language=lang_code,
            primary_metric=primary_metric_for_language(lang_code),
            sample_count=len(items),
            reference_words=lw_ref,
            word_errors=lw_edits.distance,
            word_error_rate=lw_edits.distance / lw_ref if lw_ref else None,
            word_edits=lw_edits,
            reference_chars=lc_ref,
            char_errors=lc_edits.distance,
            char_error_rate=lc_edits.distance / lc_ref if lc_ref else None,
            char_edits=lc_edits,
        )

    return CorpusEvaluation(
        sample_count=len(materialized),
        reference_words=total_reference_words,
        word_errors=total_word_edits.distance,
        word_error_rate=total_word_edits.distance / total_reference_words,
        word_edits=total_word_edits,
        word_error_rate_ci=wer_ci,
        reference_chars=total_reference_chars,
        char_errors=total_char_edits.distance,
        char_error_rate=total_char_edits.distance / total_reference_chars,
        char_edits=total_char_edits,
        char_error_rate_ci=cer_ci,
        audio_seconds=total_audio_seconds,
        processing_seconds=total_processing_seconds,
        real_time_factor=total_processing_seconds / total_audio_seconds,
        exact_match_rate=exact_matches / len(materialized),
        exact_match_rate_ci=em_ci,
        normalization_identity=policy.identity,
        edit_tie_break=EDIT_TIE_BREAK_ORDER,
        bootstrap_seed=seed,
        bootstrap_resamples=resamples,
        by_language=by_language,
        samples=tuple(results),
    )


def _index_unique_samples(
    samples: Iterable[EvaluationSample], label: str
) -> tuple[tuple[str, ...], dict[str, EvaluationSample]]:
    order: list[str] = []
    by_id: dict[str, EvaluationSample] = {}
    for sample in samples:
        if sample.sample_id in by_id:
            raise ValueError(f"{label} contains duplicate sample id: {sample.sample_id}")
        order.append(sample.sample_id)
        by_id[sample.sample_id] = sample
    if not order:
        raise ValueError(f"{label} must contain at least one evaluation sample")
    return tuple(order), by_id


def compare_evaluations(
    baseline: Iterable[EvaluationSample],
    candidate: Iterable[EvaluationSample],
    normalization: NormalizationConfig | None = None,
    *,
    resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> PairedEvaluationComparison:
    """Compute paired WER/CER differences (candidate - baseline) with bootstrap intervals."""
    base_order, base_map = _index_unique_samples(baseline, "baseline")
    _, cand_map = _index_unique_samples(candidate, "candidate")

    base_ids = set(base_map)
    cand_ids = set(cand_map)
    if base_ids != cand_ids:
        missing = sorted(base_ids - cand_ids)
        extra = sorted(cand_ids - base_ids)
        raise ValueError(
            "paired comparison requires identical sample ids "
            f"(missing_in_candidate={missing}, extra_in_candidate={extra})"
        )

    policy = normalization or NormalizationConfig()
    ordered_base = tuple(base_map[sid] for sid in base_order)
    ordered_cand = tuple(cand_map[sid] for sid in base_order)
    base_eval = evaluate_samples(ordered_base, policy, resamples=resamples, seed=seed)
    cand_eval = evaluate_samples(ordered_cand, policy, resamples=resamples, seed=seed)

    n = len(base_order)
    rng = random.Random(seed)  # noqa: S311 - deterministic statistical resampling
    wer_diffs: list[float] = []
    cer_diffs: list[float] = []
    for _ in range(resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_w_den = sum(base_eval.samples[i].reference_words for i in idxs)
        c_w_den = sum(cand_eval.samples[i].reference_words for i in idxs)
        if b_w_den > 0 and c_w_den > 0:
            b_wer = sum(base_eval.samples[i].word_errors for i in idxs) / b_w_den
            c_wer = sum(cand_eval.samples[i].word_errors for i in idxs) / c_w_den
            wer_diffs.append(c_wer - b_wer)

        b_c_den = sum(base_eval.samples[i].reference_chars for i in idxs)
        c_c_den = sum(cand_eval.samples[i].reference_chars for i in idxs)
        if b_c_den > 0 and c_c_den > 0:
            b_cer = sum(base_eval.samples[i].char_errors for i in idxs) / b_c_den
            c_cer = sum(cand_eval.samples[i].char_errors for i in idxs) / c_c_den
            cer_diffs.append(c_cer - b_cer)

    wer_diff = cand_eval.word_error_rate - base_eval.word_error_rate
    cer_diff = cand_eval.char_error_rate - base_eval.char_error_rate
    if not wer_diffs:
        wer_diffs.append(wer_diff)
    if not cer_diffs:
        cer_diffs.append(cer_diff)
    wer_diffs.sort()
    cer_diffs.sort()

    return PairedEvaluationComparison(
        sample_count=n,
        normalization_identity=policy.identity,
        bootstrap_seed=seed,
        bootstrap_resamples=resamples,
        baseline_wer=base_eval.word_error_rate,
        candidate_wer=cand_eval.word_error_rate,
        wer_diff=wer_diff,
        wer_diff_ci=ConfidenceInterval(
            low=_quantile(wer_diffs, 0.025),
            high=_quantile(wer_diffs, 0.975),
            confidence=0.95,
            method="paired_bootstrap",
            resamples=resamples,
            seed=seed,
        ),
        baseline_cer=base_eval.char_error_rate,
        candidate_cer=cand_eval.char_error_rate,
        cer_diff=cer_diff,
        cer_diff_ci=ConfidenceInterval(
            low=_quantile(cer_diffs, 0.025),
            high=_quantile(cer_diffs, 0.975),
            confidence=0.95,
            method="paired_bootstrap",
            resamples=resamples,
            seed=seed,
        ),
        baseline_rtf=base_eval.real_time_factor,
        candidate_rtf=cand_eval.real_time_factor,
        rtf_diff=cand_eval.real_time_factor - base_eval.real_time_factor,
    )
