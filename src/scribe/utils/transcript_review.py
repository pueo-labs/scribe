"""Bounded timeline comparison and literal-safe acoustic review publication."""

import json
import math
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import file_digest
from pathlib import Path

from scribe.models.transcript import Transcript
from scribe.models.transcription_review import AcousticPass, ReviewReceipt, ReviewSpan
from scribe.utils.review_timeline import TimedTextIndex
from scribe.utils.safe_write import atomic_write, safe_copy
from scribe.utils.transcript_writers import transcript_to_dict

_BUCKET_SECONDS = 15.0
_COMPARISON_TOKEN_LIMIT = 2048
_EDGE_TOLERANCE_SECONDS = 1.0


def _is_word_char(ch: str) -> bool:
    category = unicodedata.category(ch)
    return category[0] in {"L", "N", "M"} or ch == "_"


def _is_unspaced_script_char(ch: str) -> bool:
    code = ord(ch)
    if (
        0x0E00 <= code <= 0x0E7F  # Thai
        or 0x0E80 <= code <= 0x0EFF  # Lao
        or 0x1000 <= code <= 0x109F  # Myanmar
        or 0x1780 <= code <= 0x17FF  # Khmer
        or 0x19E0 <= code <= 0x19FF  # Khmer Symbols
        or 0xA9E0 <= code <= 0xA9FF  # Myanmar Extended-B
        or 0xAA60 <= code <= 0xAA7F  # Myanmar Extended-A
    ):
        return True
    name = unicodedata.name(ch, "")
    return "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name


def _split_base_plus_marks(word: str) -> list[str]:
    """Split an unspaced-script word into base-character plus combining-mark clusters."""
    clusters: list[str] = []
    for ch in word:
        if unicodedata.category(ch).startswith("M") and clusters:
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return clusters


def _tokens(text: str) -> list[str]:
    """Tokenize text for bounded acoustic comparison without dropping combining marks.

    Unicode combining marks (category ``M*``) stay attached to their base characters
    so vowel signs and diacritics (Devanagari matras, Thai/Lao/Khmer/Myanmar marks,
    and Arabic harakat) are never dropped or split into spurious token fragments.
    Optional Arabic harakat are intentionally preserved on their base letters so an
    Arabic word with and without harakat remains a single-token comparison.
    Unspaced scripts (CJK, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar) are split
    into base-plus-combining-marks clusters; numeric signs, currency symbols, and
    percent markers remain attached to numeric tokens.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    n = len(text)
    words: list[str] = []
    i = 0
    while i < n:
        if not _is_word_char(text[i]):
            i += 1
            continue
        start = i
        i += 1
        while i < n:
            ch = text[i]
            if _is_word_char(ch) or (
                ch in ".," and text[i - 1].isdigit() and i + 1 < n and text[i + 1].isdigit()
            ):
                i += 1
            else:
                break
        end = i
        word = text[start:end]
        if word[0].isdigit():
            prefix_start = start
            while prefix_start > 0 and (
                text[prefix_start - 1] in "+-±\u2212"
                or unicodedata.category(text[prefix_start - 1]) == "Sc"
            ):
                prefix_start -= 1
            suffix_end = end
            while suffix_end < n and (
                text[suffix_end] in "%‰‱\u066a" or unicodedata.category(text[suffix_end]) == "Sc"
            ):
                suffix_end += 1
            word = text[prefix_start:suffix_end].replace("\u2212", "-")
            i = suffix_end
        words.append(word)

    tokens: list[str] = []
    for word in words:
        if any(_is_unspaced_script_char(ch) for ch in word):
            tokens.extend(_split_base_plus_marks(word))
        else:
            tokens.append(word)
    return tokens


@dataclass(frozen=True)
class _BucketData:
    index: int
    start: float
    end: float
    first: str
    second: str
    left: list[str]
    right: list[str]


@dataclass(frozen=True)
class _TimedToken:
    token: str
    bucket_idx: int
    start: float
    end: float
    raw_text: str


def _intervals_near(left: _TimedToken, right: _TimedToken, tolerance: float) -> bool:
    return left.start - tolerance <= right.end and right.start - tolerance <= left.end


def _timed_tokens_for_bucket(
    index: TimedTextIndex, bucket_idx: int, start: float, end: float
) -> list[_TimedToken]:
    timed: list[_TimedToken] = []
    for item_start, item_end, _, text in index.items_at(start, end):
        stripped = text.strip()
        for tok in _tokens(text):
            timed.append(_TimedToken(tok, bucket_idx, item_start, item_end, stripped))
    return timed


def _single_bucket_span(bucket: _BucketData) -> ReviewSpan:
    matcher = SequenceMatcher(None, bucket.left, bucket.right, autojunk=False)
    reasons: tuple[str, ...] = tuple(
        sorted({tag for tag, *_ in matcher.get_opcodes() if tag != "equal"})
    )
    if [token for token in bucket.left if any(c.isdigit() for c in token)] != [
        token for token in bucket.right if any(c.isdigit() for c in token)
    ]:
        reasons += ("numeric disagreement",)
    if not bucket.left or not bucket.right:
        reasons += ("speech coverage disagreement",)
    return ReviewSpan(bucket.start, bucket.end, reasons, bucket.first, bucket.second)


def _reconcile_bucket_run(
    run: list[_BucketData],
    primary_index: TimedTextIndex,
    secondary_index: TimedTextIndex,
) -> list[ReviewSpan]:
    """Align adjacent disagreeing buckets so words shifting across 15 s edges do not double-flag."""
    if len(run) == 1:
        return [_single_bucket_span(run[0])]

    left_items: list[_TimedToken] = []
    right_items: list[_TimedToken] = []
    bucket_by_idx = {bucket.index: bucket for bucket in run}
    for bucket in run:
        left_items.extend(
            _timed_tokens_for_bucket(primary_index, bucket.index, bucket.start, bucket.end)
        )
        right_items.extend(
            _timed_tokens_for_bucket(secondary_index, bucket.index, bucket.start, bucket.end)
        )

    left_seq = [item.token for item in left_items]
    right_seq = [item.token for item in right_items]
    matcher = SequenceMatcher(None, left_seq, right_seq, autojunk=False)

    edits_by_bucket: dict[int, list[tuple[str, list[_TimedToken], list[_TimedToken]]]] = {}
    matched_left_buckets: set[int] = set()
    matched_right_buckets: set[int] = set()

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                left_tok = left_items[i1 + offset]
                right_tok = right_items[j1 + offset]
                if _intervals_near(left_tok, right_tok, _EDGE_TOLERANCE_SECONDS):
                    matched_left_buckets.add(left_tok.bucket_idx)
                    matched_right_buckets.add(right_tok.bucket_idx)
                else:
                    edits_by_bucket.setdefault(left_tok.bucket_idx, []).append(
                        ("delete", [left_tok], [])
                    )
                    edits_by_bucket.setdefault(right_tok.bucket_idx, []).append(
                        ("insert", [], [right_tok])
                    )
            continue

        left_slice = left_items[i1:i2]
        right_slice = right_items[j1:j2]
        owner = left_slice[0].bucket_idx if left_slice else right_slice[0].bucket_idx
        edits_by_bucket.setdefault(owner, []).append((tag, left_slice, right_slice))

    emitted: list[ReviewSpan] = []
    for bucket in run:
        bucket_edits = edits_by_bucket.get(bucket.index)
        if not bucket_edits:
            continue
        reason_tags = sorted({tag for tag, _, _ in bucket_edits})
        reasons: tuple[str, ...] = tuple(reason_tags)
        left_nums = [
            tok.token
            for _, l_slice, _ in bucket_edits
            for tok in l_slice
            if any(c.isdigit() for c in tok.token)
        ]
        right_nums = [
            tok.token
            for _, _, r_slice in bucket_edits
            for tok in r_slice
            if any(c.isdigit() for c in tok.token)
        ]
        if left_nums != right_nums:
            reasons += ("numeric disagreement",)

        has_primary_coverage = bool(bucket.left) or bucket.index in matched_right_buckets
        has_secondary_coverage = bool(bucket.right) or bucket.index in matched_left_buckets
        if (not has_primary_coverage) or (not has_secondary_coverage):
            reasons += ("speech coverage disagreement",)

        primary_text = bucket.first
        secondary_text = bucket.second
        # Include cross-edge counterpart text involved in this bucket's edits so review
        # output shows both sides when a replacement straddles a 15 s boundary.
        extra_primary = [
            tok.raw_text
            for _, l_slice, _ in bucket_edits
            for tok in l_slice
            if tok.bucket_idx != bucket.index and tok.raw_text
        ]
        extra_secondary = [
            tok.raw_text
            for _, _, r_slice in bucket_edits
            for tok in r_slice
            if tok.bucket_idx != bucket.index and tok.raw_text
        ]
        if extra_primary:
            unique_primary = list(dict.fromkeys(extra_primary))
            primary_text = " ".join(part for part in (primary_text, *unique_primary) if part)
        if extra_secondary:
            unique_secondary = list(dict.fromkeys(extra_secondary))
            secondary_text = " ".join(part for part in (secondary_text, *unique_secondary) if part)

        emitted.append(
            ReviewSpan(
                bucket_by_idx[bucket.index].start,
                bucket_by_idx[bucket.index].end,
                reasons,
                primary_text,
                secondary_text,
            )
        )
    return emitted


def _shared_speech_gaps(
    primary: TimedTextIndex, secondary: AcousticPass, secondary_index: TimedTextIndex
) -> list[ReviewSpan]:
    """Exact VAD locations expose omissions even when both decodes agree on nothing."""
    intervals: list[tuple[float, float]] = []
    for start, end in sorted(span for window in secondary.windows for span in window.speech_spans):
        if intervals and start <= intervals[-1][1]:
            previous = intervals.pop()
            intervals.append((previous[0], max(previous[1], end)))
        else:
            intervals.append((start, end))
    coverage: dict[int, float] = {}
    for start, end in intervals:
        start, end = max(0, start), min(secondary.normalized_seconds, end)
        cursor = start
        while cursor < end:
            bucket = int(cursor // 5)
            stop = min(end, (bucket + 1) * 5)
            coverage[bucket] = coverage.get(bucket, 0) + stop - cursor
            cursor = stop
    gaps = []
    for bucket, speech_seconds in sorted(coverage.items()):
        start, end = bucket * 5.0, min((bucket + 1) * 5.0, secondary.normalized_seconds)
        if (
            speech_seconds >= 0.5
            and not primary.has_text(start, end)
            and not secondary_index.has_text(start, end)
        ):
            gaps.append(
                ReviewSpan(
                    start, end, ("possible speech omitted by both passes; listen to source",)
                )
            )
    return gaps


def compare_passes(primary: Transcript, secondary: AcousticPass) -> list[ReviewSpan]:
    """Short time buckets bound edit alignment; disagreement is not reference WER."""
    duration = secondary.normalized_seconds
    if not math.isfinite(duration) or not 0 < duration <= 48 * 3600:
        raise ValueError("Invalid prepared source duration; acoustic comparison refused")
    if primary.duration is not None and (
        not math.isfinite(primary.duration) or primary.duration < 0
    ):
        raise ValueError("Invalid primary duration; acoustic comparison refused")
    primary_index = TimedTextIndex.build(primary)
    secondary_index = TimedTextIndex.build(secondary.transcript)
    spans = _shared_speech_gaps(primary_index, secondary, secondary_index)
    if primary.duration is not None and abs(primary.duration - duration) > 1:
        spans.append(ReviewSpan(0, duration, ("primary duration differs from decoded source",)))
    start = 0.0
    bucket_idx = 0
    pending_run: list[_BucketData] = []
    run_left_tokens = 0
    run_right_tokens = 0

    def _flush_run() -> None:
        nonlocal pending_run, run_left_tokens, run_right_tokens
        if pending_run:
            spans.extend(_reconcile_bucket_run(pending_run, primary_index, secondary_index))
            pending_run = []
            run_left_tokens = 0
            run_right_tokens = 0

    while start < duration:
        end = min(duration, start + _BUCKET_SECONDS)
        first = primary_index.text_at(start, end)
        second = secondary_index.text_at(start, end)
        left, right = _tokens(first), _tokens(second)
        if left == right:
            _flush_run()
        elif max(len(left), len(right)) > _COMPARISON_TOKEN_LIMIT:
            _flush_run()
            # Never align an unbounded transcript or pathological model output.
            spans.append(
                ReviewSpan(
                    start,
                    end,
                    ("comparison token limit; requires source review",),
                    first,
                    second,
                )
            )
        else:
            if pending_run and (
                run_left_tokens + len(left) > _COMPARISON_TOKEN_LIMIT
                or run_right_tokens + len(right) > _COMPARISON_TOKEN_LIMIT
            ):
                _flush_run()
            pending_run.append(_BucketData(bucket_idx, start, end, first, second, left, right))
            run_left_tokens += len(left)
            run_right_tokens += len(right)
        start = end
        bucket_idx += 1
    _flush_run()
    for window in secondary.windows:
        if window.stable_language is None and window.status != "no_speech":
            spans.append(ReviewSpan(window.start, window.end, ("uncertain language",)))
        if window.speech_seconds >= 0.25 and not primary_index.has_text(window.start, window.end):
            spans.append(ReviewSpan(window.start, window.end, ("possible primary speech gap",)))
    for diagnostic in secondary.diagnostics:
        diagnostic_reasons = []
        if diagnostic.avg_logprob < -1:
            diagnostic_reasons.append("weak acoustic score")
        if diagnostic.compression_ratio > 2.4:
            diagnostic_reasons.append("repetition risk")
        if diagnostic.temperature > 0:
            diagnostic_reasons.append("temperature fallback")
        if diagnostic_reasons:
            spans.append(ReviewSpan(diagnostic.start, diagnostic.end, tuple(diagnostic_reasons)))
    return sorted(spans, key=lambda span: (span.start, span.end, span.reasons))


def primary_flags(acoustic: AcousticPass) -> list[ReviewSpan]:
    spans = []
    previous: str | None = None
    forced = acoustic.transcript.metadata.get("requested_language")
    for window in acoustic.windows:
        language = window.stable_language
        reasons = []
        if language and previous and language != previous:
            reasons.append("language switch boundary; short switches may be missed")
        if forced and language and forced != language:
            reasons.append("observed language conflicts with forced primary language")
        if window.status != "no_speech" and language is None:
            reasons.append("uncertain primary language")
        if reasons:
            spans.append(ReviewSpan(window.start, window.end, tuple(reasons)))
        if language:
            previous = language
    for diagnostic in acoustic.diagnostics:
        if (
            diagnostic.avg_logprob < -1
            or diagnostic.compression_ratio > 2.4
            or diagnostic.temperature > 0
        ):
            spans.append(
                ReviewSpan(
                    diagnostic.start,
                    diagnostic.end,
                    ("primary acoustic diagnostic requires review",),
                )
            )
    return spans


def _clock(seconds: float) -> str:
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours:02}:{minutes:02}:{seconds:04.1f}"


def render_review(receipt: ReviewReceipt) -> str:
    lines = [
        "# Acoustic transcription review",
        "",
        receipt.to_dict()["limits"],
        "",
        f"Status: {receipt.status}; requires source review: {receipt.requires_review}",
        f"Primary: {receipt.primary_backend} / {receipt.primary_model}",
        f"Secondary: faster-whisper / {receipt.secondary_model}",
        f"Comparison: {receipt.comparison_kind}",
        f"Source: {json.dumps(receipt.source_path, ensure_ascii=False)}",
        f"Source SHA-256: {receipt.source_sha256 or 'unavailable'}",
        f"Measured review elapsed: {receipt.elapsed_seconds:.1f} seconds",
        "",
        "Language scores and acoustic scores are model outputs, not calibrated correctness.",
        "Language windows cover the timeline; brief or within-window switches can be missed.",
        "Review time buckets can flag timestamp jitter as disagreement. No text was corrected.",
        "",
    ]
    for label, windows in (
        ("Primary", receipt.language_windows),
        ("Secondary", receipt.secondary_language_windows),
    ):
        if not windows:
            continue
        lines.extend(
            [
                f"## {label} language observations",
                "",
                "| Source time | Observed model language/score | Status |",
                "| --- | --- | --- |",
            ]
        )
        for window in windows[:100]:
            candidate = (
                f"{window.candidates[0][0]} / {window.candidates[0][1]:.3f}"
                if window.candidates
                else "none"
            )
            candidate = candidate.replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {_clock(window.start)} to {_clock(window.end)} | {candidate} | {window.status} |"
            )
        lines.extend(
            [
                "",
                "All windows and speech spans are retained in review.json; this table shows up to 100 windows.",
                "",
            ]
        )
    if receipt.error:
        lines.extend(["Incomplete requested review: " + receipt.error, ""])
    if not receipt.spans:
        lines.extend(["No differences were flagged. This does not establish accuracy.", ""])
    for span in receipt.spans:
        lines.extend(
            [
                f"## {_clock(span.start)} to {_clock(span.end)}",
                "",
                "Requires review: " + "; ".join(span.reasons),
                "",
                f"Listen to source {_clock(max(0, span.start - 2))} to {_clock(span.end + 2)}.",
                "",
            ]
        )
        for label, text in (("Primary", span.primary), ("Secondary", span.secondary)):
            if text:
                # Indent source text so model-produced Markdown stays literal.
                lines.extend([label + ":", "", *("    " + line for line in text.splitlines()), ""])
    return "\n".join(lines)


def publish_review(
    folder: Path,
    receipt: ReviewReceipt,
    primary: Transcript | None,
    secondary: Transcript | None,
    *,
    primary_text_path: Path | None = None,
) -> list[Path]:
    """Write individual files atomically; publish the governing receipt last."""
    artifacts = []
    if primary_text_path is not None:
        snapshot = safe_copy(primary_text_path, folder / "primary-text.txt")
        with snapshot.open("rb") as stream:
            snapshot_sha256 = file_digest(stream, "sha256").hexdigest()
        receipt.primary_options.update(
            original_primary_text_path=str(primary_text_path.resolve()),
            primary_text_path=str(snapshot.resolve()),
            primary_text_sha256=snapshot_sha256,
        )
        artifacts.append(snapshot)
    for name, transcript in (("primary-acoustic.json", primary), ("secondary.json", secondary)):
        if transcript is not None:
            path = folder / name
            atomic_write(
                path,
                json.dumps(transcript_to_dict(transcript), ensure_ascii=False, indent=2) + "\n",
            )
            artifacts.append(path)
    markdown = folder / "review.md"
    atomic_write(markdown, render_review(receipt))
    artifacts.append(markdown)
    manifest = folder / "review.json"
    receipt.artifacts = [str(path) for path in [*artifacts, manifest]]
    atomic_write(manifest, json.dumps(receipt.to_dict(), ensure_ascii=False, indent=2) + "\n")
    return [*artifacts, manifest]
