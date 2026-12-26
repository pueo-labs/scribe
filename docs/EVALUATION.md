# Reproducible Evaluation

Scribe performance and quality claims must be backed by a versioned report, not
an anecdotal run. The repository includes a backend-independent evaluator for
word error rate (WER), character error rate (CER), substitution/deletion/insertion
(S/D/I) counts, confidence intervals, paired comparisons, and real-time factor
(RTF):

```powershell
uv run python scripts/evaluate_transcripts.py evaluation.jsonl `
  --revision (git rev-parse HEAD) `
  --output evaluation-report.json
```

Compare two runs over the exact same sample identifiers (for example, raw vs
conditioned local audio front ends or two model candidates):

```powershell
uv run python scripts/evaluate_transcripts.py baseline.jsonl `
  --compare candidate.jsonl `
  --revision (git rev-parse HEAD) `
  --output comparison-report.json
```

The evaluator does not invoke a model. Each backend runner records its reference
text, hypothesis, audio duration, and measured processing time in JSON Lines:

```json
{"id":"meeting-001","reference":"the expected words","hypothesis":"the transcribed words","audio_seconds":12.4,"processing_seconds":2.1,"metadata":{"backend":"faster-whisper","model":"large-v3","language":"en","audio_frontend":"pyav:decode-mono-16k:filter=none"}}
```

Required fields:

- `id`: stable sample identifier
- `reference`: human-verified reference transcript
- `hypothesis`: Scribe output
- `audio_seconds`: source duration, greater than zero
- `processing_seconds`: measured end-to-end processing time, zero or greater
- `metadata`: optional string-to-string map for backend, model, device, language,
  audio front end (`audio_frontend`), corpus split, and other experimental controls

## Metrics

- **WER** is word-level Levenshtein distance divided by reference words, with
  exact substitution, deletion, and insertion (`word_edits`) counts per sample
  and in total.
- **CER** is character-level Levenshtein distance over base-plus-combining-marks
  grapheme units (whitespace excluded) divided by reference character units,
  with exact `char_edits` (S/D/I) counts per sample and in total.
- **Primary metric by script**: samples whose `metadata.language` primary subtag
  is an unspaced script (`zh`, `ja`, `th`, `lo`, `km`, `my`) report
  `primary_metric: "cer"`; spaced scripts report `"wer"`. `by_language`
  aggregates WER, CER, and S/D/I per language tag.
- **Edit tie-break order**: equal distance alignments deterministically prefer
  `equal < substitution < deletion < insertion`.
- **Corpus aggregation**: corpus WER and CER are micro-averaged, so long and
  short samples contribute by reference unit count rather than receiving equal
  weight.
- **Confidence intervals**: corpus WER and CER include 95 percent percentile
  bootstrap intervals over samples (default 2000 resamples, fixed `--seed 2026`
  recorded in the report). `exact_match_rate` includes a closed-form 95 percent
  Wilson score interval. Paired `--compare` reports `candidate - baseline` WER
  and CER differences with paired bootstrap 95 percent intervals and refuses
  manifests whose sample ID sets differ.
- **RTF** is total processing seconds divided by total audio seconds. Values
  below one are faster than real time.

## Normalization policy

Default normalization carries the versioned identity `scribe.norm/v3`:

- Unicode `NFKC` normalization and case folding.
- Combining marks (`M*`) stay attached to their base characters.
- A sign belongs to a number only when no letter, digit, or mark precedes it, so
  `covid-19` and `covid 19` score the same. Version 2 read that hyphen as a
  minus sign; do not compare v2 and v3 scores.
- Punctuation and symbols split tokens except inside numbers (preserving
  attached signs, currency symbols, percent markers, decimal/thousands
  separators, and times such as `$3.50`, `-3.5%`, `1,200`, and `10:30`) and
  internal contraction apostrophes (`don't`, `it's`).

`--case-sensitive` and `--keep-punctuation` produce explicit variant identities
(`scribe.norm/v3;case=sensitive`, `scribe.norm/v3;punct=keep`). A sample with an
empty reference has no finite per-sample WER or CER, while its insertion errors
still contribute to a corpus that contains reference units.

## Quiet gaps

Ten invented words in one pause and one invented word in each of ten pauses
add the same ten insertions to corpus WER. The second case can send a reviewer
to ten different places. Use `--quiet-gaps` alongside the ordinary report to
count affected intervals.

Mark each human-verified non-speech interval as its own JSONL row. Give the
recording a stable pseudonymous ID, use non-overlapping intervals and exclude
uncertain boundaries. Keep soft speech in the ordinary evaluation.

```json
{"id":"gap-1","reference":"","hypothesis":"yes","audio_seconds":6,"processing_seconds":0,"metadata":{"quiet_gap":"true","recording_id":"call-1"}}
```

```sh
uv run python scripts/evaluate_transcripts.py baseline.jsonl --quiet-gaps --compare candidate.jsonl --output gaps.json
```

Omit `--compare` for one run. Only the literal string `"true"` selects a gap.
An absent marker or `"false"` leaves a row out. Other marker values, nonempty
gap references, duplicate sample IDs and missing recording IDs are errors.
A pair needs the same selected IDs, durations and recording assignments.

The `scribe.evaluation.quiet-gaps/v1` report counts a gap once if its
hypothesis has any normalized words. It reports total inserted words, the
highest count in one gap and insertions per quiet minute. Word counts follow
the selected normalization and can undercount unspaced languages. Compare
within a language and inspect CER separately. No selected gaps gives null
rates. The fraction delta is candidate minus baseline. A negative value
means fewer affected gaps. A paired 95% bootstrap interval resamples whole
recordings and is omitted as null below two recordings. Few recordings can
give unstable intervals.

The output includes manifest hashes in argument order, without transcript
text, paths or sample and recording IDs. Treat hashes as linkable. This
offline report never classifies audio, changes transcripts or estimates
the duration of an invented phrase from word count.

## Audio front-end provenance and A/B protocol

Every Scribe transcript records its `audio_frontend` provenance string in
structured metadata (for example `pyav:decode-mono-16k:filter=dynaudnorm` for `max`,
`ffmpeg:pcm_s16le-mono-16k:filter=loudnorm+acompressor+alimiter` for conditioned
non-`max` local profiles). With `SCRIBE_AUDIO_FRONTEND=raw` the filter is `none`
in every local profile. Container extensions (`.wav`, `.m4a`,
`.mp3`, etc.) follow the same front-end path within each profile.

Before changing a default conditioning chain, hold the
model, decoding options, and corpus clips fixed, run one manifest with
`SCRIBE_AUDIO_FRONTEND=conditioned` and one with `SCRIBE_AUDIO_FRONTEND=raw`,
record `metadata.audio_frontend` on every row, and compare both runs with
`scripts/evaluate_transcripts.py baseline.jsonl --compare candidate.jsonl`.

## Evidence required for published claims

A credible benchmark record includes:

1. Corpus name, license, version, split, and manifest SHA-256.
2. Scribe commit, backend, model, `audio_frontend`, quantization, language, and
   decoding options.
3. Operating system, CPU, GPU, driver, Python, and dependency versions.
4. Whether model download and warm-up time are included.
5. At least three timed repetitions for performance claims, with raw results.
6. WER/CER by language (with S/D/I and 95 percent intervals) for transcription
   and a separate diarization metric such as DER when speaker attribution is
   evaluated.
7. Failure counts and excluded samples. Exclusions must be explained rather
   than silently removed.

The generated `scribe.evaluation/v2` report records the manifest hash, source
revision, environment, versioned normalization identity, aggregate metrics,
intervals, per-language slices, and every per-sample result. The repository
intentionally publishes no numeric accuracy or speed claim until the
corresponding corpus and report are available.

## Acoustic review evidence

The `max` profile adds comparison evidence, not a reference transcript. Evaluate
primary and secondary WER/CER separately against frozen licensed references.
Record language-window coverage, switches, names/numbers/negation, source-time
alignment, silence/gap behavior, related-checkpoint agreement errors, false
review alarms and reference-error review recall. Report both flagged and missed
errors; timestamp bucket overlap alone does not demonstrate acoustic detection.
Preserve raw primary output before glossary normalization. Synthetic joins test
boundary plumbing and cannot represent natural code-switching or meeting speech.

Use exact cached checkpoint paths, offline model flags and socket/DNS guards for
local-only evaluations. Record model hashes, original audio hashes, source tree,
actual precision, separate model loads/unloads, measured time and memory sampling
method. Tiny read-speech smoke tests cannot establish default superiority,
independent-checkpoint correctness, platform performance or an accuracy rate.
See [acoustic review limits](ACOUSTIC_REVIEW.md).
