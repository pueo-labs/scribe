# Scribe

[![CI](https://github.com/pueo-labs/scribe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pueo-labs/scribe/actions/workflows/ci.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11 through 3.14](https://img.shields.io/badge/python-3.11%20through%203.14-blue.svg)](https://www.python.org/downloads/)

Local-first speech transcription, meeting notes, and defensive OBS recording for
Windows, macOS, and Linux.

Scribe runs transcription on your machine by default. It works on CPU, uses
compatible NVIDIA hardware automatically, and offers optional Apple Silicon, AMD,
and Intel backends. Cloud transcription and AI-generated extras are explicit
opt-ins.

## Quick start

Requirements: Python 3.11 through 3.14 (3.14 is default; 3.15 awaits ONNX
Runtime `cp315` wheels), [uv](https://docs.astral.sh/uv/), and FFmpeg. OBS
Studio is needed only for `scribe rec`. Scribe is installed from GitHub and is
not published on PyPI.

```bash
uv tool install --torch-backend auto --python 3.14 git+https://github.com/pueo-labs/scribe.git@v2.16.0
uv tool update-shell

scribe init
scribe doctor
scribe meeting.mp4 --quality accurate   # one-pass full large-v3
```

Default `max` quality (`scribe meeting.mp4`) runs full `large-v3` plus a required
secondary local acoustic review pass; cache the verifier once (see
[acoustic review](docs/ACOUSTIC_REVIEW.md)) or pass `--quality accurate` for an
immediate one-pass run.

Check for or install newer releases later (preserving extras recorded by `uv`):

```bash
scribe update --check
scribe update
```

`--torch-backend auto` selects CPU or matching CUDA PyTorch builds
automatically. Allow disk space for the tool environment and model weights on
first use. Optional extras (such as `mlx`, `whispercpp`, `diarize-nemotron`,
`diarize`, `diarize-mlx`, `tray`, `voice`, `kokoro`, and `providers`) and
Omarchy Linux installation (`bash packaging/linux/omarchy/install.sh`) are
covered in the [deployment guide](docs/DEPLOYMENT.md).

![Scribe CLI command overview](docs/assets/cli-help-preview.png)

## What Scribe does

- **Local-first transcription**: Transcribes local audio, video, URLs, batches,
  and music into TXT, JSON, DOCX, Markdown, VTT, and SRT.
- **Accuracy-first `max` default**: Uses full Whisper large-v3, automatic
  language detection, and a separate cached local acoustic review pass that
  flags disagreements and uncertainty for listening without silently downgrading
  models or falling back to paid APIs.
- **Defensive OBS recording**: Verifies that OBS output is advancing, or that a
  fresh file is growing on the emergency path. It never adopts or stops an existing
  recording, keeps every audio track, and preserves partial media on interruption.
- **Explicit cloud opt-ins**: Supports `--method openai` and
  `--method openrouter` (with a $5 per-file reported-cost guard and `--max-spend`
  override). Neither is selected by `auto`.
- **Optional speaker labels and notes**: Token-free local speaker labels
  (NVIDIA Nemotron on GPU or CPU), opt-in best-guess speaker names, glossary
  correction, and opt-in transcript notes (local Ollama by default).
- **Optional resident voice and archive search**: Global dictation, read-aloud,
  and structured transcript search via `scribe query`.

## Common workflows

```bash
scribe meeting.mp4
scribe url https://example.com/podcast.mp3
scribe batch *.mp4 -o ./archive --format json,md
scribe meeting.mp4 --quality accurate           # full large-v3, one pass
scribe meeting.mp4 --notes                      # opt-in local Ollama notes
scribe rec --check && scribe rec "Team Meeting"
scribe query "budget approval" --since 2026-01-01
```

![Scribe recording settings in a terminal](docs/assets/cli-recording-preview.png)

Outputs and unique session summaries (`success`, `partial`, `failed`, or
`instrumental`) are written to the folder chosen in `scribe init` (overridable
with `SCRIBE_OUTPUT_FOLDER` or `-o PATH`). Incomplete runs exit nonzero without
discarding usable artifacts, and disposable conversions live in an owned
temporary workspace. See the [CLI guide](docs/CLI.md) and
[storage guide](docs/STORAGE.md) for all flags, exit codes, and XDG paths.

## Core guarantees

- **Local and explicit by default**: `scribe FILE`, `--method auto`, and
  `--method local` stay offline with no API key required. `SCRIBE_LOCAL_ONLY=1`
  enforces a strict cloud guard, and Scribe defaults `ORT_DISABLE_TELEMETRY=1`
  before importing inference libraries, including in the suggested cache setup
  command. This opts out of [ONNX Runtime 1DS telemetry](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md)
  and its persistent identifier on supported builds. An explicit setting wins.
  This cannot change a runtime initialized before Scribe or the legacy Windows
  tracing backend. `scribe doctor` is offline; `scribe doctor --live`
  is the explicit connectivity check. See
  [acoustic review limits](docs/ACOUSTIC_REVIEW.md) and
  [cloud transcription](docs/CLOUD_TRANSCRIPTION.md).
- **Recording that fails safe**: Run `scribe rec --check` before important
  meetings. Normal and emergency OBS paths require positive capture proof, never
  take over another recording, and preserve detected media on unexpected stop.
  See the [recording guide](docs/RECORDING.md).
- **Optional resident voice**: Run `scribe tray --setup`, `scribe tray --check`,
  and `scribe tray`. The Python tray is live-validated on Windows; macOS, Linux,
  and the Omarchy compositor path (`scribe voice`) remain experimental until
  their hardware records are complete. See the
  [resident voice guide](docs/VOICE.md) and
  [Omarchy deployment](docs/DEPLOYMENT.md#omarchy).
- **Redacted diagnostics and reproducible evaluation**: `scribe support-bundle`
  creates a bounded, redacted bundle for review before sharing. Accuracy claims
  use the versioned `scribe.evaluation/v2` scorer (WER, CER, S/D/I, bootstrap
  intervals, and paired comparisons); see [EVALUATION.md](docs/EVALUATION.md).

## Documentation

| Guide | Covers |
|---|---|
| [CLI guide](docs/CLI.md) | Commands, flags, speaker labels, notes, exit codes, and session evidence |
| [Deployment guide](docs/DEPLOYMENT.md) | Install options, GPU/CPU backends, Omarchy setup, upgrades, and removal |
| [Recording guide](docs/RECORDING.md) | OBS setup, normal/emergency control paths, monitoring, and recovery |
| [Acoustic review](docs/ACOUSTIC_REVIEW.md) | `max` profile, verifier cache setup, language windows, and limits |
| [Cloud transcription](docs/CLOUD_TRANSCRIPTION.md) | OpenAI and OpenRouter setup, data sharing, spend guards, and partial output |
| [Resident voice](docs/VOICE.md) | Tray setup, hotkeys, permissions, single-instance ownership, and fallbacks |
| [Performance tuning](docs/PERFORMANCE_TUNING.md) | Model profiles, backends, memory planning, and audio front ends |
| [Evaluation](docs/EVALUATION.md) | Reproducible WER/CER, S/D/I, confidence intervals, and paired A/B protocol |
| [Storage and paths](docs/STORAGE.md) | Config precedence, XDG directories, legacy compatibility, and logs |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Symptom-specific recovery steps |
| [Architecture](docs/ARCHITECTURE.md) & [Development](docs/DEVELOPMENT.md) | Internal layout, verification commands, and [release process](docs/RELEASE_PROCESS.md) |

Full index: [docs/README.md](docs/README.md). Planned work and release history:
[ROADMAP.md](ROADMAP.md) and [CHANGELOG.md](CHANGELOG.md).

## Project status

Version 2.16.0 is the current GitHub release. Linux compositor voice is
experimental; live desktop, OBS, and authorized provider records are tracked in
[issue #80](https://github.com/pueo-labs/scribe/issues/80), and Python 3.15
wheel readiness is tracked in
[issue #76](https://github.com/pueo-labs/scribe/issues/76). CI enforces Ruff,
strict mypy, an 85 percent combined statement-and-branch coverage floor,
dependency and release-artifact audits, and native source checks.

## Responsible use, security, and license

Use Scribe only for lawful, authorized recording and processing, and obtain
every consent required by law, policy, and context. Review
[Responsible Use](docs/RESPONSIBLE_USE.md) and the
[security policy](SECURITY.md).

Copyright 2026 Nick Seal. Licensed under the
[Apache License 2.0](LICENSE). Dependencies, models, and external executables
retain their own licenses; see
[licensing and redistribution](docs/DEPLOYMENT.md#licensing-and-redistribution).
Contributions are welcome via [CONTRIBUTING.md](CONTRIBUTING.md).
