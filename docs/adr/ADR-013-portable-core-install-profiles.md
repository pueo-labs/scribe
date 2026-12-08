# ADR-013: Portable Core Install Profiles and Capability Discovery for 3.0.0

- Status: Proposed (gated on 2.15.4 operational proof and 2.16.0 desktop validation)
- Date: 2026-12-07
- Deciders: Scribe maintainers
- Related: [ADR-001](ADR-001-python-312-baseline.md), [ADR-006](ADR-006-hardware-adaptive-backends.md), [ADR-009](ADR-009-dependency-preference-policy.md), [ROADMAP.md](../../ROADMAP.md)

## Context

In the 2.x release line, `scribe`'s base installation includes PyTorch,
`faster-whisper`, CTranslate2, ONNX Runtime, PyAV, OpenAI, and `obsws-python`.
That keeps every 2.x installation local-first out of the box, at the cost of a
1.2 GB+ CPU or 5.7 GB+ CUDA environment even for users who only run archive
search (`scribe query`), vocabulary management (`scribe vocab`), diagnostic
inspection, or explicit cloud/Ollama workflows.

`ROADMAP.md` gates separating the portable core from heavy local-ML stacks on
version `3.0.0` because changing default dependencies and install commands is a
breaking contract change. Before modifying `pyproject.toml` dependency metadata,
the project requires:

1. Measured command-by-command import inventories across platforms.
2. Named install profiles with clear ownership and zero silent cloud fallback.
3. Deterministic capability discovery and actionable missing-extra errors.

## Measured Runtime Import Inventory

Fresh subprocess probes confirmed which heavy packages load per command:

- **Linux x86-64 (Python 3.12, commit `33be75a4`, 2.13.3 candidate)** and
  **Windows 11 AMD64 (Python 3.14.7, commit `a50d9742`, 2.15.1 release)**:
  - `--version`, `--help`, `version --json`, `vocab`, `query` (empty archive),
    `update --help`, `shortcut --help`, `clean --help`, `rec --help`, and
    `transcribe --help` load **zero** heavy ML, audio-device, desktop-hook,
    OBS, or cloud SDK modules (`torch`, `torchaudio`, `faster_whisper`,
    `ctranslate2`, `onnxruntime`, `sounddevice`, `pynput`, `pystray`, `openai`,
    `obsws_python`, `docx`, `PIL`, `yt_dlp`, `transformers`, `librosa`,
    `pyannote`).
  - `scribe info` loads only `torch`, `faster_whisper`, and `ctranslate2` for
    local accelerator/backend probing.
  - `scribe doctor` loads `torch`, `faster_whisper`, `ctranslate2`, `openai`,
    and `yt_dlp` for local diagnostics and installed-package checks.

`tests/unit/test_cli_import_boundaries.py` enforces this lightweight boundary in
CI so future changes cannot accidentally regress startup imports.

## Proposed 3.0.0 Install Profiles

| Profile | Install spec | Intended workflows | Heavy dependencies included |
|---|---|---|---|
| Portable core | `scribe` | `--version`, `version`, `update`, `init`, `query`, `vocab`, `info`, `doctor`, `support-bundle`, `clean`, `notes` (Ollama), explicit `--method openrouter` | None of Torch, CTranslate2, ONNX Runtime, desktop hooks, or audio devices |
| Local Whisper (default local-first profile) | `scribe[local]` | Local file/URL/batch/music transcription and acoustic review on CPU or CUDA (`--torch-backend auto`) | `faster-whisper`, `av`, `torch`, `python-docx`, `yt-dlp` |
| Apple Silicon MLX | `scribe[mlx]` | Local transcription on Apple Silicon Metal | `mlx-whisper` |
| Portable whisper.cpp | `scribe[whispercpp]` | Local transcription via Metal/Vulkan/ROCm/CPU | `pywhispercpp` |
| OBS recording | `scribe[record]` | `scribe rec` and `scribe record` WebSocket control | `obsws-python` |
| Resident voice / tray | `scribe[voice]`, `scribe[tray]`, `scribe[kokoro]` | Dictation, read-aloud, tray utility | `sounddevice`, `pynput`, `pyperclip`, `pyttsx3`, `pystray`, `Pillow`, `kokoro-onnx` |
| Local speaker labels | `scribe[diarize-nemotron]`, `scribe[diarize]`, `scribe[diarize-mlx]` | Optional speaker diarization | `transformers`+`librosa`, `pyannote.audio`, or `mlx-audio` |
| Cloud SDK providers | `scribe[providers]` | Explicit OpenAI, Anthropic, and Gemini SDK features | `openai`, `anthropic`, `google-genai` |
| Full workstation bundle | `scribe[all]` (or documented `scribe[local,record]`) | Single-command 2.x-equivalent workstation install | Union of portable core + `local` + `record` |

## Capability Discovery and Fail-Closed Rules

1. **No silent cloud fallback**: Missing `scribe[local]` on `--method auto` or
   `--method local` must fail cleanly with exit code 1 and print the exact
   `uv tool install` command for `scribe[local]` (plus `--torch-backend auto`).
   It must never fall back to OpenAI or OpenRouter.
2. **Deterministic probe layer**: `scribe info` and `scribe doctor` must use
   `importlib.util.find_spec` / bounded capability checks so missing optional
   profiles report `not installed (install scribe[<extra>])` instead of crashing
   or raising `ImportError`.
3. **Preserve 2.x user state**: Existing `config.toml`, XDG directories,
   glossaries, recordings, and `scribe.transcript/v1` / session summaries must
   remain readable without destructive migration, and rolling back to `v2.x` via
   `scribe update --to v2.15.x` must preserve all user data.
4. **Python interpreter floor**: Python 3.15 support remains gated on upstream
   `onnxruntime` `cp315` wheel availability and a green full-matrix CI run
   ([issue #76](https://github.com/pueo-labs/scribe/issues/76)).

## Consequences

- **Positive**: Users running archive search, Ollama notes, or explicit
  OpenRouter transcription gain a small, fast install while local-first
  workstation users get an explicit, predictable install contract.
- **Negative**: 2.x users upgrading to 3.0.0 must select `scribe[local]` (or
  `scribe[local,record]`) when they want local Whisper and OBS WebSocket control;
  `scribe update` and the 3.0.0 migration guide must make this explicit before
  upgrading across the major version boundary.
- **No 2.x contract change**: This ADR records the design and verified import
  boundaries only; `pyproject.toml` dependencies remain unchanged throughout the
  2.x release line until `2.15.4` and `2.16.0` exit criteria are satisfied.
