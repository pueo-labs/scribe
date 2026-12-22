# Architecture

Scribe is a local-first Python CLI for authorized recording, transcription, and
optional transcript-derived artifacts. Go and Rust components support bounded
native experiments, but the Python package remains the product entry point.

## System boundary

```text
User or automation
       |
       v
Typer CLI and consent checks
       |
       +--> recording and media input
       |
       +--> transcription orchestrator
       |       +--> faster-whisper on CPU or supported GPU
       |       +--> MLX on supported Apple Silicon installs
       |       +--> whisper.cpp when configured
       |       +--> OpenAI only when explicitly selected
       |       +--> OpenRouter only when explicitly selected
       |
       +--> local artifact writers
       |
       +--> optional provider features
               +--> notes or jokes through a selected text provider
               +--> meme concept and image providers
```

The default `auto` transcription path is local-first. A local failure remains a
local failure; it does not become an unannounced paid upload. Cloud-backed notes,
jokes, memes, health checks, and cloud transcription are separate opt-in data
boundaries.

## Main components

### CLI layer

`src/scribe/cli/main.py` owns Typer command registration, argument parsing, and
thin delegation. Typed command and workflow services live in `src/scribe/cli/`:

- `transcribe_cmd.py` coordinates `scribe transcribe`, `scribe url`, and
  `scribe batch` audio preparation, artifact pipelines, and failure cleanup.
- `record_cmd.py` coordinates `scribe record` / `scribe rec` and OBS preflight.
- `music_cmd.py` implements `scribe music` vocal separation, hallucination
  filtering, and instrumental handling.
- `extras_cmd.py` implements `scribe joke`, `scribe meme`, `scribe notes`,
  `scribe compare`, and `scribe vocab`.
- `artifacts.py` and `audio_workspace.py` own atomic transcript placement,
  structured output exports, session failure persistence, and temporary file
  cleanup.
- `consent.py` enforces the recording acknowledgement.
- `errors.py` converts expected failures into consistent CLI output.
- `media.py`, `system.py`, and `update.py` implement media cleaning,
  diagnostics, version reporting, and `scribe update`.
- `voice.py` and `voice_session.py` bridge the CLI to the resident voice
  service.
- `init.py`, `shortcut.py`, and `query.py` handle focused workflows.

### Recording and input

`src/scribe/core/recorder.py` coordinates OBS-based recording behind typed
boundaries:

- `recording_policy.py` defines the session state machine, duration caps, and
  fallback/recovery rules.
- `obs_lifecycle.py` handles cross-platform OBS process probes, crash-sentinel
  cleanup, launch arguments, port checks, and terminal stop listeners.
- `obs_websocket.py` handles read-only OBS preflight, WebSocket discovery,
  reconnection, record-directory setup, and advancing-counter startup proof.
- `obs_monitor.py` handles live recording status rendering, stall warnings,
  duration-limit auto-stop, deadman timers, and safe stop requests.
- `recording_media.py` handles media discovery, growing-file verification,
  stability waits, bounded MKV remuxing, and cross-device file placement.

URL ingestion is isolated in `downloader.py`. Media conversion and validation
occur before transcription when required by the active audio front end. The first
interactive recording asks once for consent. A run without a terminal prints a
reminder and proceeds, and `SCRIBE_ASSUME_CONSENT=1` skips both. The recorder treats
OBS control state as necessary but not sufficient. Normal startup requires
advancing OBS output counters and warns when the media file is not visible yet.
Emergency startup requires a fresh growing media file. A stop that OBS never
acknowledged keeps the file and reports the session as incomplete. Recovery never stops an existing recording, and finalization never
moves a file that is still growing.

### Transcription

`src/scribe/core/transcriber.py` selects the method and coordinates artifacts.
The default `max` file profile runs bounded primary transcription plus a required
local secondary acoustic review pass (`core/review_engine.py`,
`core/transcription_review.py`, `core/language_evidence.py`, and
`cli/transcription_review.py`) that surfaces uncertainty and disagreements without
silently downloading checkpoints or falling back to cloud APIs.
`core/track_separation.py` decides whether the audio tracks of a recording hold
different voices. If they do, each track gets its own primary and secondary pass, and
the segments are merged by time with the track name as the speaker. If one track
leaks into another, the tracks are mixed instead.
The local backend registry in `src/scribe/core/backends/` separates hardware
detection from faster-whisper, MLX, and whisper.cpp adapters. Experimental local
diarization is off by default and uses `core/diarization/` when explicitly enabled.
Nemotron requires its extra but no token; pyannote requires its extra and a
Hugging Face token. `diarizer.py` preserves the legacy interface.

OpenAI transcription is implemented in `openai_api.py`. Large files can use
bounded client-side chunking with temporary local preparation. Confirmed chunks
are preserved in an explicitly incomplete `.partial.txt` artifact naming missing
time ranges if a later chunk fails, and temporary files are cleaned unless
preservation was requested.

OpenRouter transcription is implemented in `openrouter_api.py` against the
provider's dedicated speech-to-text JSON contract. Streaming FFmpeg normalization
and bounded duration chunks prevent a long recording from becoming one in-memory
payload. Confirmed chunks are atomically preserved as an explicitly incomplete
artifact until every request succeeds. The backend refuses to publish a normal
transcript if any chunk is missing.

### Sessions and artifacts

`src/scribe/models/session.py` maintains per-run evidence and writes the session
summary atomically. Depending on the command and options, a successful run may
create:

- Source recording or downloaded media.
- Plain-text transcript and optional structured transcript data.
- DOCX transcript.
- Notes, joke text, or meme image when explicitly enabled.
- Session summary JSON and logs.

Partial outcomes remain explicit when the core transcript succeeds but a requested
derived artifact fails.

### Provider layer

`src/scribe/providers/factory.py` resolves providers with this precedence:

1. Explicit command or Python argument.
2. Feature-specific environment setting.
3. The [user config file](STORAGE.md) provider setting.
4. Built-in feature default.

Provider API keys are resolved only for the selected provider. Local-only mode
routes supported text features to Ollama and rejects cloud-only image generation.
Ordinary provider failures do not silently change the selected provider. Optional
health-check failover is a separate explicit configuration and is logged.
Provider catalogs and prices can change, so runtime code rather than documentation
is the source of truth for current model defaults.

### Resident voice

`src/scribe/voice/` implements single-instance control, local dictation, local
read-aloud, startup integration, the tray surface, and the experimental Omarchy
compositor voice control plane (`control.py`, `omarchy.py`, `overlay.py`,
`status_projection.py`, `wayland_paste.py`). Windows is the validated
resident path. macOS and Linux remain experimental pending the live validation
matrix in
[VOICE_TRAY_MAC_LINUX_VALIDATION.md](features/VOICE_TRAY_MAC_LINUX_VALIDATION.md).

The Go tray under `cmd/scribe-tray/` and Rust audio crate under
`crates/scribe-audio-core/` are bounded prototypes and source-checked CI
components. They are not bundled into the Python wheel.

## State and configuration

Configuration sources are applied in documented precedence order by the config
models and the [user config file](STORAGE.md). Secrets belong in environment variables or a
local untracked `.env`, never in committed configuration.

Persistent state is limited to user-selected outputs and Scribe's local config,
logs, vocabulary files, performance history, and resident-service state. Support
bundles redact known secret and local-identity patterns, but users must inspect a
bundle before sharing it.

## Reliability and security properties

- Interactive recording asks once for an acknowledgement of consent.
- Recording startup requires positive output progress, not only a control-state flag.
- Existing and still-growing OBS recordings are never stopped or moved by recovery.
- Local transcription does not silently fail over to cloud transcription.
- Provider features are opt-in and identify their cloud data boundary.
- Artifact writes that represent run state use atomic replacement where needed.
- Resource and duration limits constrain media ingestion and recording.
- Network calls use bounded timeouts and retry policy.
- Logs and support bundles avoid raw secret output by design.
- CI pins third-party actions, scans the full Git history for secrets, and audits
  Python and Rust dependencies and built artifacts. Go is audited in the nightly,
  tag, and labeled runs.

See [SECURITY.md](../SECURITY.md),
[RESPONSIBLE_USE.md](RESPONSIBLE_USE.md), and the accepted decisions in
[adr/](adr/).

## Testing architecture

Tests are organized by contract rather than by a mirrored source tree:

- `tests/unit/` covers deterministic behavior, error paths, CLI contracts, and
  platform simulations.
- Marked tests cover GPU, FFmpeg, external providers, slow paths, and end-to-end
  behavior when prerequisites are available.
- Repository hygiene tests validate documentation links, dependency policy,
  native boundaries, coverage configuration, and packaging constraints.

CI enforces Ruff, strict mypy, an 85 percent combined statement-and-branch
coverage floor, dependency audits, native source checks, and package build checks.

## Known constraints

- A fresh real install and local transcription have not yet been recorded on all
  three claimed desktop operating systems.
- Resident voice has not completed its live macOS and Linux matrix.
- The base dependency set is heavier than the long-term portable target because
  PyTorch-backed transcription remains in the core install (see proposed
  [ADR-013](adr/ADR-013-portable-core-install-profiles.md) for the 3.0.0 profile
  split).
- Native binary distribution needs signing and provenance before release.

These constraints are prioritized in [ROADMAP.md](../ROADMAP.md).

Version baseline: Scribe 2.17.0.
