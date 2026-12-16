# Scribe Roadmap

Scribe favors recording integrity, privacy, truthful outcomes, and maintainability
over feature count. [CHANGELOG.md](CHANGELOG.md) records shipped changes. This
roadmap records only unfinished work and the evidence required to ship it.

## Current position

Version 2.15.5 is the current GitHub release. The source repository is public.
The supported package remains the versioned GitHub wheel and
source distribution. Scribe is not published on PyPI, and no native executable is
an official release artifact.

The current product contract includes:

- Local-first transcription with explicit OpenAI and OpenRouter opt-ins.
- Full-model `max` file default with cached local acoustic review, explicit
  one-pass `accurate`, and uncertainty/source-retention evidence.
- Defensive OBS recording that requires positive startup evidence and preserves
  detected media on incomplete or failed sessions.
- Structured transcript and session evidence with `success`, `partial`, `failed`,
  and `instrumental` outcomes.
- Optional local speaker labels (token-free Nemotron by default) and opt-in
  best-guess speaker names from a local or explicitly chosen cloud model.
- Optional transcript notes default to local Ollama, preserve explicit provider
  choices, and require source review. Notes open with a short recap and key
  details. Decisions, next steps and open questions appear when supported. Broader note-quality claims need measured
  evidence across transcript genres and local models.
- Live-validated Windows resident voice.
- Experimental macOS and Linux resident voice pending hardware evidence.
- Omarchy (Arch, Hyprland, Quickshell, and PipeWire) is the Linux desktop
  reference. The distro Python is 3.14 and is a supported interpreter. Hardware
  proof of the Omarchy voice path is still outstanding.
- Experimental Omarchy compositor voice (`scribe voice`) reuses that resident
  owner. A GitHub release does not validate microphone selection, focus changes,
  correct-target insertion, cancellation, device loss, or recovery.
- Python 3.11 through 3.14. Python 3.14 is the default runtime. Python 3.15
  requires compatible ONNX Runtime wheels. Torch and CTranslate2 already
  publish cp315 wheels. See
  [ADR-001](docs/adr/ADR-001-python-312-baseline.md).

## Planning rules

Version labels define dependency order, not calendar commitments. The roadmap
does not use delivery dates or effort-duration estimates. A version ships when
its exit criteria pass on the exact candidate commit.

- Patch releases preserve the current product contract and may contain
  reliability fixes, security fixes, documentation corrections, and evidence.
- Minor releases may add backward-compatible behavior after the preceding
  reliability gate is complete.
- Major releases may change installation, dependency, or compatibility
  contracts and must include migration guidance.
- An urgent data-loss, security, or release-blocking fix may become the next patch
  without waiting for a planned minor release.
- If scope, order, or a target version changes, update this roadmap and the
  `Unreleased` changelog before merging the changed implementation.

The detailed version-sync and release workflow is in
[RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md).

## Version sequence

| Version | State | Purpose | Depends on |
|---|---|---|---|
| 2.9.1 | Released | Windows recording hardening and optional OpenRouter transcription | None |
| 2.9.2 | Released | Add the per-run OpenRouter spend control, correct explicit output routing, and establish the versioned release plan | 2.9.1 |
| 2.9.3 | Released | Keep redirected Windows subcommand help ASCII-only and preserve complete option names | 2.9.2 |
| 2.10.0 | Released | Local speaker labels and names, faster GPU transcription, and transcript quality fixes | 2.9.3 |
| 2.11.0 | Released | Experimental Omarchy compositor voice, install and removal packaging, and Linux OBS launch fixes | 2.10.0 |
| 2.12.0 | Released | Accuracy-first multilingual file transcription, security updates, and recording, install, storage, and cleanup fixes | 2.11.0 |
| 2.13.0 | Released | Terminal interface, notes honesty and opt-in source references, current Gemini pins, Python 3.11-3.14, and the aiohttp audit fix | 2.12.0 |
| 2.13.1 | Released | Close the filelock, virtualenv, and setuptools advisories and require Pillow 13 in package metadata | 2.13.0 |
| 2.13.2 | Released | Close the msgpack and pyasn1 advisories, move OpenAI defaults off announced shutdowns, and add the optional content-free Omarchy status projection | 2.13.1 |
| 2.13.3 | Released | Restore audited CI, refresh dependencies and fix provider isolation and diagnostics | 2.13.2 |
| 2.13.4 | Released | Keep local subtitle and word timestamps within the source audio | 2.13.3 |
| 2.13.5 | Released | Preserve transcripts during notes generation, align source references and report partial exports | 2.13.4 |
| 2.14.0 | Released | Add `scribe update` and expanded `scribe version`, resolve `filelock` advisories, fix first-run verifier/format/notes/init polish, enable daily dependency updates, adopt `AGENTS.md` baseline, and extract CLI artifact boundaries | 2.13.5 |
| 2.14.1 | Released | Fix `scribe update` non-`uv tool` exit code, OpenAI partial chunk preservation and balanced chunk planning, Rust `f64` dBFS accumulation, Unicode combining-mark and edge-tolerant acoustic review, non-tautological music gate with major/minor key detection, and `stable_language` cleanup | 2.14.0 |
| 2.15.0 | Released | Upgrade evaluation to `scribe.evaluation/v2` with CER, S/D/I, intervals, and `--compare`, unify audio front-end provenance and A/B mode, extract `recording_media.py` with fault-injection tests, ratchet coverage to 83 percent, and streamline README | 2.14.1 |
| 2.15.1 | Released | Extract remaining CLI (`music`, `extras`, `record`, `transcribe`/`url`/`batch`) and OBS recorder (`obs_lifecycle`, `obs_websocket`, `obs_monitor`) boundaries, fix expected exit handling, Windows parallel archive race, and batch OpenAI size guard, ratchet combined coverage to 85 percent, refresh locked dependencies, and align documentation | 2.15.0 |
| 2.15.2 | Released | Harden security boundaries (init prompts, PowerShell/desktop quoting, Ollama URLs/redirects, FFmpeg args/pipes, private logs/tokens, Rust audio bounds), fix core reliability/concurrency/DOCX/notes/voice bugs, polish CLI/voice UX and docs, add ADR-013, and expand mutation/fault coverage | 2.15.1 |
| 2.15.3 | Released | Harden downloader and Kokoro redirects, make tracker/meme writes atomic with UTF-8 encoding, add fail-fast cloud key checks in `url`/`batch`, align `info`/`health` key discovery, and fix `query` transcript counts | 2.15.2 |
| 2.15.4 | Released | Accept newer security floors, refresh locked dependencies, point the acoustic-review cache command at Scribe's interpreter, and keep uniquely covered short speaker turns | 2.15.3 |
| 2.15.5 | Released | Keep the recording OBS names when a newer file exists, and leave every file in place when the report is partial, ambiguous, or the wrong format | 2.15.4 |
| 2.15.6 | Next | Produce clean-machine and real OBS evidence and fix release-blocking findings | 2.15.5 |
| 2.16.0 | Planned | Validate desktop recording and resident voice on real hardware, including Omarchy | 2.15.6 evidence gate |
| 3.0.0 | Gated | Redesign dependency extras and interpreter support without weakening local workflows | 2.16.0 behavior contract and migration design |
| 3.1.0 | Conditional | Distribute signed native components only if measured evidence justifies them | 3.0.0 package contract and native decision gate |

2.10.0 shipped local speaker labels, speaker naming, and transcription quality
fixes ahead of the operational-proof patch at the maintainer's request. That proof
moved from 2.9.4 to 2.10.1 with unchanged scope and evidence requirements, and
later targets moved one minor version.

2.11.0 then shipped the experimental Omarchy compositor voice path, the
install and removal scripts, and the Linux OBS launch fixes before that proof
existed. The proof moved from 2.10.1 to 2.11.1 with the same evidence
requirements. The live desktop record, including Omarchy microphone selection,
focus changes, correct-target insertion, cancellation, device loss, and
recovery, moved to 2.12.0. Linux voice stays experimental. A green CI run and
this GitHub release are not that record.

At the maintainer's request, 2.12.0 releases the completed accuracy-first file
transcription, security, and reliability changes. Its new configurable acoustic
review is a backward-compatible capability, so this is a minor release. It does
not claim completion of the clean-machine, real OBS, or desktop hardware evidence.
The unchanged operational-proof scope moves to 2.12.1, desktop validation to
2.13.0, and maintainability to 2.14.0. Linux and macOS resident voice remain
experimental. No broader package or native binary distribution is introduced.

At the maintainer's request, 2.13.0 then ships the terminal interface, notes
comparison honesty, opt-in source-linked next steps, current Gemini model pins,
the Python 3.11 through 3.14 runtime, and the aiohttp advisory fix. Retired
Gemini ids fail with a named replacement. Evidence mode is off unless
`scribe notes --evidence` is passed. A matching quote is not a factual-quality
or acoustic-accuracy claim. This release does not claim the clean-machine, real
OBS, or desktop hardware record. That unchanged operational-proof scope moves
from 2.12.1 to 2.13.1, desktop validation to 2.14.0, and maintainability to
2.15.0.

2.13.1 then shipped ahead of that proof because scheduled CI was red. The
October 24 audit named filelock 3.32.0, virtualenv 21.14.5, and setuptools
83.0.0. The release locks filelock 4.2.4, virtualenv 21.14.13, and setuptools
84.2.1, and it requires Pillow 13.0.0 in package metadata. Pillow 13.0.0 was
already the locked wheel. The partial-exit log fix and the Gemini diagnostic
redaction ship in the same patch. The unchanged operational-proof scope moved
from 2.13.1 to 2.13.2.

2.13.2 then shipped ahead of that proof because scheduled CI was red again.
The October 28 audit named msgpack 1.2.1, CVE-2026-114613, fixed in 1.2.3.
A later pass named pyasn1 0.6.4, fixed in 0.6.5. The release locks msgpack
1.2.4 and pyasn1 0.6.5, moves the OpenAI file default to `gpt-transcribe`,
and adds the optional content-free status projection from issue #66. The
projection does not claim a live microphone, focus, or recovery record.
That claim stays with the 2.14.0 desktop record. The unchanged
operational-proof scope moved from 2.13.2 to 2.13.3. Desktop validation
stays 2.14.0 and depends on 2.13.3.

Version numbers after 2.14.0 are planning targets. SemVer impact discovered during
implementation can change a target, but the reason and replacement target must be
recorded here before release preparation.

The 2.13.3 maintenance patch addresses the failed dependency audit and CI,
provider isolation and diagnostic accuracy. The operational proof moves to
2.13.4. [Issue #80](https://github.com/pueo-labs/scribe/issues/80) tracks the
candidate-specific desktop and provider evidence for that gate and 2.14.0.

The 2.13.4 patch corrects a timing defect found while gathering offline
evidence for issue #80. A 4.643-second synthetic clip produced a subtitle ending
at 5.000 seconds. The remaining operational proof moves to 2.13.5, followed by
the existing desktop validation gate.

The 2.13.5 patch fixes archive search, source preservation, notes evidence and
partial export reporting.

The 2.14.0 minor release ships `scribe update` and expanded `scribe version`
output, resolves the 30 `filelock` 4.2.4 security advisories, refreshes Python,
Rust, Go, and CI dependencies with daily Dependabot automation, updates the
OpenAI chat default to `gpt-6.2-sol`, fixes first-run verifier cache
visibility, upfront `--format` validation, `scribe notes` retry unwrapping, and
non-TTY `scribe init` guidance, adopts the shared `AGENTS.md` baseline, and
extracts CLI artifact coordination into `src/scribe/cli/artifacts.py` with
deterministic fault-injection tests. It does not claim completion of the
clean-machine, real OBS, or desktop hardware records. The unchanged operational
proof moves from `2.13.6` to `2.14.1`, desktop validation moves to `2.15.0`,
and maintainability moves to `2.16.0`. Issue #80 tracks the outstanding
candidate-specific checks for the operational proof release.

The 2.14.1 reliability patch fixes `scribe update` exit status on non-`uv tool`
installs (#105), OpenAI chunked partial preservation (#106), balanced OpenAI
chunk planning, overlap deduplication, and Rust `f64`/`u64` dBFS accumulation
(#110), Unicode combining-mark preservation and 15-second edge reconciliation
in acoustic review (#108, #109), the falsifiable music gate and
Krumhansl-Schmuckler major/minor key estimation (#112), and `stable_language`
threshold clarity (#113), while unblocking daily Dependabot `uv` updates. The
unchanged operational proof moves from `2.14.1` to `2.14.2`.

The 2.15.0 minor release upgrades `scripts/evaluate_transcripts.py` and
`scribe.evaluation` to `scribe.evaluation/v2` with versioned `scribe.norm/v2`
normalization, base-plus-marks CER for unspaced scripts, exact S/D/I edit
counts, bootstrap and Wilson confidence intervals, and paired `--compare`
evaluation (#107), unifies local audio preparation across container extensions
with explicit `audio_frontend` provenance, skips unused FFmpeg pre-conversion
in `max`, and adds `SCRIBE_AUDIO_FRONTEND=raw|conditioned` (#111), extracts
OBS media discovery, stability, remux, and placement into
`src/scribe/core/recording_media.py` with deterministic fault-injection tests,
ratchets combined statement-and-branch coverage from 81 percent to 83 percent,
and streamlines `README.md`. It does not claim completion of the clean-machine,
real OBS, or desktop hardware records. The unchanged operational proof moves
from `2.14.2` to `2.15.1`, desktop validation moves to `2.16.0`, and remaining
maintainability work moves to `2.17.0`. Issue #80 tracks the outstanding
candidate-specific checks.

The 2.15.1 maintenance and reliability patch completes the planned
maintainability extraction waves ahead of live hardware proof: it splits
`music`, `extras`, `record`, and `transcribe`/`url`/`batch` command coordination
out of `src/scribe/cli/main.py` into typed modules (`music_cmd.py`,
`extras_cmd.py`, `record_cmd.py`, `transcribe_cmd.py`), splits OBS process
lifecycle, WebSocket discovery/startup proof, and live stop monitoring out of
`src/scribe/core/recorder.py` into `obs_lifecycle.py`, `obs_websocket.py`, and
`obs_monitor.py`, fixes expected `typer.Exit` handling, a Windows concurrent
archive path-resolution race, and the missing compressed MP3 size guard in
`scribe batch --method openai`, adds deterministic fault-injection tests across
CLI, OBS, providers, and voice status projection, ratchets enforced combined
statement-and-branch coverage from 83 percent to 85 percent (measured at 86.16
percent on CI), refreshes locked Python dependencies, and aligns architecture,
security, and contributor docs. It does not claim completion of the
clean-machine, real OBS, or desktop hardware records. The unchanged operational
proof moves from `2.15.1` to `2.15.2`, desktop validation stays `2.16.0`, and
the completed maintainability scope moves out of `2.17.0` into shipped `2.15.1`.
Issue #80 tracks the outstanding candidate-specific live hardware and provider
checks.

The 2.15.2 security, reliability, UX, and documentation patch lands multi-round
security hardening (init password prompt, PowerShell/desktop quoting, Ollama
URL/redirect/local-only validation, FFmpeg filtergraph/subprocess hardening,
private log/token/fallback permissions, and Rust audio-core header bounds),
core reliability fixes (`atomic_write` FD ownership, FFmpeg pipe/staging, OBS
WebSocket reconnects, OpenAI seek-on-retry and OpenRouter partial preservation,
audio sample-rate/silence/DOCX/notes/validation/voice fixes), CLI and voice
overlay UX polish, proposed ADR-013, mutation/fault test expansion (over 87.6
percent combined coverage), and README/docs alignment. It does not claim
completion of the clean-machine, real OBS, or desktop hardware records. The
unchanged operational proof moves from `2.15.2` to `2.15.3`, and desktop
validation stays `2.16.0`. Issue #80 tracks the outstanding candidate-specific
live hardware and provider checks.

The 2.15.3 security, reliability, and CLI quality-of-life patch hardens
downloader and Kokoro voice-model redirect handling, makes performance-tracker
and meme writes atomic with explicit UTF-8 encoding, adds fail-fast cloud API
key checks across `url` and `batch`, aligns `scribe info` and `scribe health`
key discovery with `.env` and `SCRIBE_*` variables, and excludes non-transcript
JSON files from `scribe query` empty-result counts. It does not claim
completion of the clean-machine, real OBS, or desktop hardware records. The
unchanged operational proof moves from `2.15.3` to `2.15.4`, and desktop
validation stays `2.16.0`. Issue #80 tracks the outstanding candidate-specific
live hardware and provider checks.

The 2.15.4 reliability patch keeps Python 3.11 on the compatible NumPy line,
accepts a dependency floor newer than the recorded security fix, raises the
locked openai, filelock, yt-dlp, transformers, hypothesis, and virtualenv
minimums, points the acoustic-review cache command at the interpreter that is
running Scribe, and keeps a uniquely covered short speaker turn. It does not
claim completion of the clean-machine, real OBS, or desktop hardware records.
The unchanged operational proof moves from `2.15.4` to `2.15.5`, and desktop
validation stays `2.16.0`. Issue #80 tracks the outstanding candidate-specific
live hardware and provider checks.

The 2.15.5 recording-safety patch keeps the file OBS names when a newer file is
in another folder. A partial report, more than one fresh file, or a file that
is not MP4 or MKV leaves every recording in place, and the selected file is
checked again before a move, remux, or delete. It does not claim completion of
the clean-machine, real OBS, or desktop hardware records. The unchanged
operational proof moves from `2.15.5` to `2.15.6`, and desktop validation stays
`2.16.0`. Issue #80 tracks the outstanding candidate-specific live hardware and
provider checks.

## Next release: 2.15.6 operational proof

### Objective

Prove that a new user can install Scribe, confirm readiness, record through real
OBS, preserve the media, and complete local or deliberately selected OpenRouter
transcription within the configured spend policy.

### Candidate evidence record

Use one row per attempt in [issue #80](https://github.com/pueo-labs/scribe/issues/80).
A skipped check records its blocker. Keep raw recordings and private logs off GitHub.

| Candidate SHA | OS and architecture | Python version and source | Install command or release digest | Backend and control path | Observed exit status | Artifact types, ownership and recovery | Result or blocker |
|---|---|---|---|---|---|---|---|

### Order of operations

1. Start the record above for the exact candidate.
2. Run a clean install on Windows, macOS, and Omarchy, followed by `scribe init`,
   `scribe doctor`, and `scribe rec --check`. On Omarchy, install `uv` first and
   pass `--python 3.14`. Confirm the preinstalled FFmpeg, yt-dlp, and
   `/usr/bin/obs` before treating a missing tool as a Scribe defect. Another
   Linux distribution may be recorded as well, and it does not replace the
   Omarchy record.
3. Exercise the normal OBS WebSocket path and confirm both advancing OBS output
   counters and independent file growth. On Omarchy, use OBS PipeWire sources
   for the microphone, the output monitor, and a screen or window chosen through
   `xdg-desktop-portal-hyprland`. Do not run Omarchy's Alt+Print Screen capture
   at the same time, and do not stop or adopt that other capture.
4. Exercise the emergency path with an unreachable, non-recording OBS process and
   confirm positive file-growth detection without interrupting another capture.
5. Stop and finalize through every available safe control path. Confirm that an
   unexpected stop or incomplete finalization retains the source media and
   produces a non-success session outcome.
6. Transcribe authorized synthetic media locally and confirm the requested
   structured outputs and session summary.
7. Run an authorized OpenRouter transcription with the default $5 reported-cost
   guard and a lower per-run `--max-spend` override. Confirm the
   effective value in `scribe info`, request metadata, partial-result behavior,
   and `scribe doctor --live` provider-cap guidance without exposing the key or
   balance.
8. Turn every reproducible failure into a focused regression test, a fix, and an
   actionable recovery message. Narrow the support claim if a platform cannot
   meet the contract.
9. Update the platform matrix and linked recording and cloud documentation with
   sanitized evidence from the final candidate.

### Exit criteria

- Clean installation and upgrade work from the documented versioned GitHub
  source on each claimed core platform. The Omarchy install uses Python 3.14
  and records whether that interpreter is uv-managed or the distro Python.
- Omarchy OBS evidence includes a Hyprland PipeWire capture, and the docs keep
  that path distinct from Omarchy's own screen recorder.
- The Omarchy proof does not use the resident tray or F9. Those keys stay with
  Omarchy dictation when a dictation backend is installed.
- Real OBS normal and emergency paths have positive startup, monitoring, stop,
  finalization, and recovery evidence.
- Scribe never reports capture success from process launch alone.
- An existing recording is never stopped, replaced, or adopted as Scribe's own.
- Detected media survives transcription, output, cleanup, and evidence failures.
- OpenRouter remains explicit opt-in, defaults to a $5 per-file reported-cost
  guard, accepts a validated per-run override, stops before a later chunk when the
  reported limit is reached, and preserves confirmed partial text.
- Documentation states that the local guard cannot cap a first or final request
  before cost is reported, and directs users to a provider key limit for absolute
  enforcement.
- Required CI, dependency audits, secret scanning, package checks, and the
  combined statement-and-branch coverage floor pass on the exact release commit.
- README, recording, cloud, deployment, troubleshooting, support matrix,
  changelog, and command help agree with observed behavior.

No broader package or binary distribution should start before this gate closes.

### Supporting evidence from installed 2.13.0

These observations were made on 2026-10-20 with the published `v2.13.0` tool
(`f3d000034c342677573fbc1cbc5f47545cd53420`) on one Windows machine. The
interpreter was Python 3.14.7. The install command was `uv tool install --with
"av<19" --torch-backend auto --python 3.14` from that tag. This is supporting
evidence. The 2.15.6 gate remains open until the same checks pass on the exact
release commit, from a clean install, and on macOS and Omarchy.

Shown on that Windows install:

- `scribe doctor` exited 0. Live provider checks were skipped. The machine
  reported Python 3.14.7, CUDA 13.0, an RTX 4090, faster-whisper on NVIDIA,
  FFmpeg, FFprobe, yt-dlp, a configured OBS WebSocket, and a writable output
  folder.
- `scribe rec --check` passed. The WebSocket answered, recording was inactive,
  the OBS process was running, and authentication was required.
- The normal OBS WebSocket path advanced the output counters and a new media
  file grew. The typed stop command stopped the capture. The process exited 0,
  OBS was idle afterward, and ffprobe reported about 10.1 seconds. The proof
  media was deleted. Scribe pointed OBS at the proof folder for that capture
  and left it there. The proof harness restored the previous OBS record
  directory afterward.
- An earlier capture in the same session ran for about 100 seconds because the
  external stop injection missed the console. It was safety-stopped and
  deleted. The 10.1-second capture above is the successful stop path.
- Local transcription of authorized synthetic speech at the default `max`
  quality exited 0. The session outcome was success, the method was local, the
  model was faster-whisper large-v3, acoustic review completed with no flagged
  spans, and the requested structured outputs were written. The synthetic
  sentence was recognized.
- An authorized OpenRouter run of the same clip used `--max-spend 0.25`. The
  CLI announced that per-run guard and `openai/whisper-large-v3`. `scribe info`
  still showed the configured $5.00 reported-cost guard. The run exited 1 with
  outcome partial because recording-wide primary language diagnostics are
  unavailable for that native/cloud primary. Acoustic review was partial, with
  one flagged span. The published tool environment had no `scribe_audio_core`
  module, so chunking used the portable duration path. That same run logged its
  own exit as a later session error. That logging defect is fixed in 2.13.1
  and still needs to be shown on the 2.15.6 candidate.
- On 2026-10-21, `scribe doctor --live` from this workspace tree exited 0 with
  22 passed checks and 2 warnings. OpenRouter was valid, and no provider hard
  cap at or below the configured $5.00 guard was reported. The guidance names
  that guard and tells the user to set a provider key limit. The output
  contained no API key and no account balance. OpenAI was valid. Anthropic was
  configured. Gemini was not configured. XAI could not be verified. This was
  the workspace tree at package version 2.13.0, including the Gemini
  diagnostic fix that is not in the installed v2.13.0 tag.
- An unexpected OBS stop on the installed 2.13.0 tool, while Scribe was still
  waiting, exited 1. Counters had advanced and the file had grown. The session
  outcome was failed, success was false, and the saved error said the partial
  recording was preserved. ffprobe reported about 9.9 seconds. The proof media
  was deleted, OBS was left idle, and the previous record directory was restored.

Still required before 2.15.6:

- A clean uninstall and reinstall from the documented tag.
- The emergency path with an unreachable, non-recording OBS process and a
  growing file, without adopting another capture. Scribe now refuses to start
  that second recording unless the recovery instance accepts a WebSocket stop.
  The live run of that recovery, including the guaranteed stop, is still required.
- Ctrl-C and the recording-duration limit. Typed stop and an external
  unexpected stop are the two control results above. The duration limit's
  minimum is six minutes, so it has not been used for a short proof.
- Request metadata beyond the CLI announcement and the session summary.
- The Windows checks repeated on the exact 2.15.6 candidate, including
  `scribe doctor --live` and the unexpected-stop result.
- macOS and Omarchy clean installs, with OBS evidence. The Omarchy record
  includes a Hyprland PipeWire capture.

## Planned release: 2.16.0 desktop validation

### Objective

Make the desktop support statement evidence-based across recording and resident
voice, with tested fallbacks where an operating system cannot provide parity.
2.11.0 added the experimental `scribe voice` control plane. This release is the
live record that can promote or further limit that path. Source, CI, and a
GitHub release do not close it. Issue #66's content-free projection and
optional widget shipped in 2.13.2. A claim that the indicator reflects a live
microphone waits for this release's Omarchy voice record.

### Order of operations

1. Complete the macOS, Linux X11, and Omarchy Wayland records in
   [VOICE_TRAY_MAC_LINUX_VALIDATION.md](docs/features/VOICE_TRAY_MAC_LINUX_VALIDATION.md).
   The Omarchy record is Hyprland plus Quickshell. A different compositor does
   not replace it.
2. Fix platform defects found by live permission, audio-device, hotkey, tray,
   startup, injection, read-aloud, and shutdown tests. On Omarchy, do not bind
   F9 or Super+Ctrl+X, and do not bind Right Alt (many users remap it for layout
   switching or compose). Do not claim pynput
   global hotkeys. Do not use `wtype` while Super is held: Omarchy injects
   clipboard shortcuts through Hyprland `send_key_state` because a virtual
   keyboard merges with that held modifier. Quickshell is not assumed to host a
   tray icon. Personal binds go in `~/.config/hypr/bindings.lua`, not under
   `/usr/share/omarchy`. An XDG autostart entry is not a Hyprland binding.
3. Document a tested fallback for every unavailable core capability instead of
   making a parity claim.
4. Validate install, update, run-at-login, diagnostic, and removal paths on each
   supported desktop tier.
5. Promote a platform from experimental only when its exact completion record is
   reviewed and linked.

### Exit criteria

- Every supported desktop tier has a sanitized live record for the release
  candidate.
- Permission denial, unavailable devices, hotkey conflicts, duplicate launches,
  control loss, and shutdown failures have actionable tested behavior.
- Platform labels in the CLI, README, deployment guide, voice guide, and support
  matrix agree.
- Unsupported compositor or desktop behavior is explicit and has a tested
  terminal or shortcut fallback where practical.
- The Omarchy record names the dictation keys it left alone, the terminal
  fallback it tested, and whether a tray icon was actually visible.
- The Omarchy voice record shows microphone selection, a focus change,
  correct-target insertion, cancellation, device loss, and recovery on the
  `scribe voice` path, or it documents the tested fallback and keeps that path
  experimental.

### Local speech models (also 2.16.0)

The pluggable diarization layer, token-free Nemotron default, and OpenAI diarized
output fix shipped in 2.10.0, along with speaker naming and batched GPU decoding.
Remaining evidence and follow-up work for 2.16.0:

The released Transformers dependency replaces the development commit in 2.13.3.

1. Record Nemotron speaker-label evidence on Windows NVIDIA, Linux NVIDIA, CPU-only,
   and Apple Silicon (MLX with a released mlx-audio that includes the model).
2. Confirm the `--torch-backend auto` install path on each platform and that
   `scribe info` reports the diarization device correctly.
3. Batched GPU decoding and beam width 5 are implemented from one RTX 4090
   measurement. Repeat the speed and quality comparison on a
   mid-range NVIDIA GPU and on a non-English recording, and record the results.
4. Evaluate current local ASR challengers against the full large-v3 file default
   before adding a dependency or promoting a model. Candidates include
   [Qwen3-ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B),
   [Parakeet TDT v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3),
   [Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
   and [Cohere Transcribe](https://huggingface.co/CohereLabs/cohere-transcribe-03-2026).
   Language coverage, task, access/license, vocabulary prompts, timestamps and
   offline behavior differ; English leaderboard rank is not a product-wide quality
   guarantee. No new ASR backend is selected automatically from these candidates.
5. Use the [evaluation protocol](docs/EVALUATION.md) on licensed human references
   and consented/synthetic controls: English plus target-language slices including
   Spanish and Japanese, noisy/overlapping speech, names/numbers/negation, silence,
   omissions, repetition and long recordings. Record WER/CER by language, task
   errors, failures, model revision and actual decoding/precision, peak memory,
   and cold/warm time. Do not compare unsupported languages as if they were covered,
   download a whole corpus for a small check, or add cloud cost to the local baseline.

Exit criteria: speaker labels never fail a transcription, the documented install
commands work on every claimed platform, and new model/backend promotions are
backed by measured multilingual quality and resource evidence. Current file
profiles and [acoustic review](docs/ACOUSTIC_REVIEW.md) express an accuracy/resource preference; hermetic policy tests alone do
not demonstrate a WER improvement on a laptop or across languages.

## Gated release: 3.0.0 dependency architecture

### Objective

Separate the portable command and cloud workflows from heavy local-ML stacks so
users install only the capabilities they select. This is a major release because
default dependencies and installation commands may change.

### Dependency inventory

On Linux x86-64, fresh processes from the 2.13.3 candidate
`33be75a40926b7c17b2358b3cf85cf490164e0cf` ran `--version`, `--help`, and
`query synthetic --folder <empty archive>`. Each exited zero. After each
entry point returned, none of Torch, TorchAudio, faster-whisper, CTranslate2,
ONNX Runtime, sounddevice, pynput, pystray, OpenAI or obsws-python appeared in
`sys.modules`. The isolated Python 3.12 tool had the tray extra installed.
On Windows 11 AMD64 (Python 3.14.7, `v2.15.1` commit `a50d9742562c4143eea0da5c364fb68ad61f2114`),
fresh subprocess probes confirmed the same zero-heavy-import boundary across
`--version`, `--help`, `version --json`, `vocab`, `query` (empty archive),
`update --help`, `shortcut --help`, `clean --help`, `rec --help`, and
`transcribe --help` (enforced by `tests/unit/test_cli_import_boundaries.py`),
while `scribe info` loaded only `torch`, `faster_whisper`, and `ctranslate2`,
and `scribe doctor` loaded `torch`, `faster_whisper`, `ctranslate2`, `openai`,
and `yt_dlp`.
This measures imports on those paths. Proposed 3.0.0 install profiles and
fail-closed capability discovery are documented in
[ADR-013](docs/adr/ADR-013-portable-core-install-profiles.md). A clean install
with the proposed lighter dependency set remains a separate 3.0.0 gate.

| Workflow | Existing runtime boundary | What a 3.x install profile must verify |
|---|---|---|
| Help, version and archive query | CLI entry point and structured transcript reader | All three commands work in a portable install without ML or device packages. |
| Local file transcription | faster-whisper loads CTranslate2. Acoustic review also needs cached verifier weights. GPU detection may probe Torch. | CPU and GPU installs produce the requested outputs and surface a missing verifier as a partial outcome. |
| Explicit cloud transcription | OpenAI client or OpenRouter HTTP transport, local media conversion and optional local review | Missing local review reports the configured outcome. A missing local engine cannot trigger a paid fallback. |
| Resident voice | Device I/O, hotkeys and clipboard on use. Local recognition uses faster-whisper. | Voice identifies missing extras before opening a device. A second launch cannot take ownership of an active session. |
| Speaker labels | Selected local diarizer and its model dependencies | Missing optional support preserves the transcript and names the install extra. |

### Order of operations

1. Measure which commands require Torch, faster-whisper, CTranslate2, audio
   device libraries, desktop hooks, and platform-native packages.
2. Define named install profiles for portable core, local transcription, GPU
   acceleration, resident voice, diarization, and optional providers.
3. Specify deterministic capability discovery and actionable missing-extra
   messages before changing dependency metadata.
4. Build clean-install, upgrade, downgrade, and removal tests for every supported
   profile and platform.
5. Keep Python 3.15 unsupported until ONNX Runtime publishes cp315
   wheels and the full CI and runtime matrix passes. Python 3.14 is already the
   default. Interpreter release status alone is insufficient.
6. Publish a migration guide from 2.x commands and extras, including a rollback
   path that preserves user configuration and recordings.

### Exit criteria

- Cloud-only and lightweight workflows do not require unrelated local-ML
  packages.
- Every documented local workflow has an explicit install profile and a tested
  missing-capability message.
- Supported Python versions match wheel availability and live runtime evidence.
- Existing user configuration and output remain readable, or a tested migration
  is provided.
- The 2.x to 3.x migration and rollback paths pass clean-machine verification.

## Conditional release: 3.1.0 native distribution

Native Go or Rust artifacts advance only if benchmarks and platform evidence show
a meaningful reliability, performance, or lifecycle benefit over the portable
Python implementation. Otherwise, keep them as development prototypes or remove
the unsupported surface.

If the decision gate passes, 3.1.0 requires:

- Reproducible platform builds from the tagged source.
- Platform-appropriate signing, checksums, embedded source identity, SBOMs, and
  verifiable provenance.
- Clean install, update, rollback, and removal behavior.
- A correct Python fallback when a native component is absent or fails.
- No implicit change from a local data path to a cloud data path.

## Continuous maintenance lane

The following work can produce a patch release at any point:

- Recording data-loss risks or false success reports.
- Credential exposure, unsafe URL handling, or cloud-boundary regressions.
- Actionable dependency advisories. The unused WhisperX extra is retired to
  remove the unpatched NLTK dependency tracked in
  [issue 31](https://github.com/pueo-labs/scribe/issues/31); faster-whisper and
  Whisper large model support remain part of the base installation.
- Supported-platform installation failures and standard user-storage layout.
  Linux uses XDG config/data/state/runtime and localized Videos paths, with
  legacy config and vocabulary compatibility (issue #38). Clean-machine and
  upgrade proof must include both layouts and unsafe runtime failure.
- Incorrect session evidence, partial-result loss, or cleanup of user-owned data.
- Documentation that overstates support or disagrees with released behavior.

## Product boundaries

Scribe is not planned as a hosted service, web application, cloud storage system,
enterprise account platform, or general-purpose media framework. Batch
transcription remains file-oriented. Resident voice is the only opt-in real-time
exception.

Local transcription and Ollama-backed notes can run offline. OpenAI and
OpenRouter transcription and other cloud-generated extras transmit relevant
content only after explicit selection. Scribe does not add telemetry that phones
home.

Detailed shipped changes belong in [CHANGELOG.md](CHANGELOG.md), not this roadmap.
