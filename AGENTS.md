# Scribe

Local-first speech transcription, meeting notes, and defensive OBS recording for Windows, macOS, and Linux. Transcription runs locally by default; cloud transcription and generated extras remain explicit opt-ins, and recording workflows prioritize media preservation and truthful session outcomes. See [README.md](README.md) and [ROADMAP.md](ROADMAP.md).

## Layout and seams

- CLI entry points and command routing: `src/scribe/cli/`
- Transcription engines, OBS recorder, conversion, diarization, and acoustic review: `src/scribe/core/`
- Configuration, transcript, session, and hardware schemas: `src/scribe/models/`
- Explicit cloud and local LLM provider adapters and model catalogs: `src/scribe/providers/`
- Logging, diagnostics, storage paths, transcript writers, and notes generation: `src/scribe/utils/`
- Optional resident voice service, tray, and Omarchy compositor integration: `src/scribe/voice/` and `packaging/linux/omarchy/`
- Optional native prototypes (source-checked, not official release artifacts): `cmd/scribe-tray/` (Go) and `crates/scribe-audio-core/` (Rust)
- Sources of truth: [README.md](README.md), [ROADMAP.md](ROADMAP.md), [CHANGELOG.md](CHANGELOG.md), and [docs/adr/](docs/adr/). Source, tests, and lockfiles outrank prose.
- Agent scratch directory: `.agent/` (gitignored).

<!-- agent-baseline v1. Shared across repositories. Edit the canonical copy, not this block. -->
## Working agreements

### Start tidy, stop tidy
Work here may come from several agent tools, and sessions can end partway through a task.
- **Check first.** Before new work, run `git fetch --prune`, then check `git worktree list`, local and remote branches, and open PRs. Finish, merge or park leftover work instead of starting a parallel attempt. Squash merges hide merged work from ancestry, so check PR state, not only `git branch --merged`.
- **Checkpoint and hand off.** Commit and push at meaningful checkpoints. Before stopping, leave a short handoff note in the PR or commit message saying what is done and what is next.
- **Keep the tree clean.** Fixtures, scratch scripts, logs and generated output go only in the designated test or temp locations or this repository's gitignored agent scratch directory. Remove scratch artifacts before finishing.
- **Leave no orphans.** Merge promptly, delete merged branches, and close finished PRs and issues. Remove a worktree or branch only once its work is merged or pushed, never with `--force`. Run `git worktree prune` for entries whose directories are gone.
- **Goal state.** One `main` with CI passing. Never leave `main` red or work stranded on a side branch.
- **Ask when unclear.** If it is unclear whether leftover work should be finished, kept or removed, stop and ask instead of guessing.

### Evidence over assertion
- Done means the repository's own checks pass on the exact revision and the evidence matches the claim: a test, a smoke run, a measurement. Say which commands ran and what they showed.
- The author of a change never certifies its own work. Tests you wrote or changed are judged by CI or an independent reviewer, not by your summary.
- Never weaken, skip or delete a check, test or lint rule to get green. Fix the root cause, or stop and report.

### Stay current
- Use the latest stable release of dependencies, toolchains, actions and base images. Pins and lockfiles exist for reproducibility and are bumped by automation; they are never a reason to stay on an old version.
- Never downgrade or pin back to make CI pass. A hold needs a reason, a linked upstream issue and an expiry date, and is tracked as debt.
- Fix security advisories by updating.

### Privacy, spend and CI
- Privacy first: no telemetry, analytics or phone-home code. Network calls only for the product's stated purpose.
- No paid service calls, cloud resources or new spend without the owner's explicit approval. Add a dependency only with a stated need.
- Private repositories run CI only on the self-hosted runners, with no hosted fallback. Public repositories never use self-hosted runners.
- Never cancel CI runs, and never set `cancel-in-progress: true`.

### Writing and attribution
- No AI or tool attribution anywhere: no `Co-authored-by` trailer naming a tool, model or bot, no "Generated with" lines, and no tool names as credit in commits, PRs, issues, release notes, comments or docs.
- No em dashes, en dashes or emoji in anything written to the repository or forge.
- Instruction files name no individuals. Say "the owner" or "the maintainer".
<!-- end agent-baseline v1 -->

## Verify

Toolchains are pinned in `.python-version`, `pyproject.toml`, `cmd/scribe-tray/go.mod`, and `.github/workflows/ci.yml`. Do not restate versions here.

```bash
uv lock --check
uv run pre-commit run --all-files
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy --strict src/scribe
uv run pytest --cov=scribe --cov-report=term-missing --cov-fail-under=85 -m "not gpu and not slow and not requires_openai and not requires_whisperx and not requires_pillow"
uv run pip-audit --local --progress-spinner off --desc on
uv run python scripts/audit_lock.py
uv build --clear --package scribe --out-dir .agent/build
uv run python scripts/check_release_artifact.py .agent/build --sdist .agent/build/scribe-*.tar.gz
```

When native sources change, also run:

```powershell
pwsh -File scripts/check_native_tray.ps1
```

```bash
cd crates/scribe-audio-core && cargo fmt --check && cargo clippy --locked --all-targets -- -D warnings && cargo test --locked
```

## Repository gates

- Commit only synthetic media and transcripts. Never commit real recordings, credentials, local user paths, or support bundles.
- A coding task does not authorize device access, live OBS recording, microphone capture, provider transmission, or spending. Device and provider claims require separately authorized live evidence.
- Exercise changed conversion or CLI flows end to end with synthetic media and inspect exit status and output. Consider property or differential checks for parsers and state logic.
- Record candidate SHA, environment, outcomes, and skipped checks when collecting validation evidence.
- Keep branch and release housekeeping within the task scope and follow [docs/RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md) for releases.

## Deeper docs

- [CONTRIBUTING.md](CONTRIBUTING.md)
- [SECURITY.md](SECURITY.md)
- [docs/RESPONSIBLE_USE.md](docs/RESPONSIBLE_USE.md)
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md)
- [docs/RELEASE_PROCESS.md](docs/RELEASE_PROCESS.md)
- [tests/README.md](tests/README.md)
- [docs/STRUCTURE.md](docs/STRUCTURE.md)
