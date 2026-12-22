# Security Policy

## Supported versions

Security fixes are applied to `main` and the latest stable GitHub release. Earlier
release lines are not supported.

## Reporting a vulnerability

Report vulnerabilities through GitHub's private vulnerability reporting flow,
under this repository's Security tab ("Report a vulnerability"). Do not open a
public issue for a suspected vulnerability, and do not include API keys,
transcripts, recordings, or other sensitive user data in a report. If private
reporting is unavailable to you, open a minimal issue asking for a private
channel without disclosing exploit details.

Include the affected version or commit, operating system, impact, reproduction
steps, and whether the issue requires a malicious local file, local process,
network peer, or cloud provider response.

## Trust boundaries

Scribe is local-first, not isolation software. Its important boundaries are:

- Local transcription keeps audio and transcript content on the machine.
- Explicit cloud transcription, notes, humor, and image features send selected
  content to the configured provider.
- API keys are secrets and must never be included in logs, support bundles, test
  fixtures, or bug reports.
- OBS, FFmpeg, model files, optional native binaries, and user-selected media are
  external inputs. Obtain executables and models from trusted sources.
- Folders, media files, and web pages can come from other people. Scribe does not
  read settings from, or run programs in, the current folder. It opens media only as
  ordinary audio and video formats, and refuses local and internal addresses when
  downloading a URL.
- Text spoken in a recording can try to instruct the model that writes notes. Check
  notes against the transcript before acting on them.
- The native tray prototype is an explicit developer override until signed and
  attested release artifacts exist.

The zero-exception blocking dependency audit and its secure ML compatibility
constraint are documented in
[ADR-004](docs/adr/ADR-004-dependency-vulnerability-audit-policy.md). A passing
audit does not make untrusted model checkpoints or executables safe.

## Dependency maintenance

GitHub dependency alerts and daily Dependabot update checks are enabled across
`uv`, `pre-commit`, GitHub Actions, Go, and Rust (`.github/dependabot.yml`).
Grouped minor and patch updates merge automatically only after every required
CI gate passes; major updates open separately for maintainer review. Automatic
security-update pull requests are not enabled. Maintainers handle an alert ahead
of the regular schedule. CI scans the full Git history for secrets on every
change. A compatibility pin must name
its reason, validation gap, and review trigger in an ADR or adjacent source
comment. Silently disabling an alert, audit, or required gate is not an accepted
remediation.

## Disclosure expectations

Please allow reasonable time to reproduce, patch, and release a fix before public
disclosure. Reports made in good faith for defensive purposes are welcome.
