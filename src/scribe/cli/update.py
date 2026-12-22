"""Version introspection and explicit opt-in release updates for Scribe.

Network access occurs only when the user explicitly invokes ``scribe update``
(or ``scribe update --check``). No background checks or telemetry are performed.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import typer
from packaging.version import InvalidVersion, Version

from scribe import __version__
from scribe.paths import default_log_dir, find_program

GITHUB_REPO = "pueo-labs/scribe"
RELEASES_API_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases?per_page=20"
REPO_GIT_URL = f"git+https://github.com/{GITHUB_REPO}.git"
DEPLOYMENT_DOCS_URL = f"https://github.com/{GITHUB_REPO}/blob/main/docs/DEPLOYMENT.md"

EXIT_UP_TO_DATE = 0
EXIT_UPDATE_AVAILABLE = 10
EXIT_ERROR = 1

_RELEASE_TAG_RE = re.compile(r"^v?(\d+\.\d+\.\d+)$")
_EXTRA_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

InstallMethod = Literal["uv tool", "virtualenv", "editable checkout", "unknown"]


class UpdateCheckError(RuntimeError):
    """Raised when checking GitHub releases fails or returns unusable data."""


@dataclass(frozen=True)
class UvReceipt:
    """Subset of uv-receipt.toml fields needed to reproduce a tool install."""

    path: Path
    extras: tuple[str, ...]
    python_version: str | None
    source_ref: str | None


@dataclass(frozen=True)
class InstallInfo:
    """Introspected metadata for the running Scribe installation."""

    version: str
    install_method: InstallMethod
    source_ref: str | None
    python_version: str
    platform: str
    extras: tuple[str, ...] = ()
    receipt_python: str | None = None
    receipt_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "install_method": self.install_method,
            "source_ref": self.source_ref,
            "extras": list(self.extras),
            "python_version": self.python_version,
            "platform": self.platform,
        }


@dataclass(frozen=True)
class ReleaseInfo:
    """A published stable GitHub release."""

    tag: str
    version: str
    url: str
    published_at: str | None = None


def _canonical_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def normalize_release_tag(raw: str) -> str:
    """Validate and normalize a release tag like ``2.14.0`` or ``v2.14.0`` to ``v2.14.0``."""
    cleaned = raw.strip()
    match = _RELEASE_TAG_RE.fullmatch(cleaned)
    if match is None:
        raise ValueError(
            f"Invalid release tag '{raw}'. Expected format vX.Y.Z (for example v2.14.0)."
        )
    return f"v{match.group(1)}"


def _validate_safe_option(name: str, value: str) -> str:
    cleaned = value.strip()
    if not cleaned or _SAFE_TOKEN_RE.fullmatch(cleaned) is None:
        raise ValueError(f"Invalid {name} value '{value}'.")
    return cleaned


def _extract_ref_from_source(entry: dict[str, Any]) -> str | None:
    for key in ("tag", "rev", "branch"):
        val = entry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for key in ("git", "url", "specifier"):
        val = entry.get(key)
        if isinstance(val, str) and "@" in val:
            candidate = val.rsplit("@", 1)[-1].split("#", 1)[0].strip()
            if candidate:
                return candidate
    source = entry.get("source")
    if isinstance(source, dict):
        return _extract_ref_from_source(source)
    return None


def parse_uv_receipt(receipt_path: Path) -> UvReceipt | None:
    """Parse ``uv-receipt.toml`` to recover installed extras and optional Python pin."""
    try:
        data = tomllib.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return None
    tool = data.get("tool")
    if not isinstance(tool, dict):
        return None

    requirements = tool.get("requirements")
    extras: list[str] = []
    source_ref: str | None = None
    if isinstance(requirements, list):
        for entry in requirements:
            if not isinstance(entry, dict):
                continue
            name = entry.get("name")
            if not isinstance(name, str) or _canonical_name(name) != "scribe":
                continue
            raw_extras = entry.get("extras")
            if isinstance(raw_extras, list):
                for item in raw_extras:
                    if isinstance(item, str) and _EXTRA_NAME_RE.fullmatch(item.strip()):
                        extras.append(item.strip())
            if source_ref is None:
                source_ref = _extract_ref_from_source(entry)
            break

    python_raw = tool.get("python")
    receipt_python = (
        python_raw.strip() if isinstance(python_raw, str) and python_raw.strip() else None
    )
    return UvReceipt(
        path=receipt_path,
        extras=tuple(sorted(set(extras))),
        python_version=receipt_python,
        source_ref=source_ref,
    )


def _find_uv_receipt(prefix: Path) -> UvReceipt | None:
    for candidate in (prefix / "uv-receipt.toml", prefix.parent / "uv-receipt.toml"):
        if candidate.is_file():
            receipt = parse_uv_receipt(candidate)
            if receipt is not None:
                return receipt
    return None


def _read_direct_url() -> dict[str, Any] | None:
    try:
        dist = importlib.metadata.distribution("scribe")
        raw = dist.read_text("direct_url.json")
    except (importlib.metadata.PackageNotFoundError, OSError):
        return None
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _git_checkout_ref(repo_root: Path) -> str | None:
    git_dir = repo_root / ".git"
    if git_dir.is_file():
        # Handle git worktrees where .git is a pointer file.
        try:
            text = git_dir.read_text(encoding="utf-8").strip()
            if text.startswith("gitdir:"):
                git_dir = (repo_root / text.split(":", 1)[1].strip()).resolve()
        except OSError:
            return None
    head_file = git_dir / "HEAD"
    try:
        head = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if head.startswith("ref: "):
        ref_name = head[len("ref: ") :].strip()
        ref_path = git_dir / ref_name
        short_ref = ref_name.removeprefix("refs/heads/").removeprefix("refs/tags/")
        try:
            sha = ref_path.read_text(encoding="utf-8").strip()[:12]
            return f"{short_ref} ({sha})" if sha else short_ref
        except OSError:
            return short_ref
    return head[:12] if head else None


def _source_ref_from_direct_url(direct_url: dict[str, Any] | None) -> tuple[bool, str | None]:
    if not direct_url:
        return False, None
    dir_info = direct_url.get("dir_info")
    is_editable = isinstance(dir_info, dict) and bool(dir_info.get("editable"))
    vcs_info = direct_url.get("vcs_info")
    if isinstance(vcs_info, dict):
        for key in ("requested_revision", "commit_id"):
            val = vcs_info.get(key)
            if isinstance(val, str) and val.strip():
                cleaned = val.strip()
                return is_editable, cleaned[:12] if key == "commit_id" and len(
                    cleaned
                ) > 12 else cleaned
    return is_editable, None


def detect_install_info(
    *,
    prefix: Path | None = None,
    base_prefix: Path | None = None,
    package_file: Path | None = None,
) -> InstallInfo:
    """Detect how Scribe is installed, its recorded source ref, Python, and platform."""
    import scribe

    env_prefix = Path(sys.prefix) if prefix is None else prefix
    env_base = Path(sys.base_prefix) if base_prefix is None else base_prefix
    pkg_file = Path(scribe.__file__) if package_file is None else package_file

    direct_url = _read_direct_url()
    is_editable, direct_ref = _source_ref_from_direct_url(direct_url)
    receipt = _find_uv_receipt(env_prefix)

    source_ref = direct_ref or (receipt.source_ref if receipt is not None else None)

    # Check for a local git checkout (e.g. `uv sync` / `uv pip install -e .`).
    checkout_root: Path | None = None
    for parent in pkg_file.resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / ".git").exists():
            checkout_root = parent
            break

    install_method: InstallMethod
    if is_editable or (checkout_root is not None and receipt is None):
        install_method = "editable checkout"
        if source_ref is None and checkout_root is not None:
            source_ref = _git_checkout_ref(checkout_root)
    elif receipt is not None:
        install_method = "uv tool"
    elif env_prefix != env_base:
        install_method = "virtualenv"
    else:
        install_method = "unknown"

    platform_str = f"{platform.system()} {platform.release()} ({platform.machine()})"
    return InstallInfo(
        version=__version__,
        install_method=install_method,
        source_ref=source_ref,
        python_version=platform.python_version(),
        platform=platform_str,
        extras=receipt.extras if receipt is not None else (),
        receipt_python=receipt.python_version if receipt is not None else None,
        receipt_path=receipt.path if receipt is not None else None,
    )


def format_version_text(info: InstallInfo) -> str:
    """Render human-readable version output with byte-identical first line."""
    method: str = info.install_method
    if info.extras:
        method = f"{method} (extras: {', '.join(info.extras)})"
    lines = [
        f"Scribe {info.version}",
        f"Install:  {method}",
        f"Source:   {info.source_ref or 'not recorded'}",
        f"Python:   {info.python_version}",
        f"Platform: {info.platform}",
    ]
    return "\n".join(lines)


def format_version_json(info: InstallInfo) -> str:
    """Render machine-readable JSON version metadata."""
    return json.dumps(info.to_dict(), indent=2)


def fetch_latest_release(
    *,
    url: str = RELEASES_API_URL,
    timeout: float = 15.0,
    opener: Callable[..., Any] | None = None,
) -> ReleaseInfo:
    """Perform one unauthenticated HTTPS request to find the latest stable GitHub release."""
    request = urllib.request.Request(  # noqa: S310 - fixed HTTPS GitHub releases API URL
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"scribe/{__version__}",
        },
        method="GET",
    )
    open_fn = urllib.request.urlopen if opener is None else opener
    try:
        with open_fn(request, timeout=timeout) as response:
            raw_bytes = response.read()
    except urllib.error.HTTPError as exc:
        raise UpdateCheckError(
            f"GitHub releases API returned HTTP {exc.code}: {exc.reason}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise UpdateCheckError(f"Could not reach GitHub releases API: {exc}") from exc

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UpdateCheckError(f"Malformed response from GitHub releases API: {exc}") from exc

    entries: list[Any]
    if isinstance(payload, list):
        entries = payload
    elif isinstance(payload, dict):
        entries = [payload]
    else:
        raise UpdateCheckError("Malformed response from GitHub releases API: expected JSON list.")

    if not entries:
        raise UpdateCheckError("No releases found on GitHub.")

    candidates: list[tuple[Version, ReleaseInfo]] = []
    saw_release_entry = False
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        tag = entry.get("tag_name")
        if not isinstance(tag, str) or not tag.strip():
            continue
        saw_release_entry = True
        if entry.get("draft") or entry.get("prerelease"):
            continue
        cleaned_tag = tag.strip()
        try:
            parsed_version = Version(cleaned_tag.lstrip("v"))
        except InvalidVersion:
            continue
        if parsed_version.is_prerelease or parsed_version.is_devrelease:
            continue
        html_url = entry.get("html_url")
        release_url = (
            html_url
            if isinstance(html_url, str) and html_url
            else f"https://github.com/{GITHUB_REPO}/releases/tag/{cleaned_tag}"
        )
        published_at = entry.get("published_at")
        candidates.append(
            (
                parsed_version,
                ReleaseInfo(
                    tag=cleaned_tag,
                    version=str(parsed_version),
                    url=release_url,
                    published_at=published_at if isinstance(published_at, str) else None,
                ),
            )
        )

    if not saw_release_entry:
        raise UpdateCheckError("Malformed response from GitHub releases API: missing tag_name.")
    if not candidates:
        raise UpdateCheckError(
            "No stable Scribe release found (only prereleases or drafts are available)."
        )

    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def build_uv_install_argv(
    target_tag: str,
    *,
    extras: Sequence[str] = (),
    torch_backend: str = "auto",
    python_version: str | None = None,
    uv_executable: str = "uv",
) -> list[str]:
    """Build the exact argv list for ``uv tool install --force`` (never a shell string)."""
    normalized_tag = normalize_release_tag(target_tag)
    safe_backend = _validate_safe_option("torch-backend", torch_backend)
    safe_python = (
        _validate_safe_option("python", python_version) if python_version is not None else None
    )

    cleaned_extras: list[str] = []
    for extra in extras:
        token = extra.strip()
        if not token:
            continue
        if _EXTRA_NAME_RE.fullmatch(token) is None:
            raise ValueError(f"Invalid extra name '{extra}'.")
        cleaned_extras.append(token)
    unique_extras = sorted(set(cleaned_extras))

    if unique_extras:
        requirement = f"scribe[{','.join(unique_extras)}] @ {REPO_GIT_URL}@{normalized_tag}"
    else:
        requirement = f"{REPO_GIT_URL}@{normalized_tag}"

    argv = [
        uv_executable,
        "tool",
        "install",
        "--force",
        "--torch-backend",
        safe_backend,
    ]
    if safe_python:
        argv.extend(["--python", safe_python])
    argv.append(requirement)
    return argv


def format_command(argv: Sequence[str]) -> str:
    """Format an argv list cleanly for terminal display."""
    return shlex.join(argv)


def _default_python_pin(info: InstallInfo) -> str:
    if info.receipt_python:
        return info.receipt_python
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _non_uv_guidance(info: InstallInfo, target_tag: str, torch_backend: str) -> str:
    manual_argv = build_uv_install_argv(
        target_tag,
        extras=info.extras,
        torch_backend=torch_backend,
        python_version=_default_python_pin(info),
    )
    manual_cmd = format_command(manual_argv)
    if info.install_method == "editable checkout":
        return (
            "Scribe is running from an editable checkout; update with `git pull` and reinstall "
            "(for example `uv sync --locked`), or install a standalone tool with:\n"
            f"  {manual_cmd}"
        )
    return (
        f"Scribe is installed via {info.install_method}, not `uv tool`. "
        f"See {DEPLOYMENT_DOCS_URL} or install the release tool with:\n"
        f"  {manual_cmd}"
    )


def _stdin_is_tty() -> bool:
    return bool(sys.stdin.isatty())


# Windows cannot replace a program that is running: uv would delete part of this
# environment, fail, and leave a Scribe that no longer starts. This runs in its own
# window once Scribe has exited, and changes nothing while any other Scribe is open.
_WINDOWS_UPDATE = r"""
$ErrorActionPreference = 'Stop'
$command = ConvertFrom-Json $env:SCRIBE_UPDATE_COMMAND
$root = $env:SCRIBE_UPDATE_ROOT.TrimEnd('\') + '\'
Remove-Item Env:SCRIBE_UPDATE_COMMAND, Env:SCRIBE_UPDATE_ROOT
$busy = @()
foreach ($try in 1..20) {
    Start-Sleep -Milliseconds 500
    $busy = @(Get-Process | Where-Object {
        $_.Path -and $_.Path.StartsWith($root, [StringComparison]::OrdinalIgnoreCase) })
    if (-not $busy) { break }
}
$code = 1
if ($busy) {
    Write-Host 'Scribe is still running, for example a recording or the tray. Nothing was changed.'
    Write-Host 'Close it and run the update again.'
} else {
    $rest = @($command | Select-Object -Skip 1)
    & $command[0] @rest
    $code = $LASTEXITCODE
    if ($code -eq 0) { Write-Host 'Scribe is up to date.' }
    else { Write-Host "The update failed. Run it again with: $($command -join ' ')" }
}
$result = if ($code -eq 0) { 'updated' } elseif ($busy) { 'not changed: Scribe was running' } else { "failed: exit code $code" }
"$(Get-Date -Format s) $result" | Add-Content -LiteralPath $env:SCRIBE_UPDATE_LOG -ErrorAction Continue
if ($env:SCRIBE_UPDATE_WAIT -eq '1') { Read-Host 'Press Enter to close this window' | Out-Null }
exit $code
"""


def _update_log() -> Path:
    """Where the separate window records how the update ended."""
    folder = default_log_dir()
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "update.log"


def _hand_over_on_windows(argv: Sequence[str], *, wait: bool) -> None:
    """Start the update in a window that waits for this process to finish."""
    root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    powershell = Path(root) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    subprocess.Popen(  # noqa: S603 - absolute system path and a fixed script
        [str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _WINDOWS_UPDATE],
        env={
            **os.environ,
            "SCRIBE_UPDATE_COMMAND": json.dumps(list(argv)),
            "SCRIBE_UPDATE_ROOT": sys.prefix,
            "SCRIBE_UPDATE_LOG": str(_update_log()),
            "SCRIBE_UPDATE_WAIT": "1" if wait else "0",
        },
        creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        close_fds=True,
    )


def _updates_in_place() -> bool:
    return sys.platform != "win32"


def run_version_command(*, as_json: bool = False) -> None:
    """Execute ``scribe version``."""
    info = detect_install_info()
    if as_json:
        typer.echo(format_version_json(info))
    else:
        typer.echo(format_version_text(info))


def run_update_command(
    *,
    check_only: bool = False,
    to_version: str | None = None,
    yes: bool = False,
    torch_backend: str = "auto",
    python_version: str | None = None,
) -> None:
    """Execute ``scribe update`` or ``scribe update --check``."""
    info = detect_install_info()
    current_version = Version(info.version)

    if to_version is not None:
        try:
            target_tag = normalize_release_tag(to_version)
        except ValueError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        target_version = Version(target_tag.lstrip("v"))
    else:
        try:
            release = fetch_latest_release()
        except UpdateCheckError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=EXIT_ERROR) from exc
        target_tag = release.tag
        target_version = Version(release.version)

    effective_python = python_version or _default_python_pin(info)
    try:
        planned_argv = build_uv_install_argv(
            target_tag,
            extras=info.extras,
            torch_backend=torch_backend,
            python_version=effective_python,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=2) from exc

    planned_display = format_command(planned_argv)

    if check_only:
        typer.echo(f"Current version: v{info.version}")
        typer.echo(f"Latest version:  {target_tag}")
        if target_version > current_version:
            typer.echo(f"Update available: v{info.version} -> {target_tag}")
            if info.install_method == "uv tool":
                typer.echo(f"Command: {planned_display}")
            else:
                typer.echo(_non_uv_guidance(info, target_tag, torch_backend))
            raise typer.Exit(code=EXIT_UPDATE_AVAILABLE)
        typer.echo("Scribe is up to date.")
        if info.install_method == "uv tool":
            typer.echo(f"Reinstall command: {planned_display}")
        raise typer.Exit(code=EXIT_UP_TO_DATE)

    if info.install_method != "uv tool":
        typer.echo(_non_uv_guidance(info, target_tag, torch_backend))
        raise typer.Exit(code=EXIT_ERROR)

    if to_version is None and current_version >= target_version:
        typer.echo(f"Scribe is already up to date (v{info.version}).")
        raise typer.Exit(code=EXIT_UP_TO_DATE)

    typer.echo(f"Planned update: v{info.version} -> {target_tag}")
    typer.echo(f"Command: {planned_display}")

    if not yes:
        if not _stdin_is_tty():
            typer.echo(
                "Error: Non-interactive terminal detected. Re-run with --yes to run this update.",
                err=True,
            )
            raise typer.Exit(code=EXIT_ERROR)
        if not typer.confirm("Run this update command?", default=False):
            typer.echo("Update cancelled.")
            raise typer.Exit(code=EXIT_UP_TO_DATE)

    uv_bin = find_program("uv")
    if uv_bin is None:
        typer.echo(
            "Error: `uv` was not found on PATH. Install uv from https://docs.astral.sh/uv/ "
            f"and run:\n  {planned_display}",
            err=True,
        )
        raise typer.Exit(code=EXIT_ERROR)

    exec_argv = [uv_bin, *planned_argv[1:]]
    if not _updates_in_place():
        _hand_over_on_windows(exec_argv, wait=not yes)
        typer.echo("The update continues in a new window now that this command has finished.")
        typer.echo("It stops without changing anything if a recording or the tray is running.")
        typer.echo(f"The result is added to {_update_log()}")
        return
    completed = subprocess.run(exec_argv, check=False)  # noqa: S603 - explicit argv list to resolved uv executable
    if completed.returncode != 0:
        typer.echo(f"Error: uv tool install exited with status {completed.returncode}.", err=True)
        raise typer.Exit(code=completed.returncode)
    typer.echo(f"Updated Scribe to {target_tag}.")
