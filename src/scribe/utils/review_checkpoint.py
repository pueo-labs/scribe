"""Resolve complete local verifier checkpoints before constructing an engine."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from scribe.exceptions import TranscriptionError

_REQUIRED_CHECKPOINT_FILES = ("model.bin", "config.json", "tokenizer.json")


def verifier_download_name(model: str) -> str:
    """Return the faster-whisper download key for a verifier model name."""
    return "turbo" if model == "large-v3-turbo" else model


def _quote_interpreter(executable: str) -> str:
    """Quote an interpreter path for cmd, PowerShell, and POSIX shells."""
    return '"' + executable.replace('"', "") + '"'


def verifier_populate_command(model: str) -> str:
    """Return a cache command for the interpreter that is running Scribe.

    ``uv tool install`` puts faster-whisper in that interpreter. A bare ``python``
    on ``PATH`` is often a different environment.
    """
    download_key = verifier_download_name(model)
    executable = _quote_interpreter(sys.executable)
    return (
        f'{executable} -c "import scribe; from faster_whisper.utils import download_model; '
        f"download_model('{download_key}')\""
    )


class VerifierNotCachedError(TranscriptionError):
    """Raised when a local acoustic verifier checkpoint is missing or incomplete."""

    def __init__(self, model: str, reason: str | None = None) -> None:
        self.model = model
        self.populate_command = verifier_populate_command(model)
        detail = f" ({reason})" if reason else ""
        super().__init__(
            f"Acoustic review verifier '{model}' is not cached locally{detail}. "
            f"Populate it with Scribe's interpreter: {self.populate_command}"
        )


def is_missing_cache_error(error: BaseException) -> bool:
    """Return True when ``error`` indicates a missing or incomplete local verifier cache."""
    if isinstance(error, VerifierNotCachedError):
        return True
    exc_name = type(error).__name__
    if exc_name == "LocalEntryNotFoundError":
        return True
    if isinstance(error, FileNotFoundError):
        return True
    text = str(error).lower()
    return "cached snapshot" in text or "local_files_only" in text


@dataclass(frozen=True)
class VerifierCacheStatus:
    """Result of checking whether a local verifier checkpoint is cached."""

    model: str
    cached: bool
    path: Path | None
    populate_command: str
    reason: str | None = None


def resolve_cached_checkpoint(model: str) -> Path:
    """Require a local tokenizer too; the runtime's tokenizer fallback can download."""
    from faster_whisper.utils import download_model

    candidate = Path(model).expanduser()
    if not candidate.is_dir():
        candidate = Path(download_model(verifier_download_name(model), local_files_only=True))
    missing = [name for name in _REQUIRED_CHECKPOINT_FILES if not (candidate / name).is_file()]
    if missing:
        raise VerifierNotCachedError(
            model, reason="incomplete checkpoint; missing " + ", ".join(missing)
        )
    return candidate.resolve()


def verifier_cache_status(model: str) -> VerifierCacheStatus:
    """Check whether ``model`` is locally cached without triggering any network access."""
    populate = verifier_populate_command(model)
    try:
        resolved = resolve_cached_checkpoint(model)
    except Exception as exc:
        reason = (
            f"Verifier '{model}' is not cached locally."
            if is_missing_cache_error(exc) and not isinstance(exc, VerifierNotCachedError)
            else str(exc)
        )
        return VerifierCacheStatus(
            model=model,
            cached=False,
            path=None,
            populate_command=populate,
            reason=reason,
        )
    return VerifierCacheStatus(
        model=model,
        cached=True,
        path=resolved,
        populate_command=populate,
    )
