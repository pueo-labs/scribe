"""Resolve complete local verifier checkpoints before constructing an engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from scribe.exceptions import TranscriptionError

_REQUIRED_CHECKPOINT_FILES = ("model.bin", "config.json", "tokenizer.json")


def verifier_download_name(model: str) -> str:
    """Return the faster-whisper download key for a verifier model name."""
    return "turbo" if model == "large-v3-turbo" else model


def verifier_populate_command(model: str) -> str:
    """Return the explicit cache-population command documented in docs/ACOUSTIC_REVIEW.md."""
    download_key = verifier_download_name(model)
    return f"python -c 'from faster_whisper.utils import download_model; download_model(\"{download_key}\")'"


class VerifierNotCachedError(TranscriptionError):
    """Raised when the required local acoustic verifier checkpoint is not cached."""

    def __init__(self, model: str, reason: str | None = None) -> None:
        self.model = model
        self.populate_command = verifier_populate_command(model)
        detail = f" ({reason})" if reason else ""
        super().__init__(
            f"Acoustic review verifier '{model}' is not cached locally{detail}. "
            f"Populate it in Scribe's Python environment with: {self.populate_command}"
        )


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
        try:
            candidate = Path(download_model(verifier_download_name(model), local_files_only=True))
        except Exception as exc:
            exc_name = type(exc).__name__
            if exc_name == "LocalEntryNotFoundError" or isinstance(
                exc, FileNotFoundError | OSError
            ):
                raise VerifierNotCachedError(model) from exc
            raise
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
    except VerifierNotCachedError as exc:
        return VerifierCacheStatus(
            model=model,
            cached=False,
            path=None,
            populate_command=populate,
            reason=str(exc),
        )
    except Exception as exc:
        return VerifierCacheStatus(
            model=model,
            cached=False,
            path=None,
            populate_command=populate,
            reason=f"{type(exc).__name__}: {exc}",
        )
    return VerifierCacheStatus(
        model=model,
        cached=True,
        path=resolved,
        populate_command=populate,
    )
