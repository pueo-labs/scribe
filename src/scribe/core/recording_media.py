"""Media discovery, startup file-growth proof, stability wait, and finalization for OBS recordings.

Extracted from ``scribe.core.recorder`` behind typed lifecycle boundaries so
filesystem discovery, remux failure recovery, cross-device move fallbacks, and
media-retention invariants can be fault-tested independently of OBS WebSocket I/O.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from scribe.core.audio_tracks import track_name_options
from scribe.core.recording_policy import (
    assess_recording_file_stability,
    media_discovery_poll_interval,
    recording_media_candidate_dirs,
)
from scribe.exceptions import ProcessError
from scribe.paths import state_dir
from scribe.utils.platform import MEDIA_INPUT_OPTIONS, get_ffmpeg_path
from scribe.utils.safe_write import safe_copy

_SUBPROCESS_PROBE_ERRORS = (OSError, subprocess.SubprocessError)
_RECORDING_MEDIA_SUFFIXES = frozenset({".mp4", ".mkv"})


def private_obs_fallback_dir() -> Path:
    """Return a user-private fallback directory for OBS recordings (never shared /tmp)."""
    return state_dir() / "obs_recordings"


LOW_RECORDING_SPACE_GB = 5.0


def low_recording_space_warning(directory: str | Path) -> str | None:
    """Describe a drive that may fill during a recording, or return None.

    This only warns. The threshold matches the `scribe doctor` failure level, and
    an unreadable drive is left to the writable-folder check.
    """
    target = Path(directory)
    while not target.exists() and target.parent != target:
        target = target.parent
    try:
        free_gb = shutil.disk_usage(target).free / (1024**3)
    except OSError:
        return None
    if free_gb >= LOW_RECORDING_SPACE_GB:
        return None
    return (
        f"Low disk space: {free_gb:.1f} GB free for recordings in {directory}. OBS stops "
        "when the drive is full. Free some space or choose another output folder."
    )


def normalized_media_path(path: str | Path) -> str:
    """Normalize a media path for stable cross-platform identity checks."""
    return os.path.normcase(os.path.abspath(os.fspath(path)))


@dataclass(frozen=True)
class MediaIdentity:
    """File identity captured before Scribe moves, remuxes, or deletes a recording."""

    path: str
    device: int
    inode: int
    size: int
    digest: str


def capture_media_identity(path: str | Path) -> MediaIdentity:
    """Read device, inode, size, and a content sample for ``path``."""
    target = Path(path)
    info = os.stat(target, follow_symlinks=False)
    return MediaIdentity(
        path=str(target),
        device=int(info.st_dev),
        inode=int(info.st_ino),
        size=int(info.st_size),
        digest=_media_digest(target, int(info.st_size)),
    )


def media_identity_matches(identity: MediaIdentity) -> bool:
    """Return True when ``identity.path`` is still the same bytestream."""
    try:
        current = capture_media_identity(identity.path)
    except OSError:
        return False
    return (
        current.device == identity.device
        and current.inode == identity.inode
        and current.size == identity.size
        and current.digest == identity.digest
    )


def refresh_media_identity(identity: MediaIdentity) -> MediaIdentity:
    """Re-read a selected recording after OBS finished writing it.

    OBS can append its last packets and index between selection and the stable-file
    check. The size and content may change in that window, the file itself may not.
    """
    current = capture_media_identity(identity.path)
    if (current.device, current.inode) != (identity.device, identity.inode):
        raise ProcessError(
            "The recording was replaced by another file before Scribe could move it, "
            f"so the file was left untouched: {identity.path}."
        )
    return current


def _media_digest(path: Path, size: int) -> str:
    """Hash the ends of a recording without reading a multi-gigabyte file whole."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        head = handle.read(65536)
        hasher.update(head)
        if size > len(head):
            handle.seek(max(len(head), size - 65536))
            hasher.update(handle.read(65536))
    hasher.update(str(size).encode("ascii"))
    return hasher.hexdigest()


def _fresh_media_file(path: Path, start_ts: float, exclude: set[str]) -> bool:
    """Return True for a non-link MP4/MKV that appeared for this session."""
    if path.is_symlink() or not path.is_file():
        return False
    if path.suffix.lower() not in _RECORDING_MEDIA_SUFFIXES:
        return False
    if normalized_media_path(path) in exclude:
        return False
    try:
        modified = path.stat().st_mtime
    except OSError:
        return False
    return modified >= start_ts - 5


def _fresh_media_in(directories: Sequence[Path], start_ts: float, exclude: set[str]) -> list[Path]:
    """List fresh MP4/MKV files in ``directories``, ignoring unreadable folders."""
    found: list[Path] = []
    seen: set[str] = set()
    for directory in directories:
        if not directory.exists():
            continue
        try:
            entries = tuple(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            key = normalized_media_path(entry)
            if key in seen or not _fresh_media_file(entry, start_ts, exclude):
                continue
            seen.add(key)
            found.append(entry)
    return found


def _name_pattern(path: Path) -> tuple[str, str]:
    """The folder and name of an OBS file without its date, time, or copy number."""
    stem = re.sub(r" \(\d+\)$", "", path.stem)
    return normalized_media_path(path.parent), re.sub(r"\d", "0", stem).casefold()


def other_new_media(
    media: str, directory: str | Path, start_ts: float, exclude: set[str]
) -> list[Path]:
    """List other videos that appeared during this recording, oldest first."""
    chosen = Path(media)
    found = _fresh_media_in([Path(directory), chosen.parent], start_ts, exclude)
    others = [path for path in found if path.stem.casefold() != chosen.stem.casefold()]
    return sorted(others, key=lambda path: path.stat().st_mtime)


def split_recording_parts(
    media: str,
    confirmed_path: str | None,
    directory: str | Path,
    start_ts: float,
    exclude: set[str],
) -> list[Path]:
    """List every part when OBS split a recording, or nothing when it is one file.

    OBS reports only the last part when it stops. The file Scribe saw growing at the
    start is then a different one. OBS may change the container but not the name. All
    parts sit in one folder under one name pattern, so another program's file does not
    count.
    """
    if not confirmed_path:
        return []
    first, last = Path(confirmed_path), Path(media)
    same = first.stem.casefold() == last.stem.casefold()
    if (
        same
        or _name_pattern(first) != _name_pattern(last)
        or not _fresh_media_file(first, start_ts, exclude)
    ):
        return []
    found = {
        normalized_media_path(part): part
        for part in [
            first,
            *(
                part
                for part in _fresh_media_in([Path(directory), last.parent], start_ts, exclude)
                if _name_pattern(part) == _name_pattern(last)
            ),
            last,
        ]
    }
    return sorted(found.values(), key=lambda part: part.stat().st_mtime)


def select_recording_media(
    *,
    reported_path: str | None,
    primary_dir: str | Path,
    start_ts: float,
    confirmed_path: str | None = None,
    exclude: set[str] | None = None,
    candidate_dirs: Sequence[Path] | None = None,
) -> tuple[str, str, MediaIdentity]:
    """Choose the one capture Scribe may move.

    A usable path reported by OBS wins even when a newer file sits in another
    folder. An empty report may use the file Scribe already saw growing, or the
    single fresh file in the candidate folders. A wrong format, a partial path,
    or more than one fresh file leaves every file in place.
    """
    excluded = exclude or set()
    reported = (reported_path or "").strip()
    if reported:
        named = Path(reported)
        try:
            named_exists = named.exists()
        except OSError:
            named_exists = False
        if (
            named_exists
            and not named.is_symlink()
            and named.is_file()
            and named.suffix.lower() not in _RECORDING_MEDIA_SUFFIXES
        ):
            raise ProcessError(
                "OBS reported a file that is not an MP4 or MKV, so Scribe left "
                f"every recording untouched: {named}. Set OBS Settings -> Output "
                "-> Recording Format to mp4 or mkv."
            )
        if _fresh_media_file(named, start_ts, excluded):
            identity = capture_media_identity(named)
            return str(named), named.suffix.lower(), identity
        raise ProcessError(
            "OBS reported a recording path that is not a fresh MP4 or MKV, so "
            f"Scribe left every other file untouched: {reported}. The report was "
            "partial or pointed at a file from outside this session."
        )

    confirmed = (confirmed_path or "").strip()
    if confirmed:
        # Growth proof already chose this file. Do not drop it because a later
        # snapshot or clock skew would call it pre-existing.
        chosen = Path(confirmed)
        try:
            named_media = (
                not chosen.is_symlink()
                and chosen.is_file()
                and chosen.suffix.lower() in _RECORDING_MEDIA_SUFFIXES
            )
        except OSError:
            named_media = False
        if named_media:
            identity = capture_media_identity(chosen)
            return str(chosen), chosen.suffix.lower(), identity

    directories = (
        tuple(candidate_dirs)
        if candidate_dirs is not None
        else recording_media_candidate_dirs(
            primary_dir,
            temp_obs_dir=private_obs_fallback_dir(),
        )
    )
    fresh = _fresh_media_in(directories, start_ts, excluded)
    if len(fresh) == 1:
        chosen = fresh[0]
        identity = capture_media_identity(chosen)
        return str(chosen), chosen.suffix.lower(), identity
    if len(fresh) > 1:
        listed = ", ".join(str(path) for path in fresh)
        raise ProcessError(
            "More than one fresh recording file matches this session, and OBS "
            f"did not name one, so Scribe left all of them untouched: {listed}."
        )
    searched = ", ".join(str(path) for path in directories)
    raise ProcessError(
        "Could not locate recorded media after stopping OBS. "
        f"Searched: {searched}. OBS may be saving to a different folder - check "
        "OBS Settings -> Output -> Recording Path."
    )


def usable_reported_media(path: str | None, start_ts: float) -> tuple[str, str] | None:
    """Return an OBS-reported output path when it is a fresh real MP4/MKV file."""
    if not path:
        return None
    candidate = Path(path)
    try:
        if not candidate.is_file() or candidate.stat().st_mtime < start_ts - 5:
            return None
    except OSError:
        return None
    suffix = candidate.suffix.lower()
    if suffix not in _RECORDING_MEDIA_SUFFIXES:
        return None
    return str(candidate), suffix


def newest_media_since(dir_path: str, since_ts: float) -> tuple[str | None, str | None]:
    """Find the newest MP4 and MKV files modified since ``since_ts`` (with 5 s clock slack)."""
    best_mp4: tuple[str | None, float] = (None, -1.0)
    best_mkv: tuple[str | None, float] = (None, -1.0)

    try:
        entries = os.listdir(dir_path)
    except OSError:
        return None, None

    for name in entries:
        lower = name.lower()
        if not (lower.endswith(".mp4") or lower.endswith(".mkv")):
            continue

        full_path = os.path.join(dir_path, name)
        if os.path.islink(full_path):
            continue
        try:
            # Use mtime: getctime on Linux is inode change time, not creation time.
            mtime = os.path.getmtime(full_path)
        except OSError:
            continue

        if mtime >= since_ts - 5:
            if lower.endswith(".mp4") and mtime > best_mp4[1]:
                best_mp4 = (full_path, mtime)
            if lower.endswith(".mkv") and mtime > best_mkv[1]:
                best_mkv = (full_path, mtime)

    return best_mp4[0], best_mkv[0]


def recording_media_snapshot(
    primary_dir: str | Path,
    *,
    temp_obs_dir: Path | None = None,
) -> set[str]:
    """Snapshot existing MP4/MKV files so pre-existing captures cannot prove a new one."""
    snapshot: set[str] = set()
    for directory in recording_media_candidate_dirs(
        primary_dir,
        temp_obs_dir=temp_obs_dir or private_obs_fallback_dir(),
    ):
        try:
            entries = tuple(directory.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.suffix.lower() in _RECORDING_MEDIA_SUFFIXES:
                snapshot.add(normalized_media_path(entry))
    return snapshot


def confirm_recording_file_progress(
    primary_dir: str,
    start_ts: float,
    *,
    timeout: float,
    stop_event: threading.Event | None = None,
    exclude: set[str] | None = None,
    newest_media_fn: Callable[[str, float], tuple[str | None, str | None]] = newest_media_since,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
    logger: logging.Logger | None = None,
) -> tuple[str, str] | None:
    """Confirm that a fresh, non-excluded OBS media file exists and strictly grows."""
    candidate_dirs = recording_media_candidate_dirs(
        primary_dir,
        temp_obs_dir=private_obs_fallback_dir(),
    )
    excluded = exclude or set()
    sizes: dict[str, int] = {}
    deadline = monotonic_fn() + max(0.0, timeout)
    attempt = 0

    while monotonic_fn() < deadline:
        if stop_event is not None and stop_event.is_set():
            return None
        for directory in candidate_dirs:
            if not directory.exists():
                continue
            mp4, mkv = newest_media_fn(str(directory), start_ts)
            for path, ext in ((mp4, ".mp4"), (mkv, ".mkv")):
                if path is None or normalized_media_path(path) in excluded:
                    continue
                try:
                    size = os.path.getsize(path)
                except OSError:
                    continue
                previous = sizes.get(path)
                sizes[path] = size
                if previous is not None and size > previous:
                    if logger is not None:
                        logger.info("Confirmed growing OBS media file: %s", path)
                    return path, ext
        sleep_fn(media_discovery_poll_interval(attempt, base=0.2, max_interval=1.0))
        attempt += 1
    return None


def discover_recorded_media(
    primary_dir: str,
    start_ts: float,
    *,
    phase_value: str,
    max_attempts: int = 30,
    exclude: set[str] | None = None,
    newest_media_fn: Callable[[str, float], tuple[str | None, str | None]] = newest_media_since,
    sleep_fn: Callable[[float], None] = time.sleep,
    logger: logging.Logger | None = None,
) -> tuple[str, str]:
    """Search adaptive candidate folders for media written after ``start_ts``."""
    temp_obs = private_obs_fallback_dir()
    candidate_dirs = recording_media_candidate_dirs(primary_dir, temp_obs_dir=temp_obs)
    searched = ", ".join(str(path) for path in candidate_dirs)
    excluded = exclude or set()

    for attempt in range(max_attempts):
        for directory in candidate_dirs:
            if not directory.exists():
                continue
            mp4, mkv = newest_media_fn(str(directory), start_ts)
            media = next(
                (
                    path
                    for path in (mp4, mkv)
                    if path is not None and normalized_media_path(path) not in excluded
                ),
                None,
            )
            if media:
                ext = Path(media).suffix.lower()
                if logger is not None:
                    logger.info(
                        "Located recorded media in %s after %d discovery attempt(s)",
                        directory,
                        attempt + 1,
                    )
                return media, ext
        sleep_fn(media_discovery_poll_interval(attempt))

    raise ProcessError(
        "Could not locate recorded media after stopping OBS. "
        f"Searched: {searched}. OBS may be saving to a different folder - check "
        "OBS Settings -> Output -> Recording Path.",
        context={
            "primary_dir": primary_dir,
            "phase": phase_value,
            "attempts": max_attempts,
        },
    )


def wait_until_file_finalized(
    path: str,
    *,
    idle_seconds: float = 3.0,
    max_wait: float = 600.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    logger: logging.Logger | None = None,
    warn_timeout: Callable[[str], None] | None = None,
) -> bool:
    """Wait until a recorded media file stops growing for ``idle_seconds``.

    Returns False if the file never stabilizes within ``max_wait``. Callers must
    leave an unstable file in place because moving it can corrupt active capture.
    """
    previous_size: int | None = None
    stable = 0.0
    waited = 0.0

    while waited < max_wait:
        try:
            size = os.path.getsize(path)
        except FileNotFoundError:
            sleep_fn(0.5)
            waited += 0.5
            continue

        assessment = assess_recording_file_stability(size, previous_size, min_bytes=1)
        if assessment.ready:
            stable += 0.5
            if stable >= idle_seconds:
                return True
        else:
            stable = 0.0
        previous_size = size

        sleep_fn(0.5)
        waited += 0.5

    if logger is not None:
        logger.warning("File finalization timed out after %ss: %s", max_wait, path)
    if warn_timeout is not None:
        warn_timeout(
            f"[yellow]Warning: recording file may still be writing (waited {int(max_wait)}s)[/yellow]"
        )
    return False


def safe_recording_filename(label: str, ts: float, ext: str = ".mp4") -> str:
    """Generate a filesystem-safe recording filename with local timestamp."""
    base = "".join(c for c in label if c not in r'<>:"/\|?*').strip() or "Recording"
    dt = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime(ts))
    return f"{base}_{dt}{ext}"


def remux_mkv_to_mp4(
    mkv_path: str,
    mp4_path: str,
    *,
    ffmpeg_path_fn: Callable[[], Path | None] = get_ffmpeg_path,
    run_fn: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
    logger: logging.Logger | None = None,
) -> bool:
    """Remux MKV to MP4 with stream copy under a bounded timeout."""
    ffmpeg_path = ffmpeg_path_fn()
    if not ffmpeg_path:
        if logger is not None:
            logger.warning("FFmpeg not found - cannot remux MKV to MP4")
        return False

    try:
        # Without -map, FFmpeg keeps one audio stream and exits 0. OBS writes one
        # stream per enabled track, and the MKV is removed after this succeeds.
        cmd = [str(ffmpeg_path), "-y", *MEDIA_INPUT_OPTIONS, "-i", mkv_path]
        cmd += ["-map", "0", "-c", "copy"]
        cmd += [*track_name_options(Path(mkv_path)), mp4_path]
        result = run_fn(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=600,
        )
        if result.returncode != 0:
            stderr_tail = (result.stderr or b"")[-500:].decode("utf-8", errors="replace")
            if logger is not None:
                logger.warning("FFmpeg remux failed (exit %s): %s", result.returncode, stderr_tail)
            return False
        return os.path.isfile(mp4_path) and os.path.getsize(mp4_path) > 0
    except subprocess.TimeoutExpired:
        if logger is not None:
            logger.warning("FFmpeg remux timed out; keeping the original MKV")
        return False
    except _SUBPROCESS_PROBE_ERRORS as exc:
        if logger is not None:
            logger.warning("FFmpeg remux exception: %s", exc)
        return False


def ensure_dir_writable(path: Path) -> Path:
    """Ensure ``path`` exists and passes an atomic probe write/unlink check."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    probe = target / f".write_test_{uuid.uuid4().hex}.tmp"
    try:
        probe.write_bytes(b".")
        probe.unlink()
    except OSError as exc:
        raise ProcessError(f"Directory not writable: {target}. Reason: {exc}") from exc
    return target


def _require_same_media(path: str, identity: MediaIdentity | None) -> None:
    """Refuse to move or delete a recording whose bytes no longer match."""
    if identity is None:
        return
    if normalized_media_path(path) != normalized_media_path(identity.path):
        raise ProcessError(
            "Scribe refused to move a different file from the one it identified: "
            f"{path}. The original was left untouched: {identity.path}."
        )
    if not media_identity_matches(identity):
        raise ProcessError(
            "The recording changed before Scribe could move it, so the file was "
            f"left untouched: {identity.path}."
        )


def finalize_recording_media(
    media_path: str | Path,
    ext: str,
    meeting_name: str,
    start_ts: float,
    output_folder: Path,
    *,
    identity: MediaIdentity | None = None,
    ffmpeg_path_fn: Callable[[], Path | None] = get_ffmpeg_path,
    remux_fn: Callable[[str, str], bool] | None = None,
    safe_filename_fn: Callable[[str, float, str], str] = safe_recording_filename,
    ensure_writable_fn: Callable[[Path], Path] = ensure_dir_writable,
    notify_fn: Callable[[str], None] | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Remux MKV when safe, then move or copy the recording into ``output_folder``."""
    src_path = str(media_path)
    _require_same_media(src_path, identity)
    target_ext = ".mp4"

    if ext == ".mkv":
        if notify_fn is not None:
            notify_fn("[cyan]Converting MKV to MP4...[/cyan]")
        ffmpeg_path = ffmpeg_path_fn()
        if ffmpeg_path:
            tmp_mp4 = Path(src_path).parent / safe_filename_fn(meeting_name, start_ts, ".mp4")
            remux_ok = (
                remux_fn(src_path, str(tmp_mp4))
                if remux_fn is not None
                else remux_mkv_to_mp4(
                    src_path,
                    str(tmp_mp4),
                    ffmpeg_path_fn=lambda: ffmpeg_path,
                    logger=logger,
                )
            )
            if remux_ok:
                try:
                    _require_same_media(str(media_path), identity)
                except ProcessError:
                    with suppress(OSError):
                        tmp_mp4.unlink(missing_ok=True)
                    raise
                with suppress(Exception):
                    os.remove(str(media_path))
                src_path = str(tmp_mp4)
                if logger is not None:
                    logger.info("MKV to MP4 conversion complete")
            else:
                with suppress(OSError):
                    tmp_mp4.unlink(missing_ok=True)
                target_ext = ".mkv"
                if notify_fn is not None:
                    notify_fn("[yellow]Conversion failed, keeping MKV format[/yellow]")
        else:
            target_ext = ".mkv"
            if notify_fn is not None:
                notify_fn("[yellow]FFmpeg not found, keeping MKV format[/yellow]")

    final_name = safe_filename_fn(meeting_name, start_ts, target_ext)
    final_path = output_folder / final_name

    try:
        if Path(src_path).parent != output_folder:
            ensure_writable_fn(output_folder)

        if normalized_media_path(src_path) != normalized_media_path(final_path):
            if identity is not None and normalized_media_path(src_path) == normalized_media_path(
                identity.path
            ):
                _require_same_media(src_path, identity)
            try:
                os.replace(src_path, str(final_path))
            except OSError:
                # A full destination disk must not leave a truncated file under the final name.
                safe_copy(src_path, final_path)
                with suppress(OSError):
                    os.remove(src_path)
    except OSError as exc:
        raise ProcessError(
            f"Failed to place final file: {exc}. The recording was kept at: {src_path}"
        ) from exc

    if logger is not None:
        logger.info("Recording saved: %s", final_path)
    return final_path
