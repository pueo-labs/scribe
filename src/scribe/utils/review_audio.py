"""Stream source audio into an owned disk spool, keeping section reads bounded."""

import math
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import av
import numpy as np
from numpy.typing import NDArray
from rich.markup import escape

from scribe.exceptions import TranscriptionError
from scribe.utils.logging import console, get_logger
from scribe.utils.platform import get_ffmpeg_path

logger = get_logger(__name__)

SAMPLE_RATE = 16_000
LOUDNESS_FILTER = "dynaudnorm=f=250:g=15:m=30"
MAX_SECTION_SECONDS = 302.0
# The review pass reads the same file again; comparing long tracks twice is slow.
_separable: dict[str, list[int]] = {}


@dataclass(frozen=True)
class PreparedAudio:
    path: Path
    samples: int
    source_path: Path
    source_sha256: str
    even_loudness: bool = False

    @property
    def duration(self) -> float:
        return self.samples / SAMPLE_RATE

    def read(self, start: float, end: float) -> NDArray[np.float32]:
        if not 0 <= start < end <= self.duration + 1 / SAMPLE_RATE:
            raise ValueError("Invalid audio section bounds")
        if end - start > MAX_SECTION_SECONDS + 1 / SAMPLE_RATE:
            raise ValueError("Audio section exceeds bounded decoding limit")
        first = round(start * SAMPLE_RATE)
        count = min(round(end * SAMPLE_RATE), self.samples) - first
        with self.path.open("rb") as stream:
            stream.seek(first * 4)
            result = np.fromfile(stream, dtype="<f4", count=count)
        if result.size != count:
            raise TranscriptionError("Prepared audio changed during transcription")
        return result


def source_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _even_loudness(spool: Path, output: Path, samples: int) -> bool:
    """Even out loudness without moving anything on the timeline; False if unavailable.

    Whisper scales each section to its loudest moment, so a quiet speaker beside a
    loud one can be left out of the transcript.
    """
    ffmpeg = get_ffmpeg_path()
    if ffmpeg is None:
        logger.warning("FFmpeg not found; transcribing the original levels")
        return False
    pcm = ["-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1"]
    # Padding here and the cut below keep the exact length, so times still match the source.
    filters = f"{LOUDNESS_FILTER},aresample={SAMPLE_RATE},apad=whole_len={samples}"
    command = [str(ffmpeg), "-v", "error", "-nostdin", "-y", *pcm, "-i", str(spool)]
    command += ["-af", filters, *pcm, str(output)]
    try:
        subprocess.run(  # noqa: S603 - trusted local ffmpeg binary
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=max(300, samples / SAMPLE_RATE),
            check=True,
        )
        with output.open("r+b") as stream:
            stream.truncate(samples * 4)
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Could not even out loudness; transcribing original levels: %s", error)
        return False
    return True


def _decode(media: Path, spool: Path, max_seconds: float, track: int = 0) -> int:
    """Write one track to the spool on the media timeline and return its sample count."""
    samples = 0
    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
    with av.open(str(media), mode="r", metadata_errors="ignore") as container:
        with spool.open("wb") as stream:
            expected_time = 0.0
            origin = (container.start_time or 0) / av.time_base

            def write_values(values: NDArray[np.float32]) -> None:
                nonlocal samples
                samples += values.size
                if samples / SAMPLE_RATE > max_seconds:
                    raise TranscriptionError("Audio exceeds the configured duration limit")
                stream.write(values.astype("<f4", copy=False).tobytes())

            for frame in container.decode(audio=track):
                timestamp = float(frame.time) - origin if frame.time is not None else expected_time
                tolerance = max(1 / SAMPLE_RATE, float(getattr(frame, "time_base", None) or 0))
                delta = timestamp - expected_time
                if not math.isfinite(timestamp) or delta < -tolerance:
                    raise TranscriptionError(
                        "Audio has overlapping or invalid timestamps; source retained. "
                        "Create a continuous audio export explicitly before transcription."
                    )
                if delta > tolerance:
                    for normalized in resampler.resample(None):
                        write_values(
                            normalized.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                        )
                    gap = round(delta * SAMPLE_RATE)
                    expected_time += gap / SAMPLE_RATE
                    while gap:
                        count = min(gap, SAMPLE_RATE)
                        write_values(np.zeros(count, dtype=np.float32))
                        gap -= count
                    resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
                expected_time += frame.samples / frame.sample_rate
                frame.pts = None
                for normalized in resampler.resample(frame):
                    write_values(normalized.to_ndarray().reshape(-1).astype(np.float32, copy=False))
            for normalized in resampler.resample(None):
                write_values(normalized.to_ndarray().reshape(-1).astype(np.float32, copy=False))
    return samples


def _separate_tracks(
    source: Path, folder: Path, max_seconds: float, digest: str
) -> list[tuple[str, PreparedAudio]]:
    """Decode tracks that hold different voices apart; empty when they must be mixed."""
    from scribe.core.audio_tracks import audio_track_names, tracks_to_mix
    from scribe.core.track_separation import tracks_to_separate

    numbers = tracks_to_mix(source)
    if len(numbers) < 2:
        return []
    spools = [folder / f"track-{number}.f32" for number in numbers]
    try:
        longest = max(
            _decode(source, spool, max_seconds, number)
            for number, spool in zip(numbers, spools, strict=True)
        )
        for spool in spools:
            with spool.open("r+b") as stream:
                stream.truncate(longest * 4)
        prepared = [PreparedAudio(spool, longest, source.resolve(), digest) for spool in spools]
        names = audio_track_names(source, numbers)
        if digest not in _separable:
            console.print("[cyan]Checking whether the audio tracks hold different voices...[/cyan]")
            _separable[digest] = tracks_to_separate(prepared)
            if _separable[digest]:
                listed = ", ".join(names[index] for index in _separable[digest])
                console.print(f"[cyan]Transcribing these tracks apart: {escape(listed)}[/cyan]")
        chosen = _separable[digest]
    except (OSError, ValueError, TranscriptionError, av.FFmpegError) as error:
        logger.warning("Could not read tracks apart; transcribing their mix: %s", error)
        chosen, names = [], []
    for index, spool in enumerate(spools):
        if index not in chosen:
            spool.unlink(missing_ok=True)
    return [(names[index], prepared[index]) for index in chosen]


def _leveled(audio: PreparedAudio) -> PreparedAudio:
    output = audio.path.with_suffix(".leveled")
    if not _even_loudness(audio.path, output, audio.samples):
        return audio
    audio.path.unlink()
    return replace(audio, path=output, even_loudness=True)


@contextmanager
def prepare_recording(
    source: Path, max_seconds: float, *, even_loudness: bool = False, separate: bool = False
) -> Iterator[list[tuple[str | None, PreparedAudio]]]:
    """Decode mono 16 kHz PCM incrementally; only this context owns its spools.

    Yields one named entry per track when tracks hold different voices, and otherwise
    one unnamed entry: the only track, or a mix. The evidence hash is that of the source.
    """
    from scribe.core.audio_tracks import mix_recording_tracks

    before = source.stat()
    digest = source_hash(source)
    with TemporaryDirectory(prefix="scribe-review-") as directory:
        folder = Path(directory)
        tracks: list[tuple[str | None, PreparedAudio]] = []
        if separate:
            tracks.extend(_separate_tracks(source, folder, max_seconds, digest))
        if not tracks:
            spool, mixed = folder / "audio.f32", folder / "tracks.wav"
            decoded = mixed if mix_recording_tracks(source, mixed) else source
            samples = _decode(decoded, spool, max_seconds)
            tracks.append((None, PreparedAudio(spool, samples, source.resolve(), digest)))
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise TranscriptionError("Source audio changed while preparing review")
        if tracks[0][1].samples == 0 or tracks[0][1].duration > max_seconds:
            raise TranscriptionError("Source audio is empty or exceeds the duration limit")
        if even_loudness:
            tracks = [(name, _leveled(audio)) for name, audio in tracks]
        yield tracks


@contextmanager
def prepare_review_audio(
    source: Path, max_seconds: float, *, even_loudness: bool = False
) -> Iterator[PreparedAudio]:
    """One timeline for the whole source; separate recording tracks are mixed first."""
    with prepare_recording(source, max_seconds, even_loudness=even_loudness) as tracks:
        yield tracks[0][1]
