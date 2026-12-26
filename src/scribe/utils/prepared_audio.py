"""Decoded mono audio on disk, read one bounded section at a time."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from scribe.exceptions import TranscriptionError

SAMPLE_RATE = 16_000
MAX_SECTION_SECONDS = 302.0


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
