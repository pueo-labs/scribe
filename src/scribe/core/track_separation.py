"""Decide whether a recording's audio tracks hold different voices.

Transcribing tracks apart keeps people who talk at once and says who spoke. It is
only safe when no track also carries another one's sound: a call that leaks from
speakers into the microphone, or a full mix beside its parts, would be written twice.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

import numpy as np
from numpy.typing import NDArray

from scribe.utils.prepared_audio import SAMPLE_RATE, PreparedAudio

_WINDOW = 4 * SAMPLE_RATE
_HOP = _WINDOW // 2
_MAX_LAG = SAMPLE_RATE // 2
_CHUNK_WINDOWS = 150  # five minutes, so a path that changes mid-recording still shows
_AUDIBLE_RMS = 1e-5
# Measured on speech in issue #158: unrelated tracks scored at most 5.1. From 90 seconds
# up, leakage 6 to 50 dB down scored at least 5.5. Shorter recordings hid faint leakage.
_SHARED_SOUND_SCORE = 5.5
_MIN_SAMPLES = 90 * SAMPLE_RATE
_MIX_RESIDUAL = 0.2


def _window(audio: PreparedAudio, start: int) -> NDArray[np.float32]:
    values = audio.read(start / SAMPLE_RATE, (start + _WINDOW) / SAMPLE_RATE)
    return values


def _rms(values: NDArray[np.float32]) -> float:
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def _starts(samples: int) -> range:
    return range(0, max(0, samples - _WINDOW) + 1, _HOP)


def is_audible(audio: PreparedAudio) -> bool:
    return any(_rms(_window(audio, start)) >= _AUDIBLE_RMS for start in _starts(audio.samples))


def _whitened(values: NDArray[np.float32]) -> tuple[NDArray[np.complex128], NDArray[np.bool_]]:
    spectrum = np.fft.rfft(values * np.hanning(_WINDOW), 2 * _WINDOW)
    size = np.abs(spectrum)
    return spectrum / (size + 1e-12), size >= 1e-3 * size.max()


def shares_sound(first: PreparedAudio, second: PreparedAudio) -> bool:
    """Whether one track contains a delayed or quieter copy of the other.

    A phase-only correlation peaks at the delay of a copy however quiet it is. The
    delay is steady while speech changes, so adding windows up brings out faint copies.
    """
    total = np.zeros(2 * _MAX_LAG + 1)
    counted = 0

    def found() -> bool:
        return bool(counted and np.abs(total).max() > _SHARED_SOUND_SCORE * total.std())

    for start in _starts(min(first.samples, second.samples)):
        left, right = _window(first, start), _window(second, start)
        if min(_rms(left), _rms(right)) < _AUDIBLE_RMS:
            continue
        (left_phase, left_heard), (right_phase, right_heard) = _whitened(left), _whitened(right)
        phases = left_phase * np.conj(right_phase) * (left_heard & right_heard)
        correlation = np.fft.irfft(phases, 2 * _WINDOW)
        lags = np.concatenate((correlation[-_MAX_LAG:], correlation[: _MAX_LAG + 1]))
        spread = lags.std()
        if spread == 0:
            continue
        # One chance match must not decide alone, so each window has a bounded say.
        total += np.clip(lags / spread, -6, 6)
        counted += 1
        if counted == _CHUNK_WINDOWS:
            if found():
                return True
            total[:] = 0
            counted = 0
    return found()


def _is_mix_of(track: PreparedAudio, parts: Sequence[PreparedAudio]) -> bool:
    """Whether a track is only the sum of the others, so dropping it loses nothing."""
    size = len(parts)
    gram, target = np.zeros((size, size)), np.zeros(size)
    last = max(0, track.samples - _WINDOW)
    # The last window may overlap the one before, so the end is always checked.
    starts = sorted({*range(0, last + 1, _WINDOW), last})
    for start in starts:
        columns = np.stack([_window(part, start) for part in parts]).astype(np.float64)
        gram += columns @ columns.T
        target += columns @ _window(track, start).astype(np.float64)
    gains = np.linalg.lstsq(gram, target, rcond=None)[0]
    for start in starts:
        whole = _window(track, start).astype(np.float64)
        columns = np.stack([_window(part, start) for part in parts]).astype(np.float64)
        level = float(np.sqrt(np.mean(whole**2)))
        rest = float(np.sqrt(np.mean((whole - gains @ columns) ** 2)))
        if level >= _AUDIBLE_RMS * 10 and rest > _MIX_RESIDUAL * level:
            return False
    return True


def tracks_to_separate(tracks: Sequence[PreparedAudio]) -> list[int]:
    """Positions worth transcribing apart, or an empty list when a mix is safer."""
    if not tracks or min(track.samples for track in tracks) < _MIN_SAMPLES:
        return []
    audible = [index for index, track in enumerate(tracks) if is_audible(track)]
    if len(audible) < 2:
        return []
    shared = {
        pair for pair in combinations(audible, 2) if shares_sound(tracks[pair[0]], tracks[pair[1]])
    }
    if not shared:
        return audible
    for index in audible:
        rest = [other for other in audible if other != index]
        if (
            len(rest) > 1
            and not any(pair in shared for pair in combinations(rest, 2))
            and _is_mix_of(tracks[index], [tracks[other] for other in rest])
        ):
            return rest
    return []
