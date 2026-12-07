"""
Music detection and analysis.

Distinguishes tonal or rhythmic music from silence, noise, hiss, and plain speech
using five non-tautological signal features, and estimates musical key and mode
with Krumhansl-Schmuckler 24-key chroma profile correlation.
"""

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from scribe.utils.logging import get_logger

logger = get_logger(__name__)

_PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

# Krumhansl-Schmuckler major and minor key profiles (Krumhansl, 1990).
_KRUMHANSL_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float64,
)
_KRUMHANSL_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float64,
)


def detect_key_mode(chroma: NDArray[Any]) -> tuple[str, float]:
    """Estimate musical key and mode (major/minor) via Krumhansl-Schmuckler correlation.

    Returns ``(key_label, correlation)`` where ``key_label`` is e.g. ``"C major"``
    or ``"A minor"``, or ``("Unknown", 0.0)`` when chroma energy is empty or flat.
    """
    arr = np.asarray(chroma, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 12 or arr.shape[1] == 0:
        return "Unknown", 0.0

    profile_vec = np.sum(arr, axis=1)
    if not np.all(np.isfinite(profile_vec)) or float(np.std(profile_vec)) <= 1e-12:
        return "Unknown", 0.0

    centered = profile_vec - float(np.mean(profile_vec))
    norm = float(np.linalg.norm(centered))
    if norm <= 1e-12:
        return "Unknown", 0.0

    best_corr = -2.0
    best_label = "Unknown"
    for shift, pitch in enumerate(_PITCH_CLASSES):
        for mode, template in (("major", _KRUMHANSL_MAJOR), ("minor", _KRUMHANSL_MINOR)):
            rotated = np.roll(template, shift)
            rot_centered = rotated - float(np.mean(rotated))
            rot_norm = float(np.linalg.norm(rot_centered))
            corr = float(np.dot(centered, rot_centered) / (norm * rot_norm))
            if corr > best_corr:
                best_corr = corr
                best_label = f"{pitch} {mode}"
    return best_label, round(best_corr, 3)


def _compute_chroma_peak_ratio(chroma: NDArray[Any]) -> float:
    """Measure pitch-class concentration (peak chroma bin divided by mean)."""
    arr = np.asarray(chroma, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 12 or arr.shape[1] == 0:
        return 0.0
    mean_bins = np.mean(arr, axis=1)
    avg = float(np.mean(mean_bins))
    if avg <= 1e-12 or not np.isfinite(avg):
        return 0.0
    return float(np.max(mean_bins) / avg)


def _compute_spectral_flatness_numpy(y: NDArray[Any]) -> float:
    """Compute median frame spectral flatness in pure NumPy (0 = tonal, 1 = white noise)."""
    samples = np.asarray(y, dtype=np.float64).reshape(-1)
    if samples.size == 0 or float(np.max(np.abs(samples))) <= 1e-12:
        return 1.0
    frame_len = min(2048, samples.size)
    hop = max(1, frame_len // 4)
    window = np.hanning(frame_len)
    flatness_values: list[float] = []
    for start in range(0, max(1, samples.size - frame_len + 1), hop):
        frame = samples[start : start + frame_len]
        if frame.size < frame_len:
            frame = np.pad(frame, (0, frame_len - frame.size))
        power = np.abs(np.fft.rfft(frame * window)) ** 2
        arith_mean = float(np.mean(power))
        if arith_mean <= 1e-20:
            continue
        geom_mean = float(np.exp(np.mean(np.log(np.maximum(power, 1e-20)))))
        flatness_values.append(geom_mean / arith_mean)
    if not flatness_values:
        return 1.0
    return float(np.median(flatness_values))


def _compute_onset_periodicity_numpy(onset_env: NDArray[Any]) -> float:
    """Fallback periodicity peak-to-mean ratio from onset autocorrelation."""
    env = np.asarray(onset_env, dtype=np.float64).reshape(-1)
    if env.size < 4:
        return 0.0
    centered = env - float(np.mean(env))
    if float(np.std(centered)) <= 1e-12:
        return 0.0
    ac = np.correlate(centered, centered, mode="full")[env.size - 1 :]
    if ac.size < 2 or ac[0] <= 1e-12:
        return 0.0
    ac_pos = np.maximum(ac[1:] / ac[0], 0.0)
    mean_val = float(np.mean(ac_pos))
    if mean_val <= 1e-12:
        return 0.0
    return float(np.max(ac_pos) / mean_val)


class MusicDetector:
    """
    Detects if audio contains music using signal analysis.

    Analyzes:
    - Energy levels (not silence)
    - Spectral features (has frequency content)
    - Rhythm/beat presence (periodic patterns)
    - Harmonic content (musical vs noise)
    """

    def __init__(self) -> None:
        """Initialize music detector."""
        pass

    def analyze_music(self, audio_path: Path) -> dict[str, Any]:
        """
        Comprehensive music analysis including metadata extraction.

        Args:
            audio_path: Path to audio file

        Returns:
            Dict with:
                - is_music: bool
                - confidence: float (0-1)
                - reason: str (explanation)
                - metadata: dict (BPM, key, duration, etc.)
                - features: dict (technical analysis)
        """
        try:
            import librosa

            from scribe.utils.audio import get_audio_duration

            logger.info(f"Analyzing music: {audio_path.name}")

            # Load full audio for complete analysis
            y, loaded_sr = librosa.load(str(audio_path), sr=22050)
            sr = int(loaded_sr)
            duration = get_audio_duration(audio_path) or len(y) / sr

            # Extract music metadata
            metadata = self._extract_metadata(y, sr, duration)

            # Validate it's actually music
            is_music, confidence, reason = self._validate_music(y, sr, metadata)

            return {
                "is_music": is_music,
                "confidence": confidence,
                "reason": reason,
                "metadata": metadata,
                "features": metadata.get("technical", {}),
            }

        except ImportError:
            logger.warning("librosa not installed, skipping music analysis")
            return self._fallback_analysis(audio_path)
        except Exception as e:
            logger.warning(f"Music analysis failed: {e}")
            return self._fallback_analysis(audio_path)

    def _extract_metadata(self, y: NDArray[Any], sr: int, duration: float) -> dict[str, Any]:
        """Extract comprehensive music metadata."""
        import librosa

        metadata: dict[str, Any] = {}

        onset_env: NDArray[Any] | None = None
        tempogram_ratio = 0.0
        try:
            # 1. Tempo (BPM) and rhythmic periodicity
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
            # Modern librosa returns tempo as a 1-element array; coerce to a scalar
            # so the comparisons below do not raise "ambiguous truth value".
            tempo = float(np.atleast_1d(tempo)[0])

            # Validate tempo is reasonable
            if tempo > 0 and 40 <= tempo <= 220:
                metadata["tempo"] = round(float(tempo), 1)
                metadata["beat_count"] = len(beats)
            else:
                # Try alternative method with aggregation
                tempo_alt = librosa.feature.tempo(onset_envelope=onset_env, sr=sr, aggregate=None)
                if len(tempo_alt) > 0:
                    tempo = float(np.median(tempo_alt))
                    if 40 <= tempo <= 220:
                        metadata["tempo"] = round(tempo, 1)
                        metadata["beat_count"] = 0
                    else:
                        metadata["tempo"] = 0
                        metadata["beat_count"] = 0
                else:
                    metadata["tempo"] = 0
                    metadata["beat_count"] = 0

            tempogram_fn = getattr(librosa.feature, "tempogram", None)
            if callable(tempogram_fn):
                tg = tempogram_fn(onset_envelope=onset_env, sr=sr)
                tg_mean = np.mean(tg, axis=1)
                if len(tg_mean) > 1:
                    denom = float(np.mean(tg_mean[1:])) + 1e-12
                    tempogram_ratio = float(np.max(tg_mean[1:]) / denom)
            else:
                tempogram_ratio = _compute_onset_periodicity_numpy(onset_env)
        except Exception as e:
            logger.debug(f"Tempo detection failed: {e}")
            metadata["tempo"] = 0
            metadata["beat_count"] = 0

        chroma_peak_ratio = 0.0
        try:
            # 2. Key and mode detection via Krumhansl-Schmuckler 24-key profiles
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            key_label, key_confidence = detect_key_mode(chroma)
            metadata["key"] = key_label
            metadata["key_confidence"] = key_confidence
            chroma_peak_ratio = _compute_chroma_peak_ratio(chroma)
        except Exception as e:
            logger.debug(f"Key detection failed: {e}")
            metadata["key"] = "Unknown"
            metadata["key_confidence"] = 0.0

        # 3. Duration
        metadata["duration"] = round(duration, 1)
        metadata["duration_formatted"] = self._format_duration(duration)

        try:
            # 4. Energy and dynamics
            rms = librosa.feature.rms(y=y)
            metadata["energy"] = round(float(np.mean(rms)), 4)
            metadata["dynamic_range"] = round(float(np.max(rms) - np.min(rms)), 4)

            # 5. Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            metadata["spectral_centroid"] = round(float(np.mean(spectral_centroid)), 1)

            flatness_fn = getattr(librosa.feature, "spectral_flatness", None)
            if callable(flatness_fn):
                spectral_flatness = float(np.median(flatness_fn(y=y)))
            else:
                spectral_flatness = _compute_spectral_flatness_numpy(y)

            # 6. Harmonic/Percussive separation (descriptive characteristics only)
            harmonic, percussive = librosa.effects.hpss(y)
            harmonic_ratio = np.sum(np.abs(harmonic)) / (np.sum(np.abs(y)) + 1e-6)
            percussive_ratio = np.sum(np.abs(percussive)) / (np.sum(np.abs(y)) + 1e-6)

            metadata["harmonic_ratio"] = round(float(harmonic_ratio), 3)
            metadata["percussive_ratio"] = round(float(percussive_ratio), 3)

            # 7. Measurable characteristics (not genre guesses)
            characteristics: list[str] = []
            if percussive_ratio > 0.3:
                characteristics.append("percussion-heavy")
            if harmonic_ratio > 0.3:
                characteristics.append("melodic")
            metadata["characteristics"] = characteristics

            # Store technical features separately
            metadata["technical"] = {
                "sample_rate": sr,
                "samples": len(y),
                "rms_energy": float(np.sqrt(np.mean(y**2))),
                "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(y))),
                "spectral_flatness": round(spectral_flatness, 4),
                "chroma_peak_ratio": round(chroma_peak_ratio, 3),
                "tempogram_ratio": round(tempogram_ratio, 3),
            }
        except Exception as e:
            logger.debug(f"Feature extraction failed: {e}")
            # Set defaults
            metadata.setdefault("energy", 0)
            metadata.setdefault("spectral_centroid", 0)
            metadata.setdefault("harmonic_ratio", 0)
            metadata.setdefault("percussive_ratio", 0)
            metadata.setdefault("characteristics", [])
            metadata.setdefault("technical", {})

        return metadata

    def _validate_music(
        self, y: NDArray[Any], sr: int, metadata: dict[str, Any]
    ) -> tuple[bool, float, str]:
        """Validate that audio is actually music using non-tautological indicators."""
        technical = metadata.get("technical", {})
        rms_energy = float(technical.get("rms_energy", 0.0))
        tempo = float(metadata.get("tempo", 0.0))
        zcr = float(technical.get("zero_crossing_rate", 0.0))
        spectral_flatness = (
            float(technical["spectral_flatness"])
            if "spectral_flatness" in technical
            else _compute_spectral_flatness_numpy(y)
        )
        chroma_peak_ratio = float(technical.get("chroma_peak_ratio", 0.0))
        key_confidence = float(metadata.get("key_confidence", 0.0))
        tempogram_ratio = float(technical.get("tempogram_ratio", 0.0))

        # Five discriminative indicators; every indicator can fail on non-music audio.
        indicators: list[str] = []

        # 1. Above noise floor (rejects silence and -60 dBFS hiss at RMS ~0.001)
        if rms_energy > 0.005:
            indicators.append("has_energy")

        # 2. Tonal/structured spectrum rather than flat broadband noise
        if spectral_flatness < 0.25:
            indicators.append("low_spectral_flatness")

        # 3. Pitch-class concentration or Krumhansl-Schmuckler key match
        if chroma_peak_ratio >= 1.5 or key_confidence >= 0.6:
            indicators.append("tonal_pitch_structure")

        # 4. Periodic onset/beat structure (beat_track alone fires on white noise)
        if (40 <= tempo <= 220 and tempogram_ratio >= 6.0) or tempogram_ratio >= 15.0:
            indicators.append("rhythmic_periodicity")

        # 5. Reasonable zero crossing rate (between low-frequency rumble and hiss)
        if 0.01 < zcr < 0.3:
            indicators.append("reasonable_zcr")

        is_music = "has_energy" in indicators and len(indicators) >= 4
        confidence = len(indicators) / 5.0

        if is_music:
            reason = f"Music detected ({len(indicators)}/5 indicators: {', '.join(indicators)})"
        else:
            reason = f"Not music (only {len(indicators)}/5 indicators met)"

        return is_music, confidence, reason

    def _format_duration(self, seconds: float) -> str:
        """Format duration as MM:SS."""
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}:{secs:02d}"

    def _fallback_analysis(self, audio_path: Path) -> dict[str, Any]:
        """Fallback when librosa unavailable."""
        from scribe.utils.audio import get_audio_duration

        duration = get_audio_duration(audio_path)

        return {
            "is_music": True,
            "confidence": 0.5,
            "reason": "Music analysis unavailable (librosa not installed)",
            "metadata": {
                "duration": round(duration, 1) if duration else 0,
                "duration_formatted": self._format_duration(duration) if duration else "0:00",
            },
            "features": {},
        }

    def is_music(self, audio_path: Path) -> dict[str, Any]:
        """
        Quick music validation (delegates to analyze_music).

        Args:
            audio_path: Path to audio file

        Returns:
            Dict with is_music, confidence, reason, features
        """
        result = self.analyze_music(audio_path)
        return {
            "is_music": result["is_music"],
            "confidence": result["confidence"],
            "reason": result["reason"],
            "features": result.get("metadata", {}),
        }


def is_music(audio_path: Path) -> bool:
    """
    Quick check if audio contains music.

    Args:
        audio_path: Path to audio file

    Returns:
        True if music detected, False otherwise
    """
    detector = MusicDetector()
    result = detector.is_music(audio_path)
    return bool(result["is_music"])
