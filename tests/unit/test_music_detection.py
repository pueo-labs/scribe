import builtins
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scribe.utils.music_detection import (
    MusicDetector,
    _compute_chroma_peak_ratio,
    _compute_spectral_flatness_numpy,
    detect_key_mode,
    is_music,
)


def _make_fake_librosa():
    module = ModuleType("librosa")

    def load_audio(_path, sr=22050):
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        return (0.15 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32), sr

    def onset_strength(y, sr):
        return np.tile(np.array([2.0, 0.1, 0.1, 0.1]), 16)

    def beat_track(onset_envelope, sr):
        return 120.0, np.array([1, 2, 3])

    def tempo_values(onset_envelope, sr, aggregate=None):
        return np.array([130.0])

    module.beat = SimpleNamespace(
        beat_track=beat_track,
    )
    # Strong A minor chord triad (A=9, C=0, E=4)
    chroma = np.full((12, 12), 0.05)
    chroma[9] = 1.0
    chroma[0] = 0.8
    chroma[4] = 0.7

    def chroma_cqt(y, sr):
        return chroma

    def rms_values(y):
        return np.array([[0.2, 0.4]])

    def spectral_centroid(y, sr):
        return np.array([[800.0]])

    def spectral_flatness(y):
        return np.array([[0.01]])

    def tempogram(onset_envelope, sr):
        arr = np.ones((32, 8))
        arr[4] = 20.0
        return arr

    def zero_crossing_rate(y):
        return np.array([[0.1]])

    def hpss(y):
        return np.array([0.6, 0.6]), np.array([0.3, 0.3])

    module.load = load_audio
    module.onset = SimpleNamespace(onset_strength=onset_strength)
    module.feature = SimpleNamespace(
        tempo=tempo_values,
        chroma_cqt=chroma_cqt,
        rms=rms_values,
        spectral_centroid=spectral_centroid,
        spectral_flatness=spectral_flatness,
        tempogram=tempogram,
        zero_crossing_rate=zero_crossing_rate,
    )
    module.effects = SimpleNamespace(hpss=hpss)
    return module


def test_music_detector_extracts_metadata_and_validates_music():
    detector = MusicDetector()
    fake_librosa = _make_fake_librosa()
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "librosa":
            return fake_librosa
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=fake_import):
        metadata = detector._extract_metadata(np.array([0.1, -0.1, 0.2, -0.2]), 22050, 12.3)

    assert metadata["tempo"] == 120.0
    assert metadata["key"] == "A minor"
    assert metadata["key_confidence"] > 0.6
    assert metadata["duration"] == 12.3
    assert "characteristics" in metadata

    validation_metadata = {
        "tempo": 120.0,
        "key": "A minor",
        "key_confidence": 0.85,
        "harmonic_ratio": 0.7,
        "percussive_ratio": 0.3,
        "spectral_centroid": 800.0,
        "technical": {
            "rms_energy": 0.2,
            "zero_crossing_rate": 0.1,
            "spectral_flatness": 0.01,
            "chroma_peak_ratio": 2.4,
            "tempogram_ratio": 18.0,
        },
    }

    is_music_result, confidence, reason = detector._validate_music(
        np.array([0.1, -0.1]), 22050, validation_metadata
    )
    assert is_music_result is True
    assert confidence == 1.0
    assert "Music detected" in reason

    not_music_result, _, reason = detector._validate_music(
        np.array([0.1, -0.1]),
        22050,
        {
            "tempo": 0,
            "key_confidence": 0.0,
            "harmonic_ratio": 0.0,
            "percussive_ratio": 0.0,
            "spectral_centroid": 0,
            "technical": {
                "rms_energy": 0.0,
                "zero_crossing_rate": 0.5,
                "spectral_flatness": 0.6,
                "chroma_peak_ratio": 1.0,
                "tempogram_ratio": 2.0,
            },
        },
    )
    assert not_music_result is False
    assert "Not music" in reason


def test_out_of_range_beat_track_uses_feature_tempo(monkeypatch):
    import sys

    librosa = _make_fake_librosa()
    librosa.beat.beat_track = Mock(return_value=(0.0, []))
    monkeypatch.setitem(sys.modules, "librosa", librosa)
    metadata = MusicDetector()._extract_metadata(np.zeros(16), 22050, 1.0)
    assert metadata["tempo"] == 130.0
    assert metadata["beat_count"] == 0


def test_music_detector_analyze_and_fallback_paths(tmp_path):
    detector = MusicDetector()
    fake_librosa = _make_fake_librosa()
    audio_path = tmp_path / "song.wav"
    audio_path.write_bytes(b"audio")

    expected_metadata = {
        "tempo": 120.0,
        "technical": {"rms_energy": 0.2, "zero_crossing_rate": 0.1},
        "harmonic_ratio": 0.3,
        "percussive_ratio": 0.3,
        "spectral_centroid": 800.0,
    }
    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "librosa":
            return fake_librosa
        return original_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        patch("scribe.utils.audio.get_audio_duration", return_value=12.3),
        patch.object(detector, "_extract_metadata", return_value=expected_metadata),
        patch.object(detector, "_validate_music", return_value=(True, 0.8, "Music detected")),
    ):
        result = detector.analyze_music(audio_path)

    assert result["is_music"] is True
    assert result["metadata"]["tempo"] == 120.0

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "librosa":
            raise ImportError("missing librosa")
        return original_import(name, *args, **kwargs)

    with (
        patch("builtins.__import__", side_effect=fake_import),
        patch("scribe.utils.audio.get_audio_duration", return_value=5.0),
    ):
        fallback = detector.analyze_music(audio_path)

    assert fallback["reason"] == "Music analysis unavailable (librosa not installed)"
    assert fallback["metadata"]["duration_formatted"] == "0:05"
    assert detector.is_music(audio_path)["reason"]

    with patch(
        "scribe.utils.music_detection.MusicDetector.is_music", return_value={"is_music": True}
    ):
        assert is_music(audio_path) is True


def _synthetic_chroma(pitch_weights: dict[int, float], frames: int = 24) -> np.ndarray:
    chroma = np.full((12, frames), 0.05, dtype=np.float64)
    for pitch_class, weight in pitch_weights.items():
        chroma[pitch_class] = weight
    return chroma


def test_krumhansl_key_mode_identifies_c_major_and_a_minor() -> None:
    """Issue #112: key detection reports both tonic and major/minor mode."""
    # C major progression tones (C=0, D=2, E=4, F=5, G=7, A=9, B=11; tonic/dominant strongest)
    c_major_chroma = _synthetic_chroma(
        {0: 1.0, 4: 0.75, 7: 0.85, 5: 0.55, 2: 0.4, 9: 0.4, 11: 0.35}
    )
    key_c, conf_c = detect_key_mode(c_major_chroma)
    assert key_c == "C major"
    assert conf_c >= 0.8

    # A minor progression tones (A=9, C=0, E=4, D=2, G=7, F=5, B=11)
    a_minor_chroma = _synthetic_chroma({9: 1.0, 0: 0.8, 4: 0.85, 2: 0.5, 5: 0.5, 7: 0.4, 11: 0.35})
    key_a, conf_a = detect_key_mode(a_minor_chroma)
    assert key_a == "A minor"
    assert conf_a >= 0.8

    # Flat/silent chroma degrades cleanly to Unknown.
    assert detect_key_mode(np.zeros((12, 8))) == ("Unknown", 0.0)


def test_music_gate_rejects_noise_hiss_and_speech_and_accepts_tonal_music() -> None:
    """Issue #112: white noise, brown noise, -60 dBFS hiss, and speech are rejected."""
    detector = MusicDetector()
    sr = 22050
    dur = 4.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)

    white = rng.standard_normal(len(t)).astype(np.float32)
    white = white / float(np.sqrt(np.mean(white**2))) * 0.1
    hiss = rng.standard_normal(len(t)).astype(np.float32)
    hiss = hiss / float(np.sqrt(np.mean(hiss**2))) * 0.001

    # C-major chord with 120 BPM beat
    chords = (
        np.sin(2 * np.pi * 261.63 * t)
        + np.sin(2 * np.pi * 329.63 * t)
        + np.sin(2 * np.pi * 392.0 * t)
    )
    beat_env = np.exp(-((t % 0.5) / 0.04))
    music = (0.3 * chords + 0.5 * beat_env * np.sin(2 * np.pi * 65.0 * t)).astype(np.float32)
    music = music / float(np.sqrt(np.mean(music**2))) * 0.15

    # Pure-NumPy spectral flatness separates broadband noise/hiss from tonal music.
    assert _compute_spectral_flatness_numpy(white) > 0.4
    assert _compute_spectral_flatness_numpy(hiss) > 0.4
    assert _compute_spectral_flatness_numpy(music) < 0.05

    cases = {
        "white_noise": (
            white,
            {
                "tempo": 123.0,
                "key_confidence": 0.35,
                "technical": {
                    "rms_energy": 0.1,
                    "zero_crossing_rate": 0.498,
                    "spectral_flatness": _compute_spectral_flatness_numpy(white),
                    "chroma_peak_ratio": 1.03,
                    "tempogram_ratio": 3.24,
                },
            },
            False,
        ),
        "brown_noise": (
            white,
            {
                "tempo": 123.0,
                "key_confidence": 0.38,
                "technical": {
                    "rms_energy": 0.1,
                    "zero_crossing_rate": 0.002,
                    "spectral_flatness": 0.001,
                    "chroma_peak_ratio": 1.30,
                    "tempogram_ratio": 3.25,
                },
            },
            False,
        ),
        "hiss_minus_60_dbfs": (
            hiss,
            {
                "tempo": 117.0,
                "key_confidence": 0.53,
                "technical": {
                    "rms_energy": 0.001,
                    "zero_crossing_rate": 0.499,
                    "spectral_flatness": _compute_spectral_flatness_numpy(hiss),
                    "chroma_peak_ratio": 1.02,
                    "tempogram_ratio": 3.26,
                },
            },
            False,
        ),
        "voiced_speech": (
            music,
            {
                "tempo": 117.0,
                "key_confidence": 0.26,
                "technical": {
                    "rms_energy": 0.1,
                    "zero_crossing_rate": 0.004,
                    "spectral_flatness": 0.001,
                    "chroma_peak_ratio": 1.30,
                    "tempogram_ratio": 11.6,
                },
            },
            False,
        ),
        "tonal_chord_music": (
            music,
            {
                "tempo": 117.0,
                "key_confidence": 0.90,
                "technical": {
                    "rms_energy": 0.15,
                    "zero_crossing_rate": 0.042,
                    "spectral_flatness": _compute_spectral_flatness_numpy(music),
                    "chroma_peak_ratio": _compute_chroma_peak_ratio(
                        _synthetic_chroma({0: 1.0, 4: 0.8, 7: 0.85})
                    ),
                    "tempogram_ratio": 25.12,
                },
            },
            True,
        ),
    }

    indicator_names = (
        "has_energy",
        "low_spectral_flatness",
        "tonal_pitch_structure",
        "rhythmic_periodicity",
        "reasonable_zcr",
    )
    seen_true: set[str] = set()
    seen_false: set[str] = set()

    for name, (signal, meta, expected) in cases.items():
        accepted, _confidence, reason = detector._validate_music(signal, sr, meta)
        assert accepted is expected, f"{name}: expected {expected}, got {accepted} ({reason})"
        for ind in indicator_names:
            if ind in reason:
                seen_true.add(ind)
            else:
                seen_false.add(ind)

    # Every single indicator in the vote must be falsifiable (no tautological HPSS vote).
    assert seen_true == set(indicator_names)
    assert seen_false == set(indicator_names)
