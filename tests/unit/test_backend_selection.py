"""Tests for the hardware-to-backend selection rule (core/backends/registry.py)."""

from unittest.mock import patch

from hypothesis import given
from hypothesis import strategies as st

from scribe.core.backends import (
    CPU,
    FASTER_WHISPER,
    MLX,
    VALID_BACKENDS,
    WHISPERCPP,
    HardwareInfo,
    backend_availability,
    build_backend,
    select_backend,
)
from scribe.core.backends.faster_whisper import FasterWhisperBackend
from scribe.core.backends.mlx import MLXWhisperBackend
from scribe.core.backends.whispercpp import WhisperCppBackend

ALL_AVAILABLE = dict.fromkeys(VALID_BACKENDS, True)
NONE_AVAILABLE = dict.fromkeys(VALID_BACKENDS, False)


def _hw(vendor: str) -> HardwareInfo:
    return HardwareInfo(vendor=vendor, memory_gb=16.0, accelerator_name=vendor)


def test_nvidia_uses_faster_whisper():
    assert select_backend(_hw("nvidia"), available=ALL_AVAILABLE) == FASTER_WHISPER


def test_apple_prefers_mlx_then_whispercpp_then_cpu():
    assert select_backend(_hw("apple"), available=ALL_AVAILABLE) == MLX
    assert select_backend(_hw("apple"), available={**ALL_AVAILABLE, MLX: False}) == WHISPERCPP
    assert (
        select_backend(_hw("apple"), available={**ALL_AVAILABLE, MLX: False, WHISPERCPP: False})
        == CPU
    )


def test_amd_and_intel_prefer_whispercpp_then_cpu():
    for vendor in ("amd", "intel"):
        assert select_backend(_hw(vendor), available=ALL_AVAILABLE) == WHISPERCPP
        assert select_backend(_hw(vendor), available={**ALL_AVAILABLE, WHISPERCPP: False}) == CPU


def test_cpu_vendor_always_cpu():
    assert select_backend(_hw("cpu"), available=ALL_AVAILABLE) == CPU


def test_valid_available_override_wins():
    # Force whisper.cpp on an NVIDIA box.
    assert (
        select_backend(_hw("nvidia"), override="whispercpp", available=ALL_AVAILABLE) == WHISPERCPP
    )


def test_override_ignored_when_unavailable_or_unknown():
    # Unavailable override falls back to the vendor preference.
    assert (
        select_backend(_hw("nvidia"), override="mlx", available={**ALL_AVAILABLE, MLX: False})
        == FASTER_WHISPER
    )
    # Unknown override is ignored.
    assert select_backend(_hw("nvidia"), override="banana", available=ALL_AVAILABLE) == (
        FASTER_WHISPER
    )
    # "auto" and empty mean "pick for me".
    assert select_backend(_hw("apple"), override="auto", available=ALL_AVAILABLE) == MLX
    assert select_backend(_hw("apple"), override="", available=ALL_AVAILABLE) == MLX


def test_falls_back_to_cpu_when_nothing_available():
    for vendor in ("nvidia", "apple", "amd", "intel", "cpu"):
        assert select_backend(_hw(vendor), available=NONE_AVAILABLE) == CPU


@given(
    vendor=st.sampled_from(["nvidia", "apple", "amd", "intel", "cpu"]),
    override=st.sampled_from([None, "auto", "mlx", "whispercpp", "faster-whisper", "cpu", "x"]),
    avail=st.fixed_dictionaries({name: st.booleans() for name in VALID_BACKENDS}),
)
def test_selection_is_total_and_deterministic(vendor, override, avail):
    hw = _hw(vendor)
    result = select_backend(hw, override=override, available=avail)
    # Always names a known backend, never raises.
    assert result in VALID_BACKENDS
    # Deterministic for identical inputs.
    assert select_backend(hw, override=override, available=avail) == result
    # If a usable override was given, it is honored.
    norm = (override or "").strip().lower()
    if norm in VALID_BACKENDS and avail.get(norm, False):
        assert result == norm


def test_override_normalization_and_default_keywords():
    assert (
        select_backend(_hw("nvidia"), override="  WHISPERCPP  ", available=ALL_AVAILABLE)
        == WHISPERCPP
    )
    assert select_backend(_hw("apple"), override="  DEFAULT ", available=ALL_AVAILABLE) == MLX
    assert select_backend(_hw("apple"), override="  AUTO ", available=ALL_AVAILABLE) == MLX
    assert select_backend(_hw("nvidia"), override="  ", available=ALL_AVAILABLE) == FASTER_WHISPER


def test_select_backend_uses_live_availability_and_handles_missing_keys():
    with patch(
        "scribe.core.backends.registry.backend_availability",
        return_value={FASTER_WHISPER: True, MLX: False, WHISPERCPP: True, CPU: True},
    ) as avail_probe:
        assert select_backend(_hw("amd")) == WHISPERCPP
    avail_probe.assert_called_once()

    # Partial availability dict without all keys must default missing entries to False.
    assert select_backend(_hw("nvidia"), override="mlx", available={}) == CPU
    assert select_backend(_hw("apple"), available={WHISPERCPP: True}) == WHISPERCPP

    # Unknown vendor falls through cleanly to CPU.
    unknown_hw = HardwareInfo(vendor="unknown", memory_gb=0.0, accelerator_name=None)  # type: ignore[arg-type]
    assert select_backend(unknown_hw, available=ALL_AVAILABLE) == CPU


def test_backend_availability_maps_all_four_backends():
    with (
        patch.object(FasterWhisperBackend, "is_available", return_value=True),
        patch.object(MLXWhisperBackend, "is_available", return_value=False),
        patch.object(WhisperCppBackend, "is_available", return_value=True),
    ):
        assert backend_availability() == {
            FASTER_WHISPER: True,
            MLX: False,
            WHISPERCPP: True,
            CPU: True,
        }

    with (
        patch.object(FasterWhisperBackend, "is_available", return_value=False),
        patch.object(MLXWhisperBackend, "is_available", return_value=True),
        patch.object(WhisperCppBackend, "is_available", return_value=False),
    ):
        assert backend_availability() == {
            FASTER_WHISPER: False,
            MLX: True,
            WHISPERCPP: False,
            CPU: False,
        }


def test_build_backend_returns_expected_adapter_instances():
    assert isinstance(build_backend(MLX), MLXWhisperBackend)
    assert isinstance(build_backend(WHISPERCPP), WhisperCppBackend)
    assert isinstance(build_backend(FASTER_WHISPER), FasterWhisperBackend)
    assert isinstance(build_backend(CPU), FasterWhisperBackend)
    assert isinstance(build_backend("fallback"), FasterWhisperBackend)


def test_select_backend_strict_override_and_missing_availability_keys():
    # "auto" and "default" never match even if spuriously present in availability
    apple = HardwareInfo(vendor="apple", memory_gb=32.0)
    assert (
        select_backend(apple, override="auto", available={"auto": True, WHISPERCPP: True})
        == WHISPERCPP
    )
    assert (
        select_backend(apple, override="default", available={"default": True, WHISPERCPP: True})
        == WHISPERCPP
    )
    # Unknown override is rejected even if present in availability map
    assert (
        select_backend(apple, override="bogus", available={"bogus": True, WHISPERCPP: True})
        == WHISPERCPP
    )
    # Valid override missing from availability map is treated as unavailable (False)
    assert select_backend(apple, override=MLX, available={WHISPERCPP: True}) == WHISPERCPP
    # Missing vendor preference keys default to False, falling through to available entry
    assert select_backend(apple, available={CPU: True}) == CPU
    # Missing all keys still returns CPU floor
    assert select_backend(apple, available={}) == CPU
