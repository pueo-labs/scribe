"""Deterministic fault-injection tests for OpenAIProvider and voice status projection."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scribe.providers.anthropic_provider import AnthropicProvider
from scribe.providers.base import ProviderConfig
from scribe.providers.gemini_provider import GeminiProvider
from scribe.providers.openai_models import VISION_MODEL
from scribe.providers.openai_provider import OpenAIProvider
from scribe.voice.status_projection import (
    JS_MAX_SAFE_INTEGER,
    SCHEMA_VERSION,
    SeenProjection,
    fields_from_owner,
    interpret,
    microphone_label,
    read_projection,
    validate_generation,
    write_projection,
)


def _make_provider(model: str = "gpt-4o-mini") -> tuple[OpenAIProvider, MagicMock]:
    fake_client = MagicMock()
    with patch("scribe.providers.openai_provider.OpenAI", return_value=fake_client):
        provider = OpenAIProvider(
            ProviderConfig(provider_name="openai", api_key="sk-test", model=model)
        )
    return provider, fake_client


def test_openai_provider_chat_transcribe_image_and_vision_paths(tmp_path: Path) -> None:
    provider, client = _make_provider(model="legacy-chat-model")
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))],
        usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
        model="legacy-chat-model",
    )
    out = provider.chat_completion(
        [{"role": "user", "content": "hi"}], max_tokens=50, temperature=0.3
    )
    assert out["content"] == "hello"
    call_kwargs = client.chat.completions.create.call_args.kwargs
    assert call_kwargs["max_tokens"] == 50
    assert call_kwargs["temperature"] == 0.3

    # Empty choices raises ValueError rather than IndexError
    client.chat.completions.create.return_value = SimpleNamespace(choices=[])
    with pytest.raises(ValueError, match="no choices"):
        provider.chat_completion([{"role": "user", "content": "hi"}])

    # transcribe_audio reads file and returns text
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"RIFFdata")
    client.audio.transcriptions.create.return_value = SimpleNamespace(text="spoken words")
    assert provider.transcribe_audio(str(audio), language="en", prompt="glossary") == "spoken words"

    # generate_image quality normalization and error guards
    b64 = base64.b64encode(b"png-bytes").decode("ascii")
    client.images.generate.return_value = SimpleNamespace(
        data=[SimpleNamespace(b64_json=b64, url=None)]
    )
    assert provider.generate_image("prompt", model="gpt-image-1.5", quality="hd") == b"png-bytes"
    assert client.images.generate.call_args.kwargs["quality"] == "high"

    assert provider.generate_image("prompt", model="custom-img", quality="low") == b"png-bytes"
    assert client.images.generate.call_args.kwargs["quality"] == "standard"

    assert provider.generate_image("prompt", model="custom-img", quality="high") == b"png-bytes"
    assert client.images.generate.call_args.kwargs["quality"] == "hd"

    client.images.generate.return_value = SimpleNamespace(data=[])
    with pytest.raises(ValueError, match="no data"):
        provider.generate_image("prompt", model="gpt-image-1.5")

    client.images.generate.return_value = SimpleNamespace(
        data=[SimpleNamespace(b64_json=None, url=None)]
    )
    with pytest.raises(ValueError, match="no image URL"):
        provider.generate_image("prompt", model="gpt-image-1.5")

    # analyze_image upgrades retired vision model id to current VISION_MODEL
    vision_provider, vision_client = _make_provider(model="gpt-4o")
    vision_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="a chart"))],
        usage=None,
        model=VISION_MODEL,
    )
    assert vision_provider.analyze_image(b"\x89PNG", "describe") == "a chart"
    assert vision_client.chat.completions.create.call_args.kwargs["model"] == VISION_MODEL


def test_status_projection_validation_and_malformed_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="integer"):
        validate_generation(True)
    with pytest.raises(ValueError, match="safe integer range"):
        validate_generation(0)
    with pytest.raises(ValueError, match="safe integer range"):
        validate_generation(JS_MAX_SAFE_INTEGER + 1)

    assert fields_from_owner("stopped", stream_open=True) == ("unavailable", "on")
    assert fields_from_owner("stopped", stream_open=False) == ("unavailable", "unknown")
    assert fields_from_owner("error", stream_open=True) == ("error", "on")
    assert fields_from_owner("error", stream_open=False) == ("error", "unknown")
    assert fields_from_owner("transcribing", stream_open=True) == ("processing", "on")
    assert fields_from_owner("speaking", stream_open=True) == ("speaking", "on")
    assert fields_from_owner("speaking", stream_open=False) == ("speaking", "off")
    assert fields_from_owner("unexpected-state", stream_open=False) == ("unknown", "unknown")

    assert microphone_label("on") == "MICROPHONE ON"
    assert microphone_label("off") == "microphone off"
    assert microphone_label("unknown") == "microphone unknown"

    target = tmp_path / "voice-projection.json"
    with pytest.raises(ValueError, match="refusing status pair"):
        write_projection(target, state="idle", microphone="on", generation=10, updated_at=100.0)
    with pytest.raises(ValueError, match="updated_at must be a number"):
        write_projection(
            target,
            state="idle",
            microphone="off",
            generation=10,
            updated_at=True,  # type: ignore[arg-type]
        )

    now = 1000.0
    base = {
        "schema_version": SCHEMA_VERSION,
        "state": "idle",
        "microphone": "off",
        "generation": 100,
        "updated_at": now,
    }
    bad_payloads = [
        b"{not-json",
        json.dumps({**base, "schema_version": 99}).encode(),
        json.dumps({**base, "state": 123}).encode(),
        json.dumps({**base, "state": "idle", "microphone": "on"}).encode(),
        json.dumps({**base, "generation": True}).encode(),
        json.dumps({**base, "generation": 0}).encode(),
        json.dumps({**base, "updated_at": True}).encode(),
    ]
    for payload in bad_payloads:
        view, seen_out = interpret(payload, now=now, seen=None)
        assert view.outcome == "unknown"
        assert seen_out is None

    # Same generation with regressed timestamp is rejected
    seen = SeenProjection(generation=100, updated_at=now)
    older_same_gen = json.dumps({**base, "updated_at": now - 1.0}).encode()
    view_regressed, seen_regressed = interpret(older_same_gen, now=now, seen=seen)
    assert view_regressed.outcome == "unknown"
    assert seen_regressed == seen

    # Directory path triggers OSError -> unknown
    dir_path = tmp_path / "is_a_dir"
    dir_path.mkdir()
    view_err, _ = read_projection(dir_path, now=now)
    assert view_err.outcome == "unknown"


def test_anthropic_provider_config_init_sampling_and_vision_paths() -> None:
    with (
        patch("scribe.providers.anthropic_provider.Anthropic", None),
        pytest.raises(ImportError, match="providers"),
    ):
        AnthropicProvider(api_key="test-key")

    fake_client = MagicMock()
    fake_client.messages.create.return_value = SimpleNamespace(
        content=[SimpleNamespace(text="vision summary")],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )
    with patch("scribe.providers.anthropic_provider.Anthropic", return_value=fake_client):
        provider = AnthropicProvider(
            config=ProviderConfig(
                provider_name="anthropic",
                api_key="test-key",
                model="claude-3-5-sonnet-20241022",
            )
        )

    reply = provider.chat_completion(
        [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
        temperature=0.4,
    )
    assert reply["content"] == "vision summary"
    assert fake_client.messages.create.call_args.kwargs["temperature"] == 0.4

    assert provider.analyze_image(b"\x89PNG", "describe") == "vision summary"

    fake_client.messages.create.return_value = SimpleNamespace(content=[])
    assert provider.analyze_image(b"\x89PNG", "describe") == ""

    with pytest.raises(NotImplementedError):
        provider.generate_image("prompt")
    with pytest.raises(NotImplementedError):
        provider.transcribe_audio("clip.wav")


def test_gemini_provider_blocked_response_thinking_and_image_faults() -> None:
    fake_client = MagicMock()
    fake_types = SimpleNamespace(
        ThinkingConfig=lambda **kw: ("thinking", kw),
        GenerateContentConfig=lambda **kw: ("gen_cfg", kw),
        ImageConfig=lambda **kw: ("img_cfg", kw),
    )
    fake_genai = SimpleNamespace(Client=MagicMock(return_value=fake_client), types=fake_types)

    with patch.dict(
        "sys.modules",
        {
            "google": SimpleNamespace(genai=fake_genai),
            "google.genai": fake_genai,
            "google.genai.types": fake_types,
        },
    ):
        provider = GeminiProvider(
            ProviderConfig(
                provider_name="gemini",
                api_key="test-key",
                model="gemini-3.8-flash",
            )
        )

    # Blocked response with text=None logs warnings and returns empty content
    blocked_candidate = SimpleNamespace(finish_reason="SAFETY", safety_ratings=["HIGH"])
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=None,
        candidates=[blocked_candidate],
        usage_metadata=SimpleNamespace(
            prompt_token_count=3, candidates_token_count=0, total_token_count=3
        ),
    )
    res = provider.chat_completion(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "prev"},
        ],
        max_tokens=100,
        disable_thinking=True,
    )
    assert res["content"] == ""
    assert res["usage"]["total_tokens"] == 3

    # generate_image with no parts raises ValueError
    fake_client.models.generate_content.return_value = SimpleNamespace(parts=[])
    with pytest.raises(ValueError, match="no images"):
        provider.generate_image("prompt", size="2048x2048", quality="hd")

    # analyze_image decodes image and returns text
    fake_client.models.generate_content.return_value = SimpleNamespace(text="gemini vision")
    with patch("scribe.providers.gemini_provider.open_provider_image", return_value="img"):
        assert provider.analyze_image(b"raw", "inspect") == "gemini vision"

    with pytest.raises(NotImplementedError):
        provider.transcribe_audio("clip.wav")
