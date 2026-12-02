"""
Unit tests for Gemini provider.
"""

import io
import sys
from unittest.mock import Mock, patch

import pytest
from PIL import Image

from scribe.providers.base import ProviderConfig
from scribe.providers.gemini_provider import reject_retired_gemini_model


def test_retired_gemini_alias_names_its_replacement():
    with pytest.raises(ValueError, match=r"gemini-3\.8-flash"):
        reject_retired_gemini_model("gemini-3.5-flash")
    with pytest.raises(ValueError, match=r"gemini-3\.5-flash-lite"):
        reject_retired_gemini_model("gemini-2.5-flash-lite")
    with pytest.raises(ValueError, match="carbon"):
        reject_retired_gemini_model("gemini-2.5-pro")


@pytest.fixture
def gemini_config():
    """Create a test Gemini provider config."""
    return ProviderConfig(
        provider_name="gemini",
        api_key="test-gemini-key",
        model="gemini-3.8-flash",
    )


@pytest.fixture
def mock_google_genai():
    """Mock the google.genai module and its dependencies."""
    mock_genai = Mock()
    mock_types = Mock()
    mock_genai.types = mock_types

    # Mock the google module structure
    mock_google = Mock()
    mock_google.genai = mock_genai

    with patch.dict(
        sys.modules,
        {
            "google": mock_google,
            "google.genai": mock_genai,
            "google.genai.types": mock_types,
        },
    ):
        yield mock_genai, mock_types


class TestGeminiProvider:
    """Test suite for GeminiProvider."""

    def test_size_to_aspect_ratio(self, gemini_config, mock_google_genai):
        """Test size to aspect ratio conversion."""
        mock_genai, _mock_types = mock_google_genai

        # Force reimport to use mocked modules
        if "scribe.providers.gemini_provider" in sys.modules:
            del sys.modules["scribe.providers.gemini_provider"]

        from scribe.providers.gemini_provider import GeminiProvider

        # Create mock client
        mock_client = Mock()
        mock_genai.Client.return_value = mock_client

        provider = GeminiProvider(gemini_config)

        assert provider._size_to_aspect_ratio("1024x1024") == "1:1"
        assert provider._size_to_aspect_ratio("1024x1536") == "3:4"
        assert provider._size_to_aspect_ratio("1536x1024") == "4:3"
        assert provider._size_to_aspect_ratio("1024x1792") == "9:16"
        assert provider._size_to_aspect_ratio("1792x1024") == "16:9"
        assert provider._size_to_aspect_ratio("unknown") == "1:1"  # Default

    def test_transcribe_audio_not_supported(self, gemini_config, mock_google_genai):
        """Test that audio transcription is not supported."""
        mock_genai, _mock_types = mock_google_genai

        if "scribe.providers.gemini_provider" in sys.modules:
            del sys.modules["scribe.providers.gemini_provider"]

        from scribe.providers.gemini_provider import GeminiProvider

        mock_client = Mock()
        mock_genai.Client.return_value = mock_client

        provider = GeminiProvider(gemini_config)

        with pytest.raises(NotImplementedError, match="does not currently support"):
            provider.transcribe_audio("test.mp3")

    def test_chat_completion_converts_messages(self, gemini_config, mock_google_genai):
        """Test that chat completion converts OpenAI-style messages."""
        mock_genai, _mock_types = mock_google_genai

        if "scribe.providers.gemini_provider" in sys.modules:
            del sys.modules["scribe.providers.gemini_provider"]

        from scribe.providers.gemini_provider import GeminiProvider

        # Setup mocks
        mock_client = Mock()
        mock_genai.Client.return_value = mock_client

        mock_response = Mock()
        mock_response.text = "Test response"
        mock_response.usage_metadata = Mock(
            prompt_token_count=10, candidates_token_count=20, total_token_count=30
        )
        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(gemini_config)

        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
        ]

        result = provider.chat_completion(messages)

        assert result["content"] == "Test response"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 20
        assert result["model"] == "gemini-3.8-flash"

    def test_generate_image_converts_size(self, gemini_config, mock_google_genai):
        """Test that image generation converts size to aspect ratio."""
        mock_genai, _mock_types = mock_google_genai

        if "scribe.providers.gemini_provider" in sys.modules:
            del sys.modules["scribe.providers.gemini_provider"]

        from scribe.providers.gemini_provider import GeminiProvider

        # Setup mocks
        mock_client = Mock()
        mock_genai.Client.return_value = mock_client

        png = io.BytesIO()
        Image.new("RGB", (2, 3)).save(png, format="PNG")

        mock_part = Mock()
        mock_part.as_image.return_value = Mock(image_bytes=png.getvalue())

        mock_response = Mock()
        mock_response.parts = [mock_part]

        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(gemini_config)

        # Test with square size
        result = provider.generate_image("A robot", size="1024x1024")

        assert result == png.getvalue()

        # Verify aspect ratio was set
        call_kwargs = mock_client.models.generate_content.call_args[1]
        assert "config" in call_kwargs
        assert call_kwargs["model"] == "gemini-nano-banana-2.1"

        provider.generate_image("A robot", model="gemini-4-carbon")
        explicit = mock_client.models.generate_content.call_args[1]
        assert explicit["model"] == "gemini-4-carbon"

        provider.generate_image("A robot", model="imagen-other")
        fallback = mock_client.models.generate_content.call_args[1]
        assert fallback["model"] == "gemini-nano-banana-2.1"

    def test_generate_image_no_images_error(self, gemini_config, mock_google_genai):
        """Test error when no images are returned."""
        mock_genai, _mock_types = mock_google_genai

        if "scribe.providers.gemini_provider" in sys.modules:
            del sys.modules["scribe.providers.gemini_provider"]

        from scribe.providers.gemini_provider import GeminiProvider

        mock_client = Mock()
        mock_genai.Client.return_value = mock_client

        mock_response = Mock()
        mock_response.parts = []

        mock_client.models.generate_content.return_value = mock_response

        provider = GeminiProvider(gemini_config)

        with pytest.raises(ValueError, match="returned no images"):
            provider.generate_image("A robot")


def test_installed_gemini_image_schema_and_response(gemini_config):
    """Exercise the installed SDK types with an in-memory response; no network."""
    pytest.importorskip("google.genai")
    from google.genai import types

    from scribe.providers.gemini_provider import GeminiProvider

    jpeg = io.BytesIO()
    Image.new("RGB", (3, 2)).save(jpeg, format="JPEG")
    part = types.Part.from_bytes(data=jpeg.getvalue(), mime_type="image/jpeg")
    response = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[part]))]
    )
    provider = GeminiProvider(gemini_config)
    with patch.object(
        provider.client.models, "generate_content", return_value=response
    ) as generate:
        result = provider.generate_image("Synthetic image", size="1536x1024", quality="hd")
    config = generate.call_args.kwargs["config"]
    assert config.image_config.aspect_ratio == "4:3"
    assert config.image_config.image_size == "2K"
    with Image.open(io.BytesIO(result)) as image:
        assert (image.format, image.size) == ("PNG", (3, 2))
