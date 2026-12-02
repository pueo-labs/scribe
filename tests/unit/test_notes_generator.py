"""
Unit tests for NotesGenerator.

Tests the meeting notes generation functionality including:
- Transcript reading and validation
- Notes formatting and output
"""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from scribe.utils.notes_generator import (
    NotesGenerationError,
    NotesGenerator,
    TranscriptTooShortError,
)


class TestNotesGeneratorInit:
    """Test NotesGenerator initialization."""

    @patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test123"}, clear=False)
    def test_init_with_api_key(self):
        """Test initialization with API key."""
        generator = NotesGenerator(api_key="sk-test123")
        assert generator.api_key == "sk-test123"
        # Model may vary depending on the selected provider.
        assert generator.config.model in ["gpt-6.1-sol", "grok-4.7"]

    def test_init_with_custom_model(self):
        """Test initialization with custom model."""
        generator = NotesGenerator(api_key="sk-test123", model="gpt-6.1-terra")
        assert generator.config.model == "gpt-6.1-terra"

    def test_init_without_api_key_raises_error(self):
        """Default notes fail locally when no local model can be selected."""
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("scribe.providers.factory._config_provider", return_value=None),
            patch(
                "scribe.utils.ollama_models.select_default_ollama_model",
                side_effect=RuntimeError("No installed local model"),
            ),
        ):
            with pytest.raises(NotesGenerationError, match="No installed local model"):
                NotesGenerator()


class TestTranscriptValidation:
    """Test transcript validation logic."""

    def test_validate_transcript_too_short(self):
        """Test that short transcripts are rejected."""
        generator = NotesGenerator(api_key="sk-test123")
        short_content = "This is too short."

        with pytest.raises(TranscriptTooShortError, match="too short"):
            generator._validate_transcript(short_content)

    def test_validate_transcript_valid(self):
        """Test that valid transcripts pass validation."""
        generator = NotesGenerator(api_key="sk-test123")
        # Create content with 150 words
        valid_content = " ".join(["word"] * 150)

        # Should not raise
        generator._validate_transcript(valid_content)

    def test_validate_transcript_very_long_passes(self):
        """Test that very long transcripts pass (segmentation handles them)."""
        generator = NotesGenerator(api_key="sk-test123")
        # Create content with 150k words - should pass, segmentation will handle it
        long_content = " ".join(["word"] * 150000)

        # Should not raise - segmentation will handle long transcripts
        generator._validate_transcript(long_content)


class TestTranscriptReading:
    """Test transcript file reading."""

    def test_read_transcript_file_not_found(self, tmp_path):
        """Test reading non-existent file raises error."""
        generator = NotesGenerator(api_key="sk-test123")
        fake_path = tmp_path / "nonexistent.txt"

        with pytest.raises(NotesGenerationError, match="not found"):
            generator._read_transcript(fake_path)

    def test_read_transcript_with_metadata(self, tmp_path):
        """Test reading transcript with metadata extraction."""
        generator = NotesGenerator(api_key="sk-test123")

        # Create test transcript
        transcript_content = """Meeting: Test Meeting
Date: November 11, 2025
Duration: 30 minutes

────────────────────────────────────────────────────────────────────────────────

This is the transcript content with enough words to pass validation.
""" + " ".join(["word"] * 100)

        transcript_file = tmp_path / "test_transcript.txt"
        transcript_file.write_text(transcript_content, encoding="utf-8")

        # Read transcript
        result = generator._read_transcript(transcript_file)

        assert result["meeting_name"] == "Test Meeting"
        assert result["date"] == "November 11, 2025"
        assert result["duration"] == "30 minutes"
        assert "transcript content" in result["content"]


class TestMetadataExtraction:
    """Test metadata extraction from transcripts."""

    def test_extract_metadata_complete(self):
        """Test extracting all metadata fields."""
        generator = NotesGenerator(api_key="sk-test123")

        content = """Meeting: Board Meeting
Date: November 11, 2025
Duration: 45 minutes

Content here"""

        metadata = generator._extract_metadata(content)

        assert metadata["meeting_name"] == "Board Meeting"
        assert metadata["date"] == "November 11, 2025"
        assert metadata["duration"] == "45 minutes"

    def test_extract_metadata_partial(self):
        """Test extracting partial metadata."""
        generator = NotesGenerator(api_key="sk-test123")

        content = """Meeting: Quick Sync

Content here"""

        metadata = generator._extract_metadata(content)

        assert metadata["meeting_name"] == "Quick Sync"
        assert "date" not in metadata
        assert "duration" not in metadata


class TestValidateOutput:
    """Test output validation and confidence scoring."""

    def test_validate_output_complete(self):
        """Test validation with complete breakdown."""
        generator = NotesGenerator(api_key="sk-test123")

        breakdown = {
            "key_details": ["Business context with specific details about Q4 revenue of $5M"],
            "decisions": ["Customer feedback requesting faster API response times under 100ms"],
            "open_questions": ["Database performance bottleneck at 1000 queries per second"],
            "next_steps": ["Platform owner to implement the caching layer by the due date"],
        }

        confidence = generator._validate_output(breakdown)

        # Should have high confidence with complete, detailed breakdown
        assert confidence > 0.7

    def test_validate_output_missing_sections(self):
        """Test validation with missing sections."""
        generator = NotesGenerator(api_key="sk-test123")

        breakdown = {"key_details": ["Some content"], "decisions": ["Some drivers"]}

        confidence = generator._validate_output(breakdown)

        # Should have lower confidence with missing sections
        assert confidence < 0.5

    def test_validate_output_generic_content(self):
        """Test validation penalizes generic content."""
        generator = NotesGenerator(api_key="sk-test123")

        breakdown = {
            "key_details": ["We need to improve performance"],
            "decisions": ["Business goals"],
            "open_questions": ["Technical challenges"],
            "next_steps": ["Follow up"],
        }

        confidence = generator._validate_output(breakdown)

        # Should have low confidence with generic content
        assert confidence < 0.6


class TestMarkdownFormatting:
    """Test Markdown output formatting."""

    def test_format_markdown_structure(self):
        """Test that Markdown has correct structure."""
        generator = NotesGenerator(api_key="sk-test123")

        summary = "Neighbors agreed to try an evening book exchange."
        breakdown = {
            "key_details": ["Six people can staff the exchange."],
            "decisions": ["The first exchange will be outdoors."],
            "next_steps": ["Lee will book the courtyard by Friday."],
            "open_questions": ["Where can the exchange move if it rains?"],
        }
        metadata = {
            "meeting_name": "Test Meeting",
            "date": "November 11, 2025",
            "duration": "30 minutes",
        }

        markdown = generator._format_markdown(summary, breakdown, metadata)

        # Check structure
        assert "# Transcript Notes: Test Meeting" in markdown
        assert "November 11, 2025" not in markdown
        assert "**Transcript duration**: 30 minutes" in markdown
        assert markdown.split("## Summary\n\n")[1].split("\n\n") == [
            summary,
            "## Key details",
            "- Six people can staff the exchange.",
            "## Decisions",
            "- The first exchange will be outdoors.",
            "## Next steps",
            "- Lee will book the courtyard by Friday.",
            "## Open questions",
            "- Where can the exchange move if it rains?\n",
        ]


class TestFileWriting:
    """Test file writing functionality."""

    def test_write_notes_creates_file(self, tmp_path):
        """Test that notes are written to file."""
        generator = NotesGenerator(api_key="sk-test123")

        content = "# Test Notes\n\nThis is test content."
        output_path = tmp_path / "test_notes.md"

        result_path = generator._write_notes(content, output_path)

        assert result_path == output_path
        assert output_path.exists()
        assert output_path.read_text(encoding="utf-8") == content


class TestNotesGeneratorPipeline:
    """Test the higher-level orchestration paths."""

    def _make_generator(self) -> NotesGenerator:
        with patch(
            "scribe.providers.get_provider", side_effect=RuntimeError("provider unavailable")
        ):
            with patch("scribe.utils.notes_generator.OpenAI", return_value=Mock()):
                return NotesGenerator(api_key="sk-test123")

    def test_generate_notes_single_pass(self, tmp_path):
        generator = self._make_generator()
        transcript_path = tmp_path / "meeting.txt"
        transcript_path.write_text("content")
        output_path = tmp_path / "meeting_notes.md"

        with (
            patch.object(
                generator,
                "_read_transcript",
                return_value={
                    "content": "word " * 150,
                    "meeting_name": "Meeting",
                    "date": "Today",
                    "duration": "30 minutes",
                },
            ),
            patch.object(generator, "_validate_transcript"),
            patch.object(generator, "_segment_for_full_coverage", return_value=None),
            patch.object(generator, "_generate_summary", return_value="summary"),
            patch.object(
                generator,
                "_generate_analytical_breakdown",
                return_value={"key_details": ["A"]},
            ),
            patch.object(
                generator,
                "_refine_and_polish",
                return_value={"key_details": ["A"], "next_steps": ["Do thing"]},
            ),
            patch.object(generator, "_validate_output", return_value=0.91),
            patch.object(generator, "_format_markdown", return_value="# Notes"),
            patch.object(generator, "_write_notes", return_value=output_path) as mock_write,
        ):
            result = generator.generate_notes(transcript_path, output_path)

        assert result == output_path
        mock_write.assert_called_once_with("# Notes", output_path)

    def test_generate_notes_segmented_path(self, tmp_path):
        generator = self._make_generator()
        phases = []
        transcript_path = tmp_path / "meeting.txt"
        transcript_path.write_text("content")
        output_path = tmp_path / "meeting_notes.md"

        with (
            patch.object(
                generator,
                "_read_transcript",
                return_value={
                    "content": "word " * 500,
                    "meeting_name": "Meeting",
                    "date": "Today",
                    "duration": "30 minutes",
                },
            ),
            patch.object(generator, "_validate_transcript"),
            patch.object(generator, "_segment_for_full_coverage", return_value=["seg1", "seg2"]),
            patch.object(
                generator,
                "_generate_summary",
                side_effect=["summary1", "summary2", "combined overview"],
            ),
            patch.object(
                generator,
                "_generate_analytical_breakdown",
                side_effect=[
                    {"key_details": ["A"]},
                    {"key_details": ["B"]},
                ],
            ),
            patch.object(
                generator,
                "_merge_breakdowns",
                return_value={"key_details": ["A", "B"]},
            ) as mock_merge,
            patch.object(
                generator,
                "_refine_and_polish",
                return_value={"key_details": ["A", "B"], "next_steps": ["Ship it"]},
            ),
            patch.object(generator, "_validate_output", return_value=0.87),
            patch.object(generator, "_format_markdown", return_value="# Notes") as format_notes,
            patch.object(generator, "_write_notes", return_value=output_path),
        ):
            result = generator.generate_notes(
                transcript_path, output_path, progress_callback=phases.append
            )

        assert result == output_path
        mock_merge.assert_called_once()
        assert format_notes.call_args.args[0] == "combined overview"
        assert phases == [
            "Summary 1/3 (chunk 1/2)",
            "Breakdown 2/3 (chunk 1/2)",
            "Polish 3/3 (chunk 1/2)",
            "Summary 1/3 (chunk 2/2)",
            "Breakdown 2/3 (chunk 2/2)",
            "Polish 3/3 (chunk 2/2)",
            "Combining chunk summaries",
        ]

    def test_combine_summaries_keeps_last_chunk_across_multiple_reductions(self):
        generator = self._make_generator()
        with patch.object(
            generator, "_generate_summary", side_effect=["first four", "overview"]
        ) as summarize:
            assert (
                generator._combine_summaries(["one", "two", "three", "four", "five"]) == "overview"
            )
        assert [call.args[0] for call in summarize.call_args_list] == [
            "one\n\ntwo\n\nthree\n\nfour",
            "first four\n\nfive",
        ]

    def test_call_gpt5_api_provider_mode(self):
        provider = Mock()
        provider.config = SimpleNamespace(
            provider_name="xai", model="grok-4.7", api_key="xai-test-key"
        )
        provider.chat_completion_with_json.return_value = {
            "content": '{"ok": true}',
            "usage": {"total_tokens": 321, "cost_usd": 0.12, "cost_source": "estimated"},
        }

        with patch("scribe.providers.get_provider", return_value=provider) as mock_get_provider:
            with patch("scribe.utils.notes_generator.OpenAI", return_value=Mock()):
                generator = NotesGenerator(api_key="sk-test123", provider_name="xai")

        assert mock_get_provider.call_args.kwargs["model"] is None

        content, metrics = generator._call_gpt5_api(
            "hello", phase="summary", json_schema={"type": "object"}
        )

        assert content == '{"ok": true}'
        assert metrics["provider"] == "xai"
        assert metrics["tokens"] == 321

    def test_call_gpt5_api_openai_retry_on_incomplete(self):
        with patch(
            "scribe.providers.get_provider", side_effect=RuntimeError("provider unavailable")
        ):
            with patch("scribe.utils.notes_generator.OpenAI") as mock_openai:
                first_response = SimpleNamespace(
                    status="incomplete",
                    incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                    output_text="",
                    usage=None,
                )
                second_response = SimpleNamespace(
                    status="completed",
                    incomplete_details=None,
                    output_text="Final answer",
                    usage=SimpleNamespace(total_tokens=42),
                )
                client = Mock()
                client.responses.create.side_effect = [first_response, second_response]
                mock_openai.return_value = client
                generator = NotesGenerator(api_key="sk-test123")

        content, metrics = generator._call_gpt5_api("hello", phase="summary")

        assert content == "Final answer"
        assert metrics["tokens"] == 42

    def test_write_notes_creates_parent_dirs(self, tmp_path):
        """Test that parent directories are created."""
        generator = NotesGenerator(api_key="sk-test123")

        content = "# Test Notes"
        output_path = tmp_path / "subdir" / "notes" / "test_notes.md"

        result_path = generator._write_notes(content, output_path)

        assert result_path.exists()
        assert result_path.read_text(encoding="utf-8") == content


class TestNotesGeneratorHelpers:
    def _make_generator(self) -> NotesGenerator:
        with patch(
            "scribe.providers.get_provider", side_effect=RuntimeError("provider unavailable")
        ):
            with patch("scribe.utils.notes_generator.OpenAI", return_value=Mock()):
                return NotesGenerator(api_key="sk-test123")

    def test_extract_output_text_and_repair_json_helpers(self):
        generator = self._make_generator()
        response = SimpleNamespace(
            output=[
                {"type": "message", "content": [{"type": "output_text", "text": "First"}]},
                SimpleNamespace(type="output_text", content="Second"),
            ]
        )

        assert generator._extract_output_text(response) == "First\nSecond"

        repaired = generator._repair_json_lenient(
            '```json\n{"items": ["alpha" "beta"], "count": 2,}\n``` trailing text'
        )
        assert '"alpha", "beta"' in repaired
        assert repaired.endswith("}")

    def test_read_transcript_and_summary_errors_are_wrapped(self, tmp_path):
        generator = self._make_generator()
        directory = tmp_path / "folder"
        directory.mkdir()

        with pytest.raises(NotesGenerationError, match="Path is not a file"):
            generator._read_transcript(directory)

        transcript_path = tmp_path / "meeting.txt"
        transcript_path.write_text("content", encoding="utf-8")
        with patch(
            "scribe.utils.notes_generator.load_transcript_text",
            side_effect=OSError("decode failed"),
        ):
            with pytest.raises(NotesGenerationError, match="Failed to read transcript"):
                generator._read_transcript(transcript_path)

        with patch.object(generator, "_call_gpt5_api", side_effect=RuntimeError("api down")):
            with pytest.raises(NotesGenerationError, match="Failed to generate summary"):
                generator._generate_summary("word " * 200)

    def test_breakdown_generation_and_refinement_cover_repair_paths(self, tmp_path):
        generator = self._make_generator()
        repaired_breakdown = {
            "key_details": ["Alpha", "Beta"],
            "decisions": [],
            "open_questions": [],
            "next_steps": [],
        }

        response_text = (
            '{"key_details": ["Alpha" "Beta"], '
            '"decisions": [], "open_questions": [], "next_steps": []}'
        )
        with patch.object(generator, "_call_gpt5_api", return_value=(response_text, {})):
            breakdown = generator._generate_analytical_breakdown("transcript", "summary")

        assert breakdown == repaired_breakdown

        # Unrepairable JSON raises a clean NotesGenerationError (the debug dump is now
        # opt-in via SCRIBE_DEBUG_JSON and written to the temp dir, not the CWD).
        with patch.object(generator, "_call_gpt5_api", return_value=("{bad json", {})):
            with pytest.raises(
                NotesGenerationError, match="Failed to generate analytical breakdown"
            ):
                generator._generate_analytical_breakdown("transcript", "summary")

        original_breakdown = {
            "key_details": ["Business"],
            "decisions": ["Driver"],
            "open_questions": ["Blocker"],
            "next_steps": ["Next step"],
        }
        refined_json = '{"key_details": ["Refined business"]}'
        with patch.object(generator, "_call_gpt5_api", return_value=(refined_json, {})):
            refined = generator._refine_and_polish("transcript", original_breakdown)

        assert refined["key_details"] == ["Refined business"]
        assert refined["open_questions"] == ["Blocker"]

        with patch.object(generator, "_call_gpt5_api", return_value=("{bad json", {})):
            assert (
                generator._refine_and_polish("transcript", original_breakdown) == original_breakdown
            )

    def test_segmentation_merge_and_breakdown_validation(self):
        generator = self._make_generator()
        short_text = "word " * 100
        long_text = "A" * (220_000 * 4 + 100)

        assert generator._segment_for_full_coverage(short_text) is None
        chunks = generator._segment_for_full_coverage(long_text)
        assert chunks is not None
        assert len(chunks) >= 2

        merged = generator._merge_breakdowns(
            [
                {"decisions": ["Alpha"], "next_steps": ["Ship"], "open_questions": ["Risk"]},
                {
                    "decisions": ["Alpha", "Beta"],
                    "next_steps": ["Ship"],
                    "open_questions": ["Risk 2"],
                },
            ]
        )
        assert merged["decisions"] == ["Alpha", "Beta"]
        assert merged["open_questions"] == ["Risk", "Risk 2"]

        generator._validate_breakdown_keys(
            {
                "key_details": [],
                "decisions": [],
                "open_questions": [],
                "next_steps": [],
            }
        )

        with pytest.raises(Exception, match="Missing required section"):
            generator._validate_breakdown_keys({"decisions": []})

        with pytest.raises(Exception, match="must be a list of strings"):
            generator._validate_breakdown_keys(
                {
                    "key_details": "bad",
                    "decisions": [],
                    "open_questions": [],
                    "next_steps": [],
                }
            )


# Integration test (requires API key)
@pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"), reason="Requires OPENAI_API_KEY environment variable"
)
class TestNotesGeneratorIntegration:
    """Integration tests with real API calls."""

    @pytest.mark.slow
    @pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OpenAI API key not configured")
    def test_generate_notes_from_real_transcript(self, tmp_path):
        """Test generating notes from a real transcript file (slow, makes real API call)."""
        configured_transcript = os.getenv("SCRIBE_NOTES_INTEGRATION_TRANSCRIPT")
        if not configured_transcript:
            pytest.skip("SCRIBE_NOTES_INTEGRATION_TRANSCRIPT is not configured")
        transcript_path = Path(configured_transcript)

        if not transcript_path.exists():
            pytest.skip("Test transcript not found")

        # Skip if no valid API key
        api_key = os.getenv("XAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        if not api_key or api_key.startswith("sk-proj-"):
            pytest.skip("No valid API key available for integration test")

        # Initialize generator
        generator = NotesGenerator(api_key=api_key, model="gpt-6.1-sol")

        # Generate notes
        output_path = tmp_path / "test_notes.md"
        notes_path = generator.generate_notes(transcript_path, output_path)

        # Verify output
        assert notes_path.exists()
        content = notes_path.read_text(encoding="utf-8")

        assert content.startswith("# Transcript Notes:")
        assert "## Summary\n\n" in content
        assert "## Key details\n\n- " in content

        print(f"\nSuccessfully generated notes: {notes_path}")
        print(f" Content length: {len(content)} characters")


def test_segment_for_full_coverage_chunks_overlap():
    from scribe.utils.notes_generator import NotesGenerator

    gen = NotesGenerator.__new__(NotesGenerator)
    text = "abcdefghij" * 12  # 120 chars, no newlines
    chunks = gen._segment_for_full_coverage(text, approx_token_per_chunk=5, overlap_tokens=2)
    assert chunks is not None and len(chunks) > 1
    # Overlap means the chunks together carry more characters than the source. The old
    # code (i = max(end - overlap, end)) produced contiguous, non-overlapping chunks
    # summing to exactly len(text).
    assert sum(len(c) for c in chunks) > len(text)


def test_chunk_boundaries_keep_full_text_without_replaying_a_short_first_line():
    gen = NotesGenerator.__new__(NotesGenerator)
    source = "First paragraph.\n" + "A regular sentence. " * 15
    chunks = gen._segment_for_full_coverage(source, approx_token_per_chunk=12, overlap_tokens=4)
    assert chunks and len(chunks) <= 11
    assert chunks[0] + "".join(chunk[16:] for chunk in chunks[1:]) == source
    assert all(len(chunk) <= 48 for chunk in chunks)


@pytest.mark.parametrize("alias", ["same", "hardlink", "evidence"])
def test_notes_refuses_overlapping_source_and_outputs(tmp_path, alias):
    source = tmp_path / "conversation.md"
    source.write_text("The original transcript.", encoding="utf-8")
    notes = tmp_path / "notes.md"
    if alias == "same":
        notes = source
    elif alias == "hardlink":
        notes.hardlink_to(source)
    else:
        notes.with_suffix(".evidence.json").hardlink_to(source)
    generator = NotesGenerator.__new__(NotesGenerator)
    with pytest.raises(NotesGenerationError, match="distinct file paths"):
        generator.generate_notes(source, notes, evidence=True)
    assert source.read_text(encoding="utf-8") == "The original transcript."
