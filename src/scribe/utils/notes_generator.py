"""Generate transcript notes with prose, structured extraction, and review phases.

Long inputs reuse overlapping chunks and a merged breakdown. Schema validation
checks shape; generated claims still require review against the source transcript.
"""

import errno
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, cast

from openai import OpenAI
from tenacity import RetryError, retry, retry_if_exception, stop_after_attempt, wait_exponential

from scribe.exceptions import ScribeError
from scribe.providers.openai_models import CHAT_MODEL
from scribe.utils.logging import get_logger
from scribe.utils.notes_content import (
    BREAKDOWN_KEYS,
    BREAKDOWN_SCHEMA,
    breakdown_prompt,
    format_notes,
    refinement_prompt,
    summary_prompt,
    summary_prose,
    transcript_body,
)
from scribe.utils.notes_evidence import (
    SourceSnapshot,
    catalog_for_prompt,
    evidence_breakdown_schema,
    evidence_lines,
    merge_step_objects,
    resolve_next_steps,
    snapshot_from_text,
    write_sidecar,
)
from scribe.utils.safe_write import atomic_write
from scribe.utils.transcript_loader import load_transcript_text, read_transcript_bytes

logger = get_logger(__name__)


class NotesGenerationError(ScribeError):
    """Base exception for notes generation errors."""

    pass


class TranscriptTooShortError(NotesGenerationError):
    """Transcript has insufficient content for analysis."""

    pass


class APIError(NotesGenerationError):
    """OpenAI API call failed."""

    pass


class ValidationError(NotesGenerationError):
    """Generated output failed validation."""

    pass


@dataclass
class NotesConfig:
    """Configuration for notes generation."""

    api_key: str
    model: str = CHAT_MODEL
    max_retries: int = 3
    confidence_threshold: float = 0.85


_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "[::1]", "::1")
_OLLAMA_URL_RE = re.compile(r"https?://[^\s?)\"']+")


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """Walk __cause__, __context__, and URLError.reason without looping."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for attr in ("__cause__", "__context__", "reason"):
            nested = getattr(current, attr, None)
            if isinstance(nested, BaseException) and id(nested) not in seen:
                stack.append(nested)
    return chain


def _is_loopback_connection_refused(exc: BaseException) -> bool:
    """Return True when an error is a refused connection to a loopback server."""
    chain = _iter_exception_chain(exc)
    refused = False
    loopback = False
    for item in chain:
        text = str(item).lower()
        if (
            isinstance(item, ConnectionRefusedError)
            or (
                isinstance(item, OSError)
                and getattr(item, "errno", None) in {errno.ECONNREFUSED, 111, 10061}
            )
            or "connection refused" in text
            or "actively refused" in text
        ):
            refused = True
        if any(host in text for host in _LOOPBACK_HOSTS):
            loopback = True
    return refused and loopback


def _should_retry_api_error(exc: BaseException) -> bool:
    """Retry transient provider errors, but not refused loopback connections."""
    return not _is_loopback_connection_refused(exc)


def _unwrap_retry_error(exc: BaseException) -> BaseException:
    """Return the underlying last exception when tenacity wraps it in RetryError."""
    if isinstance(exc, RetryError):
        last_exc = exc.last_attempt.exception()
        if last_exc is not None:
            return last_exc
    return exc


def _format_provider_error(exc: BaseException) -> str:
    """Produce a single readable cause string without RetryError reprs."""
    cause = _unwrap_retry_error(exc)
    text = str(cause).strip()
    if text.startswith("AI API call failed: "):
        text = text[len("AI API call failed: ") :].strip()
    if _is_loopback_connection_refused(cause) and "ollama" in text.lower():
        match = _OLLAMA_URL_RE.search(text)
        url = match.group(0).rstrip("?.:,") if match else "http://localhost:11434"
        return f"Ollama is not running at {url} (start it, then retry)"
    return text or type(cause).__name__


class NotesGenerator:
    """
    Generates transcript notes using AI providers.

    Multi-step agentic reasoning:
    1. Generate a concise overview (prose)
    2. Create analytical breakdown (JSON, strict schema)
    3. Refine and polish (JSON, strict schema)

    Design goals:
    - Provider-agnostic: works with OpenAI, XAI/Grok, and other providers
    - Never drop content: no self-imposed output caps
    - Strict JSON for structured phases via prompt fallback
    - Lossless segmentation with overlap when single-pass would exceed practical limits
    - No streaming
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "",
        max_retries: int = 3,
        provider_name: str | None = None,
    ) -> None:
        """
        Initialize notes generator with AI provider configuration.

        Args:
            api_key: API key (defaults to provider-specific env var)
            model: Optional model override; empty uses the selected provider's default
            max_retries: Maximum retry attempts for API calls
            provider_name: AI provider to use (openai, xai) - defaults to SCRIBE_NOTES_PROVIDER env var

        Raises:
            NotesGenerationError: If API key is missing
        """
        # Try to use provider system
        self.provider = None
        self.use_provider = False
        self._evidence_snapshot: SourceSnapshot | None = None

        try:
            from scribe.providers import get_provider
            from scribe.providers.factory import _config_provider

            # Preserve explicit choices and the legacy explicit-key API. With
            # no choice, notes must not send a transcript to a paid provider.
            selected_provider = provider_name
            if selected_provider is None and api_key is None:
                selected_provider = (
                    os.getenv("SCRIBE_NOTES_PROVIDER") or _config_provider("notes") or "ollama"
                )

            self.provider = get_provider(
                feature="notes",
                api_key=api_key,
                model=model or None,
                provider_name=selected_provider,
            )
            self.use_provider = True
            logger.info(
                f"Using provider: {self.provider.config.provider_name} | model: {self.provider.config.model}"
            )

            # Set config from provider
            self.config = NotesConfig(
                api_key=self.provider.config.api_key,
                model=self.provider.config.model,
                max_retries=max_retries,
            )
            self.api_key = self.provider.config.api_key

        except Exception as e:
            if api_key is None or provider_name is not None:
                raise NotesGenerationError(f"Selected notes provider is unavailable: {e}") from e
            logger.debug(f"Provider system unavailable for legacy explicit OpenAI key: {e}")
            self.use_provider = False

            # Fallback to OpenAI - get key from environment if not provided
            resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not resolved_api_key:
                raise NotesGenerationError(
                    "API key not found. Set OPENAI_API_KEY or XAI_API_KEY environment variable, "
                    "or pass api_key parameter."
                )
            self.api_key = resolved_api_key

            self.config = NotesConfig(
                api_key=self.api_key,
                model=model or CHAT_MODEL,
                max_retries=max_retries,
            )

        # Always create OpenAI client for now (will migrate to provider in future)
        self.client = OpenAI(api_key=self.api_key)
        try:
            import importlib.metadata as im

            logger.info(f"openai SDK version: {im.version('openai')}")
        except Exception:
            pass
        logger.info(f"Initialized NotesGenerator with model={self.config.model}")

    def generate_notes(
        self,
        transcript_path: Path,
        output_path: Path | None = None,
        *,
        progress_callback: Callable[[str], None] | None = None,
        evidence: bool = False,
    ) -> Path:
        """
        Generate grounded transcript notes.

        Args:
            transcript_path: Path to transcript TXT file
            output_path: Optional custom output path
            progress_callback: Receives phase transitions, without transcript content
            evidence: When true, ask for next-step source ids and validate them locally

        Returns:
            Path to generated notes MD file
        """
        logger.info(f"Starting notes generation for: {transcript_path}")
        start_time = time.time()

        if output_path is None:
            output_path = transcript_path.with_name(f"{transcript_path.stem}_notes.md")
        paths = [transcript_path, output_path]
        if evidence:
            paths.append(output_path.with_suffix(".evidence.json"))
        for left, right in combinations(paths, 2):
            if left.resolve() == right.resolve() or (
                left.exists() and right.exists() and left.samefile(right)
            ):
                raise NotesGenerationError(
                    f"Transcript, notes and evidence need distinct file paths: {left} and {right}"
                )

        # Step 1: Read and validate transcript
        transcript_data = self._read_transcript(transcript_path, evidence=evidence)
        transcript_content = transcript_data["content"]
        self._validate_transcript(transcript_content)

        # Step 2: Segment if needed for full coverage. The chunk budget is sized to
        # the active provider's context so a local (small-context) model does not
        # silently drop most of each chunk.
        segments = self._segment_for_full_coverage(
            transcript_content, approx_token_per_chunk=self._chunk_token_budget()
        )

        if segments is None:
            # Single-pass path
            if progress_callback:
                progress_callback("Summary 1/3")
            summary = self._generate_summary(transcript_content)
            if progress_callback:
                progress_callback("Breakdown 2/3")
            breakdown_initial = self._generate_analytical_breakdown(transcript_content, summary)
            if progress_callback:
                progress_callback("Polish 3/3")
            refined_breakdown = self._refine_and_polish(transcript_content, breakdown_initial)
        else:
            # Map-Reduce path with overlap for zero loss
            logger.info(f"Segmented transcript into {len(segments)} chunks for full coverage")
            summaries: list[str] = []
            breakdowns: list[dict[str, Any]] = []
            for i, seg in enumerate(segments):
                logger.info(f"Processing segment {i + 1}/{len(segments)}")
                if progress_callback:
                    progress_callback(f"Summary 1/3 (chunk {i + 1}/{len(segments)})")
                seg_summary = self._generate_summary(seg)
                summaries.append(seg_summary)
                if progress_callback:
                    progress_callback(f"Breakdown 2/3 (chunk {i + 1}/{len(segments)})")
                seg_breakdown = self._generate_analytical_breakdown(seg, seg_summary)
                if progress_callback:
                    progress_callback(f"Polish 3/3 (chunk {i + 1}/{len(segments)})")
                breakdowns.append(self._refine_and_polish(seg, seg_breakdown))
            refined_breakdown = self._merge_breakdowns(breakdowns)
            if progress_callback:
                progress_callback("Combining chunk summaries")
            summary = self._combine_summaries(summaries)

        # Step 5: Structure/detail diagnostic. This is not factual confidence.
        structure_detail = self._validate_output(refined_breakdown)
        logger.info("Structure/detail diagnostic: %.3f", structure_detail)
        evidence_steps = None
        if self._evidence_snapshot is not None:
            evidence_steps = resolve_next_steps(
                self._evidence_snapshot, refined_breakdown.get("next_steps")
            )
            refined_breakdown["next_steps"] = evidence_lines(
                self._evidence_snapshot, evidence_steps
            )

        # Step 6: Format as Markdown
        markdown_content = self._format_markdown(summary, refined_breakdown, transcript_data)

        # Step 7: Write file
        final_path = self._write_notes(markdown_content, output_path)
        if self._evidence_snapshot is not None and evidence_steps is not None:
            write_sidecar(
                final_path.with_suffix(".evidence.json"),
                self._evidence_snapshot,
                evidence_steps,
            )

        total_duration = time.time() - start_time
        summary_metrics = {
            "total_duration_sec": round(total_duration, 2),
            "structure_detail_score": round(structure_detail, 3),
            "output_file": str(final_path),
            "transcript_length_chars": len(transcript_content),
        }
        logger.info(f"Notes generation summary: {json.dumps(summary_metrics)}")
        logger.info(f"Notes generation completed successfully: {final_path}")

        return final_path

    # ---------------- Core text call ----------------

    def _extract_output_text(self, resp: Any) -> str:
        """
        Extract text from a Responses API response.
        """
        text = getattr(resp, "output_text", None)
        if text:
            return str(text).strip()

        try:
            outputs = getattr(resp, "output", None)
            if outputs:
                buff: list[str] = []
                for item in outputs:
                    typ = getattr(item, "type", None) or (
                        isinstance(item, dict) and item.get("type")
                    )
                    if typ == "message":
                        message = getattr(item, "content", None)
                        if message is None and isinstance(item, dict):
                            message = item.get("content")
                        if isinstance(message, list):
                            for part in message:
                                if isinstance(part, dict) and part.get("type") == "output_text":
                                    t = part.get("text")
                                    if t:
                                        buff.append(str(t))
                    elif typ == "output_text":
                        content = getattr(item, "content", None)
                        if content:
                            buff.append(str(content))
                if buff:
                    return "\n".join(x.strip() for x in buff if x).strip()
        except Exception as e:
            logger.debug(f"Output parse error: {e}")

        return ""

    def _build_json_schema_prompt_hint(self, schema: dict[str, Any]) -> str:
        """
        Prompt fallback to approximate strict JSON via schema description.
        """
        return (
            "Return ONLY valid JSON that strictly conforms to this JSON Schema.\n\n"
            "JSON SCHEMA (Draft-07 shape):\n"
            + json.dumps(schema, indent=2)
            + "\n\nDo not include any explanations or markdown, only the JSON object."
        )

    def _repair_json_lenient(self, s: str) -> str:
        """
        Lightweight JSON fixer for common issues if the model returns near-JSON in fallback mode.
        """
        import re

        raw = s.strip()

        # Trim code fences if present
        if raw.startswith("```"):
            raw = raw.strip("`").lstrip()
            if raw.lower().startswith("json"):
                raw = raw[4:].lstrip()

        # Remove any text before the first {
        first_brace = raw.find("{")
        if first_brace > 0:
            raw = raw[first_brace:]

        # Remove any text after the last }
        last_brace = raw.rfind("}")
        if last_brace > 0 and last_brace < len(raw) - 1:
            raw = raw[: last_brace + 1]

        # Fix missing commas between array elements (common Grok issue)
        # Pattern: "text" "text" should be "text", "text"
        raw = re.sub(r'"\s+"', '", "', raw)

        # Fix missing commas between array elements with newlines
        # Pattern: "text"\n"text" should be "text",\n"text"
        raw = re.sub(r'"\s*\n\s*"', '",\n"', raw)

        # Balance braces if obviously off by one
        open_braces = raw.count("{")
        close_braces = raw.count("}")
        if open_braces > close_braces:
            raw = raw + ("}" * (open_braces - close_braces))
        elif close_braces > open_braces:
            # Remove extra closing braces from the end
            diff = close_braces - open_braces
            for _ in range(diff):
                last_close = raw.rfind("}")
                if last_close > 0:
                    raw = raw[:last_close] + raw[last_close + 1 :]

        # Balance brackets - add missing ] before the final }
        open_brackets = raw.count("[")
        close_brackets = raw.count("]")
        if open_brackets > close_brackets:
            # Find the last } and insert ] before it
            last_brace_pos = raw.rfind("}")
            if last_brace_pos > 0:
                missing_brackets = "]" * (open_brackets - close_brackets)
                raw = raw[:last_brace_pos] + missing_brackets + raw[last_brace_pos:]
            else:
                raw = raw + ("]" * (open_brackets - close_brackets))

        # Remove trailing commas in common places
        raw = re.sub(r",(\s*[}\]])", r"\1", raw)

        # Fix common quote issues
        raw = raw.replace('\\"', '"')  # Unescape quotes

        return raw

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(_should_retry_api_error),
        reraise=True,
    )
    def _call_gpt5_api(
        self,
        input_text: str,
        reasoning_effort: str = "medium",
        verbosity: str = "low",
        phase: str = "unknown",
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """
        Call AI provider with retry logic (provider-agnostic).

        Args:
            input_text: Input prompt text
            reasoning_effort: minimal | low | medium | high (ignored for non-OpenAI providers)
            verbosity: low | medium | high (ignored for non-OpenAI providers)
            phase: phase name for telemetry
            json_schema: optional JSON schema for strict structured output

        Returns:
            (response content string, metrics dict)
        """
        try:
            start_time = time.time()

            # Use provider if available, otherwise fall back to OpenAI client
            provider = self.provider
            if self.use_provider:
                if provider is None:
                    raise APIError("Provider mode enabled but no provider is configured")
                # Provider-agnostic path
                messages = [{"role": "user", "content": input_text}]

                # Determine max tokens based on phase
                max_tokens = 4000 if json_schema else 2000

                if json_schema is None:
                    response = provider.chat_completion(messages=messages, max_tokens=max_tokens)
                else:
                    response = provider.chat_completion_with_json(
                        messages=messages, json_schema=json_schema, max_tokens=max_tokens
                    )

                content = response["content"]
                usage_info = response.get("usage", {})
                tokens_used = usage_info.get("total_tokens", 0)
                cost_usd = usage_info.get("cost_usd", usage_info.get("estimated_cost_usd"))
                cost_source = usage_info.get("cost_source")

            else:
                # OpenAI Responses API path (legacy)
                prompt_text = input_text
                if json_schema is not None:
                    prompt_text = (
                        self._build_json_schema_prompt_hint(json_schema) + "\n\n" + input_text
                    )

                params: dict[str, Any] = {
                    "model": self.config.model,
                    "input": [
                        {"role": "user", "content": [{"type": "input_text", "text": prompt_text}]}
                    ],
                    "reasoning": {"effort": reasoning_effort},
                    "text": {"verbosity": verbosity},
                }

                resp = self.client.responses.create(**params)

                # Defensive retry only if server marks response incomplete due to a cap
                if getattr(resp, "status", None) == "incomplete":
                    inc = getattr(resp, "incomplete_details", None)
                    reason = getattr(inc, "reason", None) if inc else None
                    if reason == "max_output_tokens":
                        logger.warning(
                            "Server reported max_output_tokens cap; retrying with lower reasoning."
                        )
                        params["reasoning"] = {"effort": "low"}
                        resp = self.client.responses.create(**params)

                content = self._extract_output_text(resp)
                if not content:
                    status = getattr(resp, "status", None)
                    inc = getattr(resp, "incomplete_details", None)
                    inc_reason = getattr(inc, "reason", None) if inc else None
                    raise APIError(
                        f"Empty response. status={status}, incomplete_reason={inc_reason}"
                    )

                usage = getattr(resp, "usage", None)
                tokens_used = getattr(usage, "total_tokens", 0) if usage else 0
                cost_usd = None
                cost_source = None

            if not content:
                raise APIError("Empty response from AI provider")

            provider_name_for_metrics = (
                provider.config.provider_name if provider is not None else "openai"
            )
            metrics = {
                "phase": phase,
                "duration_sec": round(time.time() - start_time, 2),
                "tokens": tokens_used,
                "provider": provider_name_for_metrics,
                "model": self.config.model,
                "structured_output": json_schema is not None,
            }
            if cost_usd is not None:
                metrics["cost_usd"] = round(float(cost_usd), 8)
                metrics["cost_source"] = cost_source or "unknown"
            logger.info(f"AI API metrics: {json.dumps(metrics)}")
            return content.strip(), metrics

        except Exception as e:
            logger.error(f"AI API call failed: {e}")
            raise APIError(f"AI API call failed: {e}") from e

    # ---------------- Pipeline Steps ----------------

    def _read_transcript(self, path: Path, *, evidence: bool = False) -> dict[str, str]:
        if not path.exists():
            raise NotesGenerationError(f"Transcript file not found: {path}")
        if not path.is_file():
            raise NotesGenerationError(f"Path is not a file: {path}")
        try:
            data = read_transcript_bytes(path)
            content = load_transcript_text(path, data=data)
            self._evidence_snapshot = snapshot_from_text(content, data) if evidence else None
        except Exception as e:
            raise NotesGenerationError(f"Failed to read transcript: {e}")

        metadata = self._extract_metadata(content)
        logger.debug(
            f"Read transcript: {len(content)} chars, meeting={metadata.get('meeting_name')}"
        )
        return {
            "content": transcript_body(content),
            "meeting_name": metadata.get("meeting_name", "Transcript"),
            "date": metadata.get("date", ""),
            "duration": metadata.get("duration", ""),
        }

    def _validate_transcript(self, content: str) -> None:
        """
        Validate transcript meets minimum requirements.

        Args:
            content: Transcript content

        Raises:
            TranscriptTooShortError: If transcript is too short
        """
        words = content.split()
        word_count = len(words)

        if word_count < 100:
            raise TranscriptTooShortError(
                f"Transcript is too short ({word_count} words). Need at least 100 words for analysis."
            )

        logger.debug(f"Transcript validation passed: {word_count} words")

    def _extract_metadata(self, content: str) -> dict[str, str]:
        metadata: dict[str, str] = {}
        lines = content.split("\n")
        for line in lines[:10]:
            line = line.strip()
            if line.startswith("Meeting:"):
                metadata["meeting_name"] = line.replace("Meeting:", "").strip()
            elif line.startswith("Date:"):
                metadata["date"] = line.replace("Date:", "").strip()
            elif line.startswith("Duration:"):
                metadata["duration"] = line.replace("Duration:", "").strip()
        return metadata

    def _generate_summary(self, transcript: str) -> str:
        logger.info("Generating summary...")
        prompt = summary_prompt(transcript)
        try:
            summary, _ = self._call_gpt5_api(
                prompt, reasoning_effort="medium", verbosity="low", phase="summary"
            )
            logger.info(f"Generated summary: {len(summary)} characters")
            return summary_prose(summary)
        except Exception as e:
            cause = _unwrap_retry_error(e)
            raise NotesGenerationError(
                f"Failed to generate summary: {_format_provider_error(cause)}"
            ) from cause

    def _combine_summaries(self, summaries: list[str]) -> str:
        """Synthesize one overview without feeding a long recording back to the model."""
        # The provider requests up to 2,000 tokens per summary. Four fit within the
        # 10,000-token local chunk budget, including room for the prompt.
        while len(summaries) > 1:
            combined = []
            for start in range(0, len(summaries), 4):
                group = summaries[start : start + 4]
                overview = (
                    self._generate_summary("\n\n".join(group)) if len(group) > 1 else group[0]
                )
                combined.append(overview)
            summaries = combined
        return summaries[0]

    def _generate_analytical_breakdown(self, transcript: str, summary: str) -> dict[str, Any]:
        logger.info("Generating analytical breakdown...")

        snapshot = self._evidence_snapshot_or_none()
        catalog = catalog_for_prompt(snapshot) if snapshot is not None else None
        prompt = breakdown_prompt(transcript, summary, evidence_catalog=catalog)
        schema = (
            evidence_breakdown_schema(BREAKDOWN_SCHEMA) if catalog is not None else BREAKDOWN_SCHEMA
        )
        try:
            response_text, _ = self._call_gpt5_api(
                prompt,
                reasoning_effort="low",
                verbosity="low",
                phase="breakdown",
                json_schema=schema,
            )
            try:
                breakdown = cast(dict[str, Any], json.loads(response_text))
            except json.JSONDecodeError as e1:
                logger.debug(f"Initial JSON parse failed: {e1}, attempting repair...")
                try:
                    repaired = self._repair_json_lenient(response_text)
                    breakdown = cast(dict[str, Any], json.loads(repaired))
                    logger.debug("JSON repair successful")
                except json.JSONDecodeError as e2:
                    logger.error(f"JSON repair failed: {e2}")
                    logger.error("Unparseable provider response length: %d", len(response_text))
                    if os.getenv("SCRIBE_DEBUG_JSON"):
                        logger.error(
                            "SCRIBE_DEBUG_JSON is set, but content-bearing response dumps "
                            "are disabled to protect transcript privacy"
                        )
                    raise ValidationError(f"Invalid JSON response: {e2}. Original error: {e1}")
            self._validate_breakdown_keys(breakdown)
            logger.info(f"Generated breakdown with {len(breakdown)} sections")
            return breakdown
        except json.JSONDecodeError as e:
            provider_name = (
                self.provider.config.provider_name
                if self.use_provider and self.provider is not None
                else "OpenAI"
            )
            raise ValidationError(f"Invalid JSON response from {provider_name}: {e}")
        except Exception as e:
            cause = _unwrap_retry_error(e)
            raise NotesGenerationError(
                f"Failed to generate analytical breakdown: {_format_provider_error(cause)}"
            ) from cause

    def _refine_and_polish(self, transcript: str, breakdown: dict[str, Any]) -> dict[str, Any]:
        logger.info("Refining and polishing breakdown...")

        snapshot = self._evidence_snapshot_or_none()
        catalog = catalog_for_prompt(snapshot) if snapshot is not None else None
        prompt = refinement_prompt(transcript, breakdown, evidence_catalog=catalog)
        schema = (
            evidence_breakdown_schema(BREAKDOWN_SCHEMA) if catalog is not None else BREAKDOWN_SCHEMA
        )
        try:
            response_text, _ = self._call_gpt5_api(
                prompt,
                reasoning_effort="low",
                verbosity="low",
                phase="refinement",
                json_schema=schema,
            )
            try:
                refined_breakdown = cast(dict[str, Any], json.loads(response_text))
            except json.JSONDecodeError:
                # Try to repair JSON
                try:
                    refined_breakdown = cast(
                        dict[str, Any], json.loads(self._repair_json_lenient(response_text))
                    )
                except json.JSONDecodeError as repair_error:
                    # Repair failed, use original (this is fine - refinement is optional)
                    logger.debug(
                        f"Refinement JSON repair failed, using original breakdown: {repair_error}"
                    )
                    return breakdown

            for key in BREAKDOWN_KEYS:
                if key not in refined_breakdown:
                    logger.debug(f"Refinement lost section {key}, keeping original")
                    refined_breakdown[key] = breakdown.get(key, [])
            self._validate_breakdown_keys(refined_breakdown)
            return refined_breakdown
        except json.JSONDecodeError as e:
            # This is fine - refinement is optional, original is good enough
            logger.debug(f"Refinement produced invalid JSON, using original: {e}")
            return breakdown
        except Exception as e:
            logger.debug(f"Refinement failed, using original: {e}")
            return breakdown

    # ---------------- Segmentation & Merge for Ultra-long Transcripts ----------------

    def _chunk_token_budget(self) -> int:
        """Per-chunk token budget sized to the active provider's context window.

        Large-context cloud models keep the original generous budget; local Ollama
        models use a small budget that fits a typical ~16K context with room for the
        prompt scaffold and the generated notes, so chunk content is not truncated.
        """
        if self.provider is not None:
            name = (self.provider.config.provider_name or "").lower()
            if "ollama" in name:
                return 10_000
        return 220_000

    def _segment_for_full_coverage(
        self, text: str, approx_token_per_chunk: int = 220_000, overlap_tokens: int = 2_000
    ) -> list[str] | None:
        """
        Deterministic, overlap-aware segmentation that guarantees every character is processed.
        Returns None if the text seems short enough for a single pass.

        Approximate 1 token ~ 4 characters (conservative).
        """
        char_per_token = 4
        size = approx_token_per_chunk * char_per_token
        if size <= 0 or overlap_tokens < 0:
            raise ValueError("Chunk size must be positive and overlap nonnegative")
        overlap = min(overlap_tokens * char_per_token, size // 2)
        if len(text) <= size:
            return None

        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                # Prefer a complete line only if it adds substantial new text.
                # A newline in the previous chunk's overlap is not a new boundary.
                minimum = start + overlap + (size - overlap) // 2
                newline = text.rfind("\n", minimum, end)
                if newline >= 0:
                    end = newline + 1
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
        return chunks

    def _merge_breakdowns(self, parts: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Lossless union of multiple breakdowns with simple de-dup on exact sentences.
        Conflicts are preserved as distinct bullets.
        """
        merged: dict[str, list[Any]] = {k: [] for k in BREAKDOWN_KEYS}
        seen: dict[str, set[str]] = {k: set() for k in BREAKDOWN_KEYS}
        next_step_parts: list[list[Any]] = []
        for b in parts:
            next_step_parts.append(list(b.get("next_steps", [])))
            for k in BREAKDOWN_KEYS:
                if k == "next_steps":
                    continue
                for bullet in b.get(k, []):
                    if not isinstance(bullet, str):
                        continue
                    s = bullet.strip()
                    if s and s not in seen[k]:
                        merged[k].append(s)
                        seen[k].add(s)
        if self._evidence_snapshot_or_none() is not None:
            merged["next_steps"] = merge_step_objects(next_step_parts)
        else:
            for bullet in (item for part in next_step_parts for item in part):
                if not isinstance(bullet, str):
                    continue
                s = bullet.strip()
                if s and s not in seen["next_steps"]:
                    merged["next_steps"].append(s)
                    seen["next_steps"].add(s)
        return merged

    # ---------------- Validation, Formatting, Helpers ----------------

    def _evidence_snapshot_or_none(self) -> Any:
        """Return the evidence snapshot, including for partially built test objects."""
        return getattr(self, "_evidence_snapshot", None)

    def _validate_breakdown_keys(self, breakdown: dict[str, Any]) -> None:
        evidence = self._evidence_snapshot_or_none() is not None
        for key in BREAKDOWN_KEYS:
            if key not in breakdown:
                raise ValidationError(f"Missing required section: {key}")
            values = breakdown[key]
            if key == "next_steps" and evidence:
                if not isinstance(values, list):
                    raise ValidationError("Section next_steps must be a list")
                # Item shape is checked locally. A string or partial object is
                # unverified, not a reason to discard the rest of the note.
                continue
            if not isinstance(values, list) or not all(
                isinstance(bullet, str) for bullet in values
            ):
                raise ValidationError(f"Section {key} must be a list of strings")

    def _validate_output(self, breakdown: dict[str, Any]) -> float:
        """
        Structure and detail diagnostic from 0 to 1.

        This counts section shape and bullet detail. It is not a factual
        confidence score and it is not a source-faithfulness verdict.
        """
        logger.debug("Scoring structure and detail...")

        confidence_score = 0.0
        max_score = 100.0

        sections_found = sum(key in breakdown for key in BREAKDOWN_KEYS)
        section_score = (sections_found / len(BREAKDOWN_KEYS)) * 40
        confidence_score += section_score

        # Content quality (60)
        total_bullets = 0
        quality_bullets = 0
        for _, bullets in breakdown.items():
            if isinstance(bullets, list):
                for bullet in bullets:
                    if isinstance(bullet, str) and bullet.strip():
                        total_bullets += 1
                        detail_indicators = [
                            len(bullet) > 50,
                            any(char.isdigit() for char in bullet),
                            bullet.count(" ") > 8,
                        ]
                        generic_phrases = [
                            "improve performance",
                            "enhance user experience",
                            "optimize system",
                            "increase efficiency",
                            "better integration",
                            "more scalable",
                        ]
                        has_generic = any(phrase in bullet.lower() for phrase in generic_phrases)
                        detail_score = sum(detail_indicators) - (2 if has_generic else 0)
                        if detail_score >= 2:
                            quality_bullets += 1

        if total_bullets > 0:
            quality_score = (quality_bullets / total_bullets) * 60
            confidence_score += quality_score

        final_confidence = min(confidence_score / max_score, 1.0)
        logger.debug(
            f"Validation complete: {sections_found}/{len(BREAKDOWN_KEYS)} sections, "
            f"{quality_bullets}/{total_bullets} quality bullets, "
            f"structure_detail={final_confidence:.3f}"
        )
        return final_confidence

    def _format_markdown(
        self, summary: str, breakdown: dict[str, Any], metadata: dict[str, str]
    ) -> str:
        return format_notes(summary, breakdown, metadata)

    def _write_notes(self, content: str, output_path: Path) -> Path:
        try:
            atomic_write(output_path, content)
            logger.info(f"Notes written to: {output_path}")
            return output_path
        except Exception as e:
            raise NotesGenerationError(f"Failed to write notes file: {e}")
