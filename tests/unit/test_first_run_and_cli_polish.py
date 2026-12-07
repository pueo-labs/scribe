"""Regression tests for first-run UX, notes errors, format validation, and verifier cache visibility."""

from __future__ import annotations

import io
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from scribe.cli import init as init_wizard
from scribe.cli.main import app
from scribe.core.transcription_review import complete_review
from scribe.models.config import ScribeConfig
from scribe.models.gpu import GPUConfig
from scribe.models.transcript import Transcript, TranscriptSegment
from scribe.utils.diagnostics import SystemDiagnostics
from scribe.utils.notes_generator import NotesGenerationError, NotesGenerator
from scribe.utils.review_checkpoint import (
    VerifierCacheStatus,
    resolve_cached_checkpoint,
    verifier_cache_status,
    verifier_populate_command,
)


def _console() -> Console:
    return Console(file=io.StringIO(), force_terminal=False, width=140)


def test_init_without_tty_hint_and_force_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "config.toml"
    monkeypatch.setattr(init_wizard, "CONFIG_PATH", config_path)
    monkeypatch.setattr("scribe.config_file.CONFIG_PATH", config_path)
    monkeypatch.setattr(init_wizard.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(init_wizard, "_default_output_folder", lambda: str(tmp_path / "out"))

    console = _console()
    written = init_wizard.run_wizard(console=console, force=False)
    output = " ".join(console.file.getvalue().split())  # type: ignore[union-attr]
    assert written == config_path
    assert config_path.is_file()
    assert "Re-run in an interactive terminal for the full wizard." in output
    assert "scribe init --force` for full wizard" not in output

    # Re-running --force without a TTY must overwrite safe defaults instead of aborting on Prompt.ask.
    console_force = _console()
    with patch("scribe.cli.init.Prompt.ask", side_effect=AssertionError("must not prompt")):
        overwritten = init_wizard.run_wizard(console=console_force, force=True)
    force_output = " ".join(console_force.file.getvalue().split())  # type: ignore[union-attr]
    assert overwritten == config_path
    assert "Overwriting config with safe defaults." in force_output
    assert "interactive terminal" in force_output


def test_notes_loopback_connection_refused_does_not_retry_or_show_retry_error() -> None:
    provider = Mock()
    provider.config = SimpleNamespace(provider_name="ollama", model="qwen3.5:2b", api_key="ollama")

    def refused_ollama(*_args: object, **_kwargs: object) -> dict[str, object]:
        cause = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
        raise RuntimeError(
            "Ollama request failed (model 'qwen3.5:2b'). Is the Ollama server running at "
            "http://localhost:11434? Original error: <urlopen error [Errno 111] Connection refused>"
        ) from cause

    provider.chat_completion.side_effect = refused_ollama
    with patch("scribe.providers.get_provider", return_value=provider):
        generator = NotesGenerator(provider_name="ollama")

    with pytest.raises(NotesGenerationError) as exc_info:
        generator._generate_summary("word " * 150)

    message = str(exc_info.value)
    assert provider.chat_completion.call_count == 1
    assert "RetryError" not in message
    assert "Ollama is not running at http://localhost:11434" in message


def test_notes_transient_network_failure_unwraps_retry_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Mock()
    provider.config = SimpleNamespace(
        provider_name="openai", model="gpt-6.2-sol", api_key="sk-test"
    )
    provider.chat_completion.side_effect = ConnectionError("Connection error.")
    with patch("scribe.providers.get_provider", return_value=provider):
        generator = NotesGenerator(provider_name="openai")

    # Avoid sleeping during retry backoff in unit tests.
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda _secs: None)

    with pytest.raises(NotesGenerationError) as exc_info:
        generator._generate_summary("word " * 150)

    message = str(exc_info.value)
    assert provider.chat_completion.call_count == 3
    assert "RetryError" not in message
    assert "Future at 0x" not in message
    assert "Connection error." in message


def test_missing_verifier_checkpoint_reports_plain_message_and_populate_command(
    tmp_path: Path,
) -> None:
    class LocalEntryNotFoundError(FileNotFoundError):
        pass

    with patch(
        "faster_whisper.utils.download_model",
        side_effect=LocalEntryNotFoundError("Cannot find an appropriate cached snapshot folder"),
    ) as mock_download:
        with pytest.raises(LocalEntryNotFoundError):
            resolve_cached_checkpoint("large-v3-turbo")

    mock_download.assert_called_once_with("turbo", local_files_only=True)

    # Also test verifier_cache_status directly with patched download_model.
    with patch(
        "faster_whisper.utils.download_model",
        side_effect=LocalEntryNotFoundError("Cannot find an appropriate cached snapshot folder"),
    ):
        uncached = verifier_cache_status("large-v3-turbo")
    assert uncached.cached is False
    assert uncached.populate_command == verifier_populate_command("large-v3-turbo")
    assert uncached.reason is not None
    assert "LocalEntryNotFoundError" not in uncached.reason

    source = tmp_path / "clip.wav"
    source.write_bytes(b"RIFF0000WAVEfmt ")
    primary_path = tmp_path / "clip_transcription.txt"
    primary_path.write_text("Synthetic speech.\n", encoding="utf-8")
    primary = Transcript(
        segments=[TranscriptSegment(0.0, 1.0, "Synthetic speech.")],
        language="en",
        duration=1.0,
        backend="faster-whisper",
        model="tiny",
    )
    config = ScribeConfig(
        _env_file=None,
        output_folder=tmp_path / "out",
        log_folder=tmp_path / "logs",
    )
    gpu = GPUConfig(has_gpu=False)

    with patch(
        "scribe.core.transcription_review.bounded_pass",
        side_effect=LocalEntryNotFoundError(
            "Cannot find an appropriate cached snapshot folder for the specified revision"
        ),
    ):
        receipt, _artifacts = complete_review(config, gpu, source, primary, None)

    assert receipt.status == "partial"
    assert receipt.error is not None
    assert "LocalEntryNotFoundError" not in receipt.error
    assert "large-v3-turbo" in receipt.error
    assert "download_model" in receipt.error
    assert "--quality accurate" in receipt.error


def test_doctor_and_info_report_verifier_cache_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ScribeConfig(
        _env_file=None,
        output_folder=tmp_path / "out",
        log_folder=tmp_path / "logs",
    )
    missing = VerifierCacheStatus(
        model="large-v3-turbo",
        cached=False,
        path=None,
        populate_command=verifier_populate_command("large-v3-turbo"),
        reason="not cached",
    )
    present = VerifierCacheStatus(
        model="large-v3-turbo",
        cached=True,
        path=tmp_path / "checkpoint",
        populate_command=verifier_populate_command("large-v3-turbo"),
    )

    diagnostics = SystemDiagnostics()
    with (
        patch("scribe.models.config.ScribeConfig", return_value=config),
        patch("scribe.utils.review_checkpoint.verifier_cache_status", return_value=missing),
    ):
        warn_result = diagnostics.check_acoustic_review_cache()
    assert warn_result.status == "warn"
    assert "large-v3-turbo not cached" in warn_result.message
    assert "partial" in warn_result.message
    assert warn_result.fix_suggestion is not None
    assert "download_model" in warn_result.fix_suggestion

    with (
        patch("scribe.models.config.ScribeConfig", return_value=config),
        patch("scribe.utils.review_checkpoint.verifier_cache_status", return_value=present),
    ):
        pass_result = diagnostics.check_acoustic_review_cache()
    assert pass_result.status == "pass"
    assert "cached locally" in pass_result.message

    runner = CliRunner()
    monkeypatch.setenv("SCRIBE_OUTPUT_FOLDER", str(tmp_path / "out"))
    with (
        patch("scribe.cli.system.shutil.which", return_value="/synthetic/ffmpeg"),
        patch("scribe.utils.review_checkpoint.verifier_cache_status", return_value=missing),
    ):
        info_result = runner.invoke(app, ["info"])
    assert info_result.exit_code == 0, info_result.output
    normalized = " ".join(info_result.output.split())
    assert "large-v3-turbo not cached" in normalized
    assert "download_model" in normalized
