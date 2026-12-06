"""
Unit tests for CLI commands.

Tests command-line interface including argument parsing,
command execution, and error handling.
"""

import json
import re
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from scribe.cli.main import app
from scribe.core.recorder import OBSPreflightResult
from scribe.exceptions import ScribeError


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences for stable CLI assertions across environments."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.fixture
def cli_runner():
    """Create CLI test runner."""
    return CliRunner()


@pytest.fixture
def mock_config():
    """Mock ScribeConfig."""
    config = Mock()
    config.output_folder = Path("/test/output")
    config.log_folder = Path("/test/logs")
    config.default_model = "large-v3"
    config.default_language = "en"
    config.default_method = "auto"
    config.openai_api_key = "sk-test-key"
    config.keep_intermediate_files = False
    return config


class TestFeatureFlagResolution:
    """The paid notes/joke/meme features are tri-state per-run overrides."""

    @pytest.mark.parametrize(
        ("override", "config_default", "expected"),
        [
            (None, True, True),  # no flag -> follow config (on)
            (None, False, False),  # no flag -> follow config (off)
            (True, False, True),  # --feature forces on despite config off
            (False, True, False),  # --no-feature forces off despite config on
        ],
    )
    def test_resolve_feature_truth_table(self, override, config_default, expected):
        from scribe.cli.main import _resolve_feature

        assert _resolve_feature(override, config_default) is expected

    @pytest.mark.parametrize("command", ["transcribe", "url", "record", "batch"])
    @pytest.mark.parametrize("feature", ["notes", "joke", "meme"])
    def test_paired_toggle_flags_exposed(self, cli_runner, command, feature):
        """Every file-producing command exposes --<feature>/--no-<feature>."""
        result = cli_runner.invoke(app, [command, "--help"])
        text = _strip_ansi(result.output)
        assert f"--{feature}" in text
        assert f"--no-{feature}" in text

    @pytest.mark.parametrize("flag", ["--meme", "--no-meme", "--joke", "--notes"])
    def test_feature_flags_are_recognized_options(self, cli_runner, flag):
        """Both the new opt-in and the legacy --no-* flags must parse as options.

        The missing input file still aborts (file validation), but an
        unrecognized option would instead surface a distinct 'No such option'
        usage error - which must never happen for these flags.
        """
        result = cli_runner.invoke(app, ["transcribe", "missing.mp4", flag])
        assert "No such option" not in _strip_ansi(result.output)


class TestCLIHelp:
    """Test CLI help and version commands."""

    def test_main_help(self, cli_runner):
        """Test main help command shows available commands."""
        result = cli_runner.invoke(app, ["--help"])

        assert result.exit_code == 0
        assert "transcribe" in result.stdout
        assert "joke" in result.stdout
        assert "info" in result.stdout
        assert "help" in result.stdout

        output = _strip_ansi(result.stdout)
        registered_commands = {
            command.name or command.callback.__name__.replace("_", "-")
            for command in app.registered_commands
            if command.callback is not None
        }
        missing = sorted(command for command in registered_commands if command not in output)
        assert missing == []

    def test_transcribe_help(self, cli_runner):
        """Test transcribe command help."""
        result = cli_runner.invoke(app, ["transcribe", "--help"])
        output = _strip_ansi(result.stdout)

        assert result.exit_code == 0
        assert "audio" in output.lower() or "video" in output.lower()
        assert "--method" in output
        assert "--model" in output
        assert "--language" in output
        assert "--no-joke" in output
        assert "scribe[diarize]" in output
        assert "openrouter" in output

    def test_voice_help_preserves_extra_names(self, cli_runner):
        """Rich help must not consume bracketed Python extra names as markup."""
        for command in ("listen", "say"):
            result = cli_runner.invoke(app, [command, "--help"])
            output = _strip_ansi(result.stdout)

            assert result.exit_code == 0
            assert "scribe[voice]" in output

    def test_record_help(self, cli_runner):
        """Test record command help."""
        result = cli_runner.invoke(app, ["record", "--help"])
        output = _strip_ansi(result.stdout)

        assert result.exit_code == 0
        assert "--name" in output

    def test_joke_help(self, cli_runner):
        """Test joke command help."""
        result = cli_runner.invoke(app, ["joke", "--help"])

        assert result.exit_code == 0
        assert "transcript" in result.stdout.lower()

    def test_info_help(self, cli_runner):
        """Test info command help."""
        result = cli_runner.invoke(app, ["info", "--help"])

        assert result.exit_code == 0

    def test_version_command(self, cli_runner):
        """Test version command shows version."""
        result = cli_runner.invoke(app, ["version"])

        assert result.exit_code == 0
        assert "Scribe" in result.stdout
        # Should show version number (format: X.Y.Z)


class TestTranscribeCommand:
    """Test transcribe command functionality."""

    def test_transcribe_missing_file(self, cli_runner):
        """Test transcribe with nonexistent file fails."""
        result = cli_runner.invoke(app, ["transcribe", "nonexistent.mp4"])

        assert result.exit_code != 0

    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_explicit_openrouter_without_key_fails_before_processing(
        self, config_class, transcriber_class, cli_runner, tmp_path
    ):
        source = tmp_path / "authorized.wav"
        source.write_bytes(b"audio")
        config = Mock(
            openrouter_api_key=None,
            openai_api_key=None,
            output_folder=tmp_path,
            log_folder=tmp_path,
            default_model="large-v3",
            default_language="en",
            keep_intermediate_files=False,
            enable_speaker_diarization=False,
        )
        config_class.return_value = config

        result = cli_runner.invoke(
            app,
            [
                "transcribe",
                str(source),
                "--method",
                "openrouter",
                "--openrouter-max-spend",
                "2.50",
            ],
        )

        assert result.exit_code == 1
        assert "OPENROUTER_API_KEY" in _strip_ansi(result.output)
        config_class.assert_called_once_with(openrouter_max_spend_usd=2.5)
        transcriber_class.assert_not_called()

    @patch("scribe.utils.audio.get_audio_duration")
    @patch("scribe.utils.unified_progress.UnifiedProgress")
    @patch("scribe.cli.main.txt_to_docx")
    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.validate_file_path")
    @patch("scribe.cli.main.TranscriptionSession")
    @patch("scribe.cli.main.setup_logging")
    def test_transcribe_basic_flow(
        self,
        mock_logging,
        mock_session,
        mock_validate,
        mock_transcriber_class,
        mock_config_class,
        mock_docx,
        mock_progress,
        mock_duration,
        cli_runner,
        tmp_path,
    ):
        """Test basic transcribe command flow."""
        # Setup mocks
        test_file = tmp_path / "test.mp4"
        test_file.write_text("fake audio")

        mock_config = Mock()
        mock_config.output_folder = tmp_path
        mock_config.log_folder = tmp_path
        mock_config.openai_api_key = None  # Disable joke/meme/notes generation
        mock_config.keep_intermediate_files = False
        mock_config.enable_notes = False  # Disable notes
        mock_config_class.return_value = mock_config

        mock_validate.return_value = test_file

        mock_session_inst = Mock()
        mock_session_inst.add_file = Mock()
        mock_session_inst.complete = Mock()
        mock_session_inst.save_summary = Mock(return_value=None)
        mock_session_inst.docx_file = None
        mock_session_inst.meme_file = None
        mock_session_inst.joke_data = None
        mock_session_inst.__getitem__ = Mock(side_effect=KeyError)  # Make it not subscriptable
        mock_session.create.return_value = mock_session_inst

        transcript_path = tmp_path / "transcript.txt"
        transcript_path.write_text("Test transcript")

        mock_transcriber = Mock()
        mock_transcriber.choose_method.return_value = "openai"
        mock_transcriber.transcribe.return_value = transcript_path
        mock_transcriber.cleanup_intermediate_files.return_value = []
        mock_transcriber_class.return_value = mock_transcriber

        mock_progress_inst = mock_progress.return_value
        mock_progress_inst.frame_delay = 0.1
        mock_progress_inst.update_phase = Mock()
        mock_progress_inst.refresh = Mock()
        mock_progress_inst.complete = Mock()
        mock_progress_inst.start = Mock()
        mock_progress_inst.stop = Mock()

        mock_duration.return_value = 600.0  # 10 minutes

        docx_path = tmp_path / "transcript.docx"
        mock_docx.return_value = docx_path

        # Run command with flags to disable optional features
        result = cli_runner.invoke(
            app, ["transcribe", str(test_file), "--no-joke", "--no-notes", "--no-meme"]
        )

        # Verify
        if result.exit_code != 0:
            print(f"STDOUT: {result.stdout}")
            print(f"STDERR: {result.stderr}")
            if result.exception:
                print(f"EXCEPTION: {result.exception}")
        assert result.exit_code == 0
        mock_transcriber.transcribe.assert_called_once()

    @patch("scribe.cli.main.ScribeConfig")
    def test_transcribe_with_method_option(self, mock_config_class, cli_runner, tmp_path):
        """Test transcribe with --method option."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake audio")

        mock_config = Mock()
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--method", "local"])

        # Command should parse successfully (may fail on execution, that's OK)
        assert "--method" in str(result) or result.exit_code in [0, 1]

    @patch("scribe.cli.main.ScribeConfig")
    def test_transcribe_with_model_option(self, mock_config_class, cli_runner, tmp_path):
        """Test transcribe with --model option."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake audio")

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--model", "medium"])

        # Command should parse successfully
        assert "--model" in str(result) or result.exit_code in [0, 1]

    @patch("scribe.cli.main.ScribeConfig")
    def test_transcribe_with_language_option(self, mock_config_class, cli_runner, tmp_path):
        """Test transcribe with --language option."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake audio")

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--language", "es"])

        # Command should parse successfully
        assert "--language" in str(result) or result.exit_code in [0, 1]

    @patch("scribe.cli.main.ScribeConfig")
    def test_transcribe_with_no_joke_flag(self, mock_config_class, cli_runner, tmp_path):
        """Test transcribe with --no-joke flag."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake audio")

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--no-joke"])

        # Command should parse successfully
        assert "--no-joke" in str(result) or result.exit_code in [0, 1]

    @patch("scribe.cli.main.ScribeConfig")
    def test_transcribe_with_keep_all_flag(self, mock_config_class, cli_runner, tmp_path):
        """Test transcribe with --keep-all flag."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake audio")

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--keep-all"])

        # Command should parse successfully
        assert "--keep-all" in str(result) or result.exit_code in [0, 1]


class TestRecordCommand:
    """Test record command functionality."""

    def test_record_help_shows_options(self, cli_runner):
        """Test record command help shows all options."""
        result = cli_runner.invoke(app, ["record", "--help"])
        output = _strip_ansi(result.stdout)

        assert result.exit_code == 0
        assert "--name" in output
        assert "--check" in output

    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.OBSRecorder")
    def test_record_command_structure(self, mock_recorder_class, mock_config_class, cli_runner):
        """Test record command basic structure."""
        mock_config = Mock()
        mock_config.output_folder = Path("/test")
        mock_config_class.return_value = mock_config

        mock_recorder = Mock()
        mock_recorder_class.return_value = mock_recorder

        # Just test that command is recognized
        result = cli_runner.invoke(app, ["record", "--help"])
        assert result.exit_code == 0

    def test_record_check_runs_preflight_only(self, cli_runner, monkeypatch):
        """`scribe record --check` should not prompt or instantiate the recorder flow."""
        called = {"preflight": False}

        def fake_preflight():
            called["preflight"] = True
            return 0

        monkeypatch.setattr("scribe.cli.main._run_obs_preflight", fake_preflight)

        result = cli_runner.invoke(app, ["record", "--check"])

        assert result.exit_code == 0
        assert called["preflight"] is True

    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.OBSRecorder")
    def test_record_check_escapes_preflight_markup(
        self, mock_recorder_class, mock_config_class, cli_runner
    ):
        """Preflight fixes may contain TOML sections like [obs]."""
        recorder = Mock()
        recorder.check_obs_preflight.return_value = OBSPreflightResult(
            status="fail",
            message="OBS WebSocket authentication failed",
            details=("configured section=[obs]",),
            fix_suggestion="Set [obs].password in ~/.scribe/config.toml.",
        )
        mock_recorder_class.return_value = recorder

        result = cli_runner.invoke(app, ["record", "--check"])
        output = _strip_ansi(result.stdout)

        assert result.exit_code == 1
        assert "[obs].password" in output
        assert "section=[obs]" in output


class TestRecShortcut:
    """Test 'rec' shortcut command."""

    def test_rec_help(self, cli_runner):
        """Test rec shortcut help."""
        result = cli_runner.invoke(app, ["rec", "--help"])
        output = _strip_ansi(result.stdout)

        assert result.exit_code == 0
        assert "rec" in output.lower() or "record" in output.lower()
        assert "--max-spend, --openrouter-max-spend" in output
        assert output.isascii()
        assert "--check" in output

    def test_rec_without_name(self, cli_runner):
        """Test rec command without name argument."""
        # Should prompt or use default
        result = cli_runner.invoke(app, ["rec", "--help"])
        assert result.exit_code == 0

    def test_rec_with_name(self, cli_runner):
        """Test rec command with name argument."""
        result = cli_runner.invoke(app, ["rec", "Test Meeting", "--help"])
        assert result.exit_code == 0

    def test_rec_check_runs_preflight_only(self, cli_runner, monkeypatch):
        """`scribe rec --check` should route to the read-only OBS preflight."""
        called = {"preflight": False}

        def fake_preflight():
            called["preflight"] = True
            return 0

        monkeypatch.setattr("scribe.cli.main._run_obs_preflight", fake_preflight)

        result = cli_runner.invoke(app, ["rec", "--check"])

        assert result.exit_code == 0
        assert called["preflight"] is True


class TestJokeCommand:
    """Test joke command functionality."""

    def test_joke_missing_file(self, cli_runner):
        """Test joke command with nonexistent file."""
        result = cli_runner.invoke(app, ["joke", "nonexistent.txt"])

        assert result.exit_code != 0

    def test_joke_invalid_file_type(self, cli_runner, tmp_path):
        """Test joke command with non-text file."""
        test_file = tmp_path / "test.mp4"
        test_file.write_text("fake content")

        result = cli_runner.invoke(app, ["joke", str(test_file)])

        assert result.exit_code != 0
        assert "text file" in result.stdout.lower()

    @patch.dict("os.environ", {"SCRIBE_ENABLE_JOKE_BAKEOFF": "false"})
    @patch("scribe.cli.main.generate_transcript_joke")
    def test_joke_success(self, mock_generate, cli_runner, tmp_path):
        """Test successful joke generation."""
        # Create test transcript
        test_file = tmp_path / "transcript.txt"
        test_file.write_text("Meeting transcript content")

        # Mock joke generation
        mock_generate.return_value = ("Test joke", "trickster")

        result = cli_runner.invoke(app, ["joke", str(test_file)])

        assert result.exit_code == 0
        assert "Test joke" in result.stdout
        assert "Joke:" in result.stdout

    @patch.dict("os.environ", {"SCRIBE_ENABLE_JOKE_BAKEOFF": "false"}, clear=False)
    @patch("scribe.cli.main.generate_transcript_joke")
    def test_joke_uses_explicit_non_openai_provider(self, mock_generate, cli_runner, tmp_path):
        """An explicit provider must not be blocked by a missing OpenAI key."""
        test_file = tmp_path / "transcript.txt"
        test_file.write_text("Meeting transcript")
        mock_generate.return_value = ("Provider joke", "observer")

        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "", "SCRIBE_OPENAI_API_KEY": ""},
            clear=False,
        ):
            result = cli_runner.invoke(app, ["joke", str(test_file), "--provider", "xai"])

        assert result.exit_code == 0
        assert mock_generate.call_args.kwargs["provider_name"] == "xai"

    @patch.dict("os.environ", {"SCRIBE_ENABLE_JOKE_BAKEOFF": "false"})
    @patch("scribe.cli.main.generate_transcript_joke")
    def test_joke_generation_failure(self, mock_generate, cli_runner, tmp_path):
        """Test joke command when generation fails."""
        test_file = tmp_path / "transcript.txt"
        test_file.write_text("Meeting transcript")

        # Mock generation failure
        mock_generate.return_value = None

        result = cli_runner.invoke(app, ["joke", str(test_file)])

        assert result.exit_code != 0
        assert "Failed" in result.stdout or "failed" in result.stdout


@pytest.mark.parametrize("provider", ["ollama", "openai", "openrouter"])
def test_notes_validates_only_the_selected_key(cli_runner, tmp_path, monkeypatch, provider):
    from scribe.utils import ollama_models

    monkeypatch.setenv("OPENROUTER_API_KEY", "malformed secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-synthetic")
    monkeypatch.setattr(ollama_models, "select_default_ollama_model", lambda *_args: "synthetic")
    transcript = tmp_path / "synthetic.txt"
    transcript.write_text("The synthetic meeting starts at nine.")
    result = cli_runner.invoke(app, ["notes", str(transcript), "--provider", provider])
    assert result.exit_code != 0
    normalized_output = " ".join(result.stdout.split())
    if provider == "openrouter":
        assert "Invalid OpenRouter API key format" in normalized_output
    else:
        assert "too short" in normalized_output.lower()
    assert "malformed secret" not in normalized_output


class TestInfoCommand:
    """Test info command functionality."""

    def test_cpu_summary_uses_selected_backend(self, cli_runner, monkeypatch):
        from scribe.core import backends

        monkeypatch.setenv("SCRIBE_LOCAL_BACKEND", "cpu")
        monkeypatch.setattr(backends, "backend_availability", lambda: {"cpu": True})
        with patch("scribe.cli.system.shutil.which", return_value="/synthetic/ffmpeg"):
            result = cli_runner.invoke(app, ["info"])
        assert result.exit_code == 0
        assert "$0 local ready: CPU transcription (int8)" in result.stdout

    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.GPUConfig")
    def test_info_shows_system_information(self, mock_gpu_class, mock_config_class, cli_runner):
        """Test info command displays system information."""
        # Mock config
        mock_config = Mock()
        mock_config.output_folder = Path("/test/output")
        mock_config.default_model = "large-v3"
        # Pydantic tracks explicitly-set fields here; empty means "left at default",
        # which is what lets the file quality profile choose the model.
        mock_config.model_fields_set = set()
        mock_config.transcription_quality = "accurate"
        mock_config.local_compute_type = None
        mock_config.auto_detect_language = True
        mock_config.primary_language = "en"
        mock_config.local_batch_size = None
        mock_config.local_backend = "auto"
        mock_config.default_language = "en"
        mock_config.openai_api_key = "sk-test"
        mock_config.openrouter_model = "openai/whisper-large-v3"
        mock_config.openrouter_max_spend_usd = 5.0
        mock_config.hf_token = None
        mock_config_class.return_value = mock_config

        # Mock GPU
        mock_gpu = Mock()
        mock_gpu.has_gpu = True
        mock_gpu.gpu_name = "NVIDIA RTX 4090"
        mock_gpu.gpu_memory_gb = 24.0
        mock_gpu.cuda_available = True
        mock_gpu.cuda_version = "12.4"
        mock_gpu.model_size = "large-v3"
        mock_gpu.beam_size = 10
        mock_gpu.use_fp16 = True
        mock_gpu.recommendation = "local"
        mock_gpu.reason = "RTX 4090 detected"
        mock_gpu.get_expected_speed = Mock(return_value="12.6x real-time")
        mock_gpu_class.detect.return_value = mock_gpu

        result = cli_runner.invoke(app, ["info"])

        assert result.exit_code == 0
        # Should show some system info
        assert len(result.stdout) > 100
        assert "$5.00 reported-cost guard" in result.stdout
        assert "·" not in result.stdout

    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.GPUConfig")
    def test_info_shows_gpu_status(self, mock_gpu_class, mock_config_class, cli_runner):
        """Test info command shows GPU status."""
        mock_config = Mock()
        mock_config.output_folder = Path("/test")
        mock_config.default_model = "large-v3"
        # Pydantic tracks explicitly-set fields here; empty means "left at default",
        # which is what lets the file quality profile choose the model.
        mock_config.model_fields_set = set()
        mock_config.transcription_quality = "accurate"
        mock_config.local_compute_type = None
        mock_config.auto_detect_language = True
        mock_config.primary_language = "en"
        mock_config.local_batch_size = None
        mock_config.local_backend = "auto"
        mock_config.default_language = "en"
        mock_config.openai_api_key = None
        mock_config.openrouter_model = "openai/whisper-large-v3"
        mock_config.openrouter_max_spend_usd = 5.0
        mock_config.hf_token = None
        mock_config_class.return_value = mock_config

        mock_gpu = Mock()
        mock_gpu.has_gpu = True
        mock_gpu.gpu_name = "NVIDIA RTX 4090"
        mock_gpu.gpu_memory_gb = 24.0
        mock_gpu.cuda_available = True
        mock_gpu.cuda_version = "12.4"
        mock_gpu.model_size = "large-v3"
        mock_gpu.beam_size = 10
        mock_gpu.use_fp16 = True
        mock_gpu.recommendation = "local"
        mock_gpu.reason = "GPU detected"
        mock_gpu.get_expected_speed = Mock(return_value="12x real-time")
        mock_gpu_class.detect.return_value = mock_gpu

        result = cli_runner.invoke(app, ["info"])

        assert result.exit_code == 0
        # Should mention GPU or CUDA
        assert (
            "gpu" in result.stdout.lower()
            or "cuda" in result.stdout.lower()
            or "nvidia" in result.stdout.lower()
        )

    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.GPUConfig")
    def test_info_shows_config_status(self, mock_gpu_class, mock_config_class, cli_runner):
        """Test info command shows configuration status."""
        mock_config = Mock()
        mock_config.output_folder = Path("/test/output")
        mock_config.default_model = "large-v3"
        # Pydantic tracks explicitly-set fields here; empty means "left at default",
        # which is what lets the file quality profile choose the model.
        mock_config.model_fields_set = set()
        mock_config.transcription_quality = "accurate"
        mock_config.local_compute_type = None
        mock_config.auto_detect_language = True
        mock_config.primary_language = "en"
        mock_config.local_batch_size = None
        mock_config.local_backend = "auto"
        mock_config.default_language = "en"
        mock_config.openai_api_key = "sk-test"
        mock_config.openrouter_model = "openai/whisper-large-v3"
        mock_config.openrouter_max_spend_usd = 5.0
        mock_config.hf_token = None
        mock_config_class.return_value = mock_config

        mock_gpu = Mock()
        mock_gpu.has_gpu = False
        mock_gpu.reason = "No GPU detected"
        mock_gpu.recommendation = "openai"
        mock_gpu_class.detect.return_value = mock_gpu

        result = cli_runner.invoke(app, ["info"])

        assert result.exit_code == 0
        # Should show config info
        assert "output" in result.stdout.lower() or "config" in result.stdout.lower()


class TestVersionCommand:
    """Test version command."""

    def test_version_shows_version_number(self, cli_runner):
        """Test version command shows version."""
        result = cli_runner.invoke(app, ["version"])

        assert result.exit_code == 0
        assert "Scribe" in result.stdout
        # Should contain version-like pattern (numbers and dots)
        assert any(char.isdigit() for char in result.stdout)


class TestErrorHandling:
    """Test CLI error handling."""

    @patch("scribe.cli.main.ScribeConfig")
    def test_scribe_error_handling(self, mock_config_class, cli_runner, tmp_path):
        """Test ScribeError is caught and displayed properly."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake")

        mock_config = Mock()
        mock_config_class.return_value = mock_config
        mock_config_class.side_effect = ScribeError("Test error", context={"key": "value"})

        result = cli_runner.invoke(app, ["transcribe", str(test_file)])

        assert result.exit_code != 0
        assert "Error" in result.stdout or "error" in result.stdout

    def test_invalid_command(self, cli_runner):
        """Test invalid command shows error."""
        result = cli_runner.invoke(app, ["invalid-command"])

        assert result.exit_code != 0

    def test_missing_required_argument(self, cli_runner):
        """Test missing required argument shows error."""
        result = cli_runner.invoke(app, ["transcribe"])

        assert result.exit_code != 0
        # Typer may output to stderr, just verify it failed
        assert result.exit_code == 2  # Typer uses exit code 2 for usage errors


class TestCommandAliases:
    """Test command aliases and shortcuts."""

    def test_rec_is_alias_for_record(self, cli_runner):
        """Test 'rec' command exists as shortcut."""
        result = cli_runner.invoke(app, ["rec", "--help"])

        assert result.exit_code == 0
        # Should show help for recording
        assert "record" in result.stdout.lower() or "rec" in result.stdout.lower()
        output = _strip_ansi(result.output)
        assert "--max-spend" in output
        assert "$0" in output
        assert "paid" in output


class TestArgumentValidation:
    """Test argument validation."""

    def test_invalid_method_value(self, cli_runner, tmp_path):
        """Test invalid --method value."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake")

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--method", "invalid"])

        assert result.exit_code != 0

    def test_invalid_model_value(self, cli_runner, tmp_path):
        """Test invalid --model value."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake")

        result = cli_runner.invoke(app, ["transcribe", str(test_file), "--model", "invalid"])

        assert result.exit_code != 0

    @pytest.mark.parametrize("value", [0.0, -1.0, 1000.01, float("inf"), float("nan")])
    def test_invalid_openrouter_max_spend_value(self, value):
        from typer import BadParameter

        from scribe.cli.main import _validate_openrouter_max_spend

        with pytest.raises(BadParameter, match="finite and greater than 0"):
            _validate_openrouter_max_spend(value)

    def test_openrouter_max_spend_accepts_five_dollars(self):
        from scribe.cli.main import _validate_openrouter_max_spend

        assert _validate_openrouter_max_spend(5.0) == 5.0


class TestOutputFormatting:
    """Test CLI output formatting."""

    @patch("scribe.cli.main.ScribeConfig")
    @patch("scribe.cli.main.GPUConfig")
    def test_info_output_is_formatted(self, mock_gpu_class, mock_config_class, cli_runner):
        """Test info command output is well-formatted."""
        mock_config = Mock()
        mock_config.output_folder = Path("/test")
        mock_config.default_model = "large-v3"
        # Pydantic tracks explicitly-set fields here; empty means "left at default",
        # which is what lets the file quality profile choose the model.
        mock_config.model_fields_set = set()
        mock_config.transcription_quality = "accurate"
        mock_config.local_compute_type = None
        mock_config.auto_detect_language = True
        mock_config.primary_language = "en"
        mock_config.local_batch_size = None
        mock_config.local_backend = "auto"
        mock_config.default_language = "en"
        mock_config.openai_api_key = None
        mock_config.openrouter_model = "openai/whisper-large-v3"
        mock_config.openrouter_max_spend_usd = 5.0
        mock_config.hf_token = None
        mock_config_class.return_value = mock_config

        mock_gpu = Mock()
        mock_gpu.has_gpu = True
        mock_gpu.gpu_name = "Test GPU"
        mock_gpu.gpu_memory_gb = 8.0
        mock_gpu.cuda_available = True
        mock_gpu.cuda_version = "12.0"
        mock_gpu.model_size = "medium"
        mock_gpu.beam_size = 5
        mock_gpu.use_fp16 = True
        mock_gpu.recommendation = "local"
        mock_gpu.reason = "GPU available"
        mock_gpu.get_expected_speed = Mock(return_value="6x real-time")
        mock_gpu_class.detect.return_value = mock_gpu

        result = cli_runner.invoke(app, ["info"])

        assert result.exit_code == 0
        # Should have some structure (tables, panels, etc.)
        assert len(result.stdout) > 50

    def test_version_output_is_clean(self, cli_runner):
        """Test version output is clean and simple."""
        result = cli_runner.invoke(app, ["version"])

        assert result.exit_code == 0
        # Should be concise
        assert len(result.stdout) < 500


def test_explicit_output_dir_places_transcript_atomically_and_updates_session(tmp_path):
    from scribe.cli.main import _place_transcript_in_output_dir
    from scribe.models.session import TranscriptionSession

    source_dir = tmp_path / "source"
    output_dir = tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    transcript = source_dir / "meeting_transcription.txt"
    transcript.write_text("new complete transcript", encoding="utf-8")
    existing = output_dir / transcript.name
    existing.write_text("prior transcript", encoding="utf-8")
    session = TranscriptionSession.create("meeting")
    session.add_file(transcript, "transcript")

    result = _place_transcript_in_output_dir(transcript, output_dir, session)

    assert result != existing
    assert result.parent == output_dir
    assert result.read_text(encoding="utf-8") == "new complete transcript"
    assert existing.read_text(encoding="utf-8") == "prior transcript"
    assert not transcript.exists()
    assert session.transcript_file == result
    assert result in session.files_created
    assert transcript not in session.files_created
    assert transcript.resolve() not in session.files_cleaned
    assert session.files_moved == [
        {"source": str(transcript.resolve()), "destination": str(result)}
    ]


class TestIntegrationScenarios:
    """Test realistic usage scenarios."""

    @patch("scribe.cli.main.ScribeConfig")
    def test_transcribe_with_multiple_options(self, mock_config_class, cli_runner, tmp_path):
        """Test transcribe with multiple options combined."""
        test_file = tmp_path / "test.wav"
        test_file.write_text("fake")

        result = cli_runner.invoke(
            app,
            [
                "transcribe",
                str(test_file),
                "--method",
                "openai",
                "--language",
                "es",
                "--no-joke",
                "--keep-all",
            ],
        )

        # Should parse all options successfully
        assert result.exit_code in [0, 1]  # May fail on execution, but should parse

    def test_help_for_all_commands(self, cli_runner):
        """Test help works for all commands."""
        commands = ["transcribe", "record", "rec", "joke", "info", "version"]

        for cmd in commands:
            result = cli_runner.invoke(app, [cmd, "--help"])
            assert result.exit_code == 0, f"Help failed for {cmd}"
            assert len(result.stdout) > 20, f"Help too short for {cmd}"


class TestMusicCommand:
    """Test music transcription command."""

    def test_music_help(self, cli_runner):
        """Test music command help."""
        result = cli_runner.invoke(app, ["music", "--help"])

        assert result.exit_code == 0
        assert "music" in result.stdout.lower()
        assert "lyrics" in result.stdout.lower()
        assert "instrumental" in result.stdout.lower()
        assert "paid cloud" in result.stdout.lower()
        assert "nonzero" in result.stdout.lower()

    @patch("scribe.utils.audio_slicer.slice_audio_by_segments", return_value=[])
    @patch("scribe.utils.audio.get_audio_duration")
    @patch("scribe.utils.vad.detect_vocal_segments")
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_single_file(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        mock_detect_vocals,
        mock_get_duration,
        mock_slice_audio,
        cli_runner,
        tmp_path,
    ):
        """Test music command with single file."""
        # Setup
        audio_file = tmp_path / "song.mp3"
        audio_file.write_text("fake audio")

        mock_config = Mock()
        mock_config.default_model = "large-v3"
        mock_config.default_language = "en"
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config

        # Mock music detection
        mock_detector = Mock()
        mock_detector.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_music_detector_class.return_value = mock_detector

        # Mock audio duration
        mock_get_duration.return_value = 180.0

        # Mock vocal separation
        vocals_path = tmp_path / "song_vocals.wav"
        vocals_path.write_text("fake vocals")
        mock_separate_vocals.return_value = vocals_path

        # Mock VAD
        mock_detect_vocals.return_value = [(0.0, 10.0), (15.0, 25.0)]

        # Mock transcriber
        mock_transcriber = Mock()
        transcript_path = tmp_path / "song_lyrics.txt"
        transcript_path.write_text("These are usable song lyrics\n")

        def transcribe_with_metadata(*_args, **kwargs):
            session = kwargs["session"]
            session.transcription_method = "local"
            session.model_used = "faster-whisper-large-v3"
            session.add_file(transcript_path, "transcript")
            return transcript_path

        mock_transcriber.transcribe.side_effect = transcribe_with_metadata
        mock_transcriber_class.return_value = mock_transcriber

        # Execute
        result = cli_runner.invoke(app, ["music", str(audio_file)])

        # Verify
        assert result.exit_code == 0
        assert mock_transcriber.transcribe.called
        mock_slice_audio.assert_called_once()
        summaries = list(tmp_path.glob("*_session_summary.json"))
        assert len(summaries) == 1
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        assert summary["outcome"] == "success"
        assert summary["transcription_method"] == "local"
        assert summary["model_used"] == "faster-whisper-large-v3"
        assert summary["files_created"].count(str(transcript_path)) == 1

    @patch("scribe.utils.audio_slicer.slice_audio_by_segments", return_value=[])
    @patch("scribe.utils.audio.get_audio_duration")
    @patch("scribe.utils.vad.detect_vocal_segments")
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_folder(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        mock_detect_vocals,
        mock_get_duration,
        mock_slice_audio,
        cli_runner,
        tmp_path,
    ):
        """Test music command with folder."""
        # Setup folder with multiple files
        music_folder = tmp_path / "music"
        music_folder.mkdir()

        for i in range(3):
            audio_file = music_folder / f"song{i}.mp3"
            audio_file.write_text(f"fake audio {i}")

        mock_config = Mock()
        mock_config.default_model = "large-v3"
        mock_config.default_language = "en"
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config

        # Mock music detection
        mock_detector = Mock()
        mock_detector.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_music_detector_class.return_value = mock_detector

        # Mock audio duration
        mock_get_duration.return_value = 180.0

        # Mock vocal separation
        def create_vocals_path(audio_path):
            vocals_path = audio_path.parent / f"{audio_path.stem}_vocals.wav"
            vocals_path.write_text("fake vocals")
            return vocals_path

        mock_separate_vocals.side_effect = create_vocals_path

        # Mock VAD
        mock_detect_vocals.return_value = [(0.0, 10.0), (15.0, 25.0)]

        # Mock transcriber
        mock_transcriber = Mock()

        def create_transcript(*_args, **_kwargs):
            transcript_path = tmp_path / "transcript.txt"
            transcript_path.write_text("These are usable lyrics\n")
            return transcript_path

        mock_transcriber.transcribe.side_effect = create_transcript
        mock_transcriber_class.return_value = mock_transcriber

        # Execute
        result = cli_runner.invoke(app, ["music", str(music_folder)])

        # Verify - should process all 3 files
        assert result.exit_code == 0
        assert mock_transcriber.transcribe.call_count >= 3
        assert mock_slice_audio.call_count == 3
        assert "Failed: 0" in result.stdout
        assert len(list(tmp_path.glob("*_session_summary.json"))) == 3

    @patch("scribe.utils.audio.get_audio_duration")
    @patch("scribe.utils.vad.detect_vocal_segments")
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_instrumental_handling(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        mock_detect_vocals,
        mock_get_duration,
        cli_runner,
        tmp_path,
    ):
        """Test music command handles instrumental tracks gracefully."""

        # Setup
        audio_file = tmp_path / "instrumental.mp3"
        audio_file.write_text("fake audio")

        mock_config = Mock()
        mock_config.default_model = "large-v3"
        mock_config.default_language = "en"
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config

        # Mock music detection
        mock_detector = Mock()
        mock_detector.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_music_detector_class.return_value = mock_detector

        # Mock audio duration
        mock_get_duration.return_value = 180.0

        # Mock vocal separation
        vocals_path = tmp_path / "instrumental_vocals.wav"
        vocals_path.write_text("fake vocals")
        mock_separate_vocals.return_value = vocals_path

        # Mock VAD - no vocals detected (instrumental)
        mock_detect_vocals.return_value = []

        # Mock transcriber
        mock_transcriber = Mock()
        mock_transcriber_class.return_value = mock_transcriber

        # Execute
        result = cli_runner.invoke(app, ["music", str(audio_file)])

        # Should handle gracefully (exit code 0, no crash)
        assert result.exit_code == 0
        # Should log instrumental detection
        assert "instrumental" in result.stdout.lower() or "inst" in result.stdout.lower()

    @patch("scribe.utils.audio_slicer.slice_audio_by_segments", return_value=[])
    @patch("scribe.utils.audio.get_audio_duration")
    @patch("scribe.utils.vad.detect_vocal_segments")
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_continue_on_error(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        mock_detect_vocals,
        mock_get_duration,
        mock_slice_audio,
        cli_runner,
        tmp_path,
    ):
        """Test music command continues processing after errors."""

        # Setup multiple files
        music_folder = tmp_path / "music"
        music_folder.mkdir()

        files = []
        for i in range(3):
            audio_file = music_folder / f"song{i}.mp3"
            audio_file.write_text(f"fake audio {i}")
            files.append(audio_file)
        missing_file = tmp_path / "missing.mp3"

        mock_config = Mock()
        mock_config.default_model = "large-v3"
        mock_config.default_language = "en"
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config

        # Mock music detection
        mock_detector = Mock()
        mock_detector.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_music_detector_class.return_value = mock_detector

        # Mock audio duration
        mock_get_duration.return_value = 180.0

        # Mock vocal separation - first file fails, others succeed
        def create_vocals_path_with_error(audio_path):
            if "song0" in str(audio_path):
                raise Exception("Separation failed")
            vocals_path = audio_path.parent / f"{audio_path.stem}_vocals.wav"
            vocals_path.write_text("fake vocals")
            return vocals_path

        mock_separate_vocals.side_effect = create_vocals_path_with_error

        # Mock VAD
        mock_detect_vocals.return_value = [(0.0, 10.0), (15.0, 25.0)]

        # Mock transcriber. The first track fails, then the remaining tracks succeed.
        mock_transcriber = Mock()
        transcription_attempt = 0

        def create_transcript(*_args, **_kwargs):
            nonlocal transcription_attempt
            transcription_attempt += 1
            if transcription_attempt == 1:
                raise RuntimeError("Transcription unavailable")
            transcript_path = tmp_path / "transcript.txt"
            transcript_path.write_text("These are usable lyrics\n")
            return transcript_path

        mock_transcriber.transcribe.side_effect = create_transcript
        mock_transcriber_class.return_value = mock_transcriber

        # Execute
        result = cli_runner.invoke(app, ["music", str(music_folder), str(missing_file)])

        # Should continue processing despite first file failure
        assert result.exit_code == 1
        assert mock_transcriber.transcribe.call_count == 3
        assert mock_slice_audio.call_count == 3
        assert "With Lyrics: 2" in result.stdout
        assert "Failed: 2" in result.stdout
        assert "missing.mp3" in result.stdout

    @patch("scribe.utils.audio_slicer.slice_audio_by_segments")
    @patch("scribe.utils.audio.get_audio_duration", return_value=180.0)
    @patch("scribe.utils.vad.detect_vocal_segments", side_effect=RuntimeError("VAD unavailable"))
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_vad_failure_falls_back_without_instrumental_claim(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        _mock_detect_vocals,
        _mock_get_duration,
        mock_slice_audio,
        cli_runner,
        tmp_path,
    ):
        audio_file = tmp_path / "song.mp3"
        audio_file.write_text("fake audio")
        vocals_path = tmp_path / "song_vocals.wav"
        vocals_path.write_text("fake vocals")
        transcript_path = tmp_path / "fallback_transcript.txt"
        transcript_path.write_text("These are usable fallback lyrics")

        mock_config = Mock(default_model="large-v3", default_language="en")
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config
        mock_music_detector_class.return_value.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_separate_vocals.return_value = vocals_path
        mock_transcriber_class.return_value.transcribe.return_value = transcript_path

        result = cli_runner.invoke(app, ["music", str(audio_file)])

        assert result.exit_code == 0
        assert "With Lyrics: 1" in result.stdout
        assert "Instrumental: 0" in result.stdout
        mock_slice_audio.assert_not_called()

    @patch("scribe.utils.audio_slicer.slice_audio_by_segments")
    @patch("scribe.utils.audio.get_audio_duration", return_value=180.0)
    @patch("scribe.utils.vad.detect_vocal_segments", return_value=[(0.0, 10.0), (15.0, 25.0)])
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_all_segment_failures_are_not_instrumental(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        _mock_detect_vocals,
        _mock_get_duration,
        mock_slice_audio,
        cli_runner,
        tmp_path,
    ):
        audio_file = tmp_path / "song.mp3"
        audio_file.write_text("fake audio")
        vocals_path = tmp_path / "song_vocals.wav"
        vocals_path.write_text("fake vocals")
        slices = [tmp_path / "slice1.wav", tmp_path / "slice2.wav"]

        mock_config = Mock(default_model="large-v3", default_language="en")
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config
        mock_music_detector_class.return_value.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_separate_vocals.return_value = vocals_path
        mock_slice_audio.return_value = slices
        mock_transcriber_class.return_value.transcribe.side_effect = RuntimeError(
            "segment backend unavailable"
        )

        result = cli_runner.invoke(app, ["music", str(audio_file)])

        assert result.exit_code == 1
        assert "Failed: 1" in result.stdout
        assert "all 2 vocal segments" in result.stdout
        assert "Instrumental: 0" in result.stdout
        assert not (tmp_path / "song_lyrics.txt").exists()
        summaries = list(tmp_path.glob("*_session_summary.json"))
        assert len(summaries) == 1
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        assert summary["success"] is False
        assert summary["error_message"] == "Transcription failed for all 2 vocal segments"
        assert not vocals_path.exists()

    @patch("scribe.utils.audio_slicer.slice_audio_by_segments")
    @patch("scribe.utils.audio.get_audio_duration", return_value=180.0)
    @patch("scribe.utils.vad.detect_vocal_segments", return_value=[(0.0, 10.0), (15.0, 25.0)])
    @patch("scribe.utils.source_separation.separate_vocals")
    @patch("scribe.utils.music_detection.MusicDetector")
    @patch("scribe.cli.main.Transcriber")
    @patch("scribe.cli.main.ScribeConfig")
    def test_music_mixed_segment_results_are_partial(
        self,
        mock_config_class,
        mock_transcriber_class,
        mock_music_detector_class,
        mock_separate_vocals,
        _mock_detect_vocals,
        _mock_get_duration,
        mock_slice_audio,
        cli_runner,
        tmp_path,
    ):
        audio_file = tmp_path / "song.mp3"
        audio_file.write_text("fake audio")
        vocals_path = tmp_path / "song_vocals.wav"
        vocals_path.write_text("fake vocals")
        segment_transcript = tmp_path / "segment_transcript.txt"
        segment_transcript.write_text("These surviving lyrics remain useful")
        slices = [tmp_path / "slice1.wav", tmp_path / "slice2.wav"]

        mock_config = Mock(default_model="large-v3", default_language="en")
        mock_config.log_folder = tmp_path / "logs"
        mock_config.output_folder = tmp_path
        mock_config_class.return_value = mock_config
        mock_music_detector_class.return_value.analyze_music.return_value = {
            "is_music": True,
            "metadata": {"tempo": 120, "key": "C"},
        }
        mock_separate_vocals.return_value = vocals_path
        mock_slice_audio.return_value = slices
        mock_transcriber_class.return_value.transcribe.side_effect = [
            RuntimeError("first segment failed"),
            segment_transcript,
        ]

        result = cli_runner.invoke(app, ["music", str(audio_file)])

        assert result.exit_code == 1
        assert "Partial: 1" in result.stdout
        assert "1 of 2 vocal segments failed" in result.stdout
        lyrics_path = tmp_path / "song_lyrics.txt"
        assert lyrics_path.exists()
        assert "These surviving lyrics remain useful" in lyrics_path.read_text()
        summaries = list(tmp_path.glob("*_session_summary.json"))
        assert len(summaries) == 1
        summary = json.loads(summaries[0].read_text(encoding="utf-8"))
        assert summary["success"] is False
        assert summary["error_message"] == "1 of 2 vocal segments failed"
        assert summary["transcript_file"] == str(lyrics_path)

    def test_music_method_option(self, cli_runner, tmp_path):
        """Test music command respects method option."""
        audio_file = tmp_path / "song.mp3"
        audio_file.write_text("fake audio")

        result = cli_runner.invoke(app, ["music", str(audio_file), "--method", "local"])

        # Should parse successfully
        assert result.exit_code in [0, 1]  # May fail on execution
