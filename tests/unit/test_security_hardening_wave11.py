"""Regression tests for Wave 11 security hardening fixes."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scribe.cli import shortcut as shortcut_cli
from scribe.core.recording_media import newest_media_since, private_obs_fallback_dir
from scribe.providers.base import ProviderConfig
from scribe.providers.ollama_provider import OllamaProvider
from scribe.utils.logging import setup_logging
from scribe.utils.ollama_models import list_installed_models, validate_ollama_base_url
from scribe.utils.platform import open_file_with_default_app
from scribe.utils.silence_remover import analyze_silence, remove_silence, trim_file
from scribe.voice.tray import _native_tray_environment


def test_windows_lnk_uses_env_vars_not_powershell_string_interpolation(tmp_path: Path) -> None:
    # A path containing Unicode right single quotation mark (U+2019) would break out
    # of single-quoted PowerShell literals if interpolated into -Command.
    tricky = tmp_path / "O\u2019Connor;calc.lnk"
    with patch("subprocess.run") as mock_run:
        shortcut_cli._create_windows_lnk(
            tricky,
            "C:\\Tools\\O\u2019scribe.exe",
            "rec",
            tmp_path,
            tmp_path / "icon.ico",
            window_style=7,
            description="Scribe\u2019s Quick Record",
        )
    mock_run.assert_called_once()
    argv = mock_run.call_args.args[0]
    script = argv[argv.index("-Command") + 1]
    assert "O\u2019Connor" not in script
    assert "calc" not in script
    assert "$env:SCRIBE_LNK_PATH" in script
    env = mock_run.call_args.kwargs["env"]
    assert env["SCRIBE_LNK_PATH"] == str(tricky)
    assert env["SCRIBE_LNK_WINDOW_STYLE"] == "7"


def test_ollama_url_validation_blocks_file_scheme_credentials_and_local_only_remote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SCRIBE_LOCAL_ONLY", raising=False)
    assert validate_ollama_base_url("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434"
    assert validate_ollama_base_url("http://box:1234") == "http://box:1234"

    with pytest.raises(ValueError, match="Unsupported Ollama URL scheme"):
        validate_ollama_base_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="embedded credentials"):
        validate_ollama_base_url("http://user:pass@localhost:11434")
    with pytest.raises(ValueError, match="hostname"):
        validate_ollama_base_url("http://:11434")

    monkeypatch.setenv("SCRIBE_LOCAL_ONLY", "1")
    assert validate_ollama_base_url("http://localhost:11434") == "http://localhost:11434"
    assert validate_ollama_base_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    with pytest.raises(ValueError, match="non-loopback"):
        validate_ollama_base_url("http://192.168.1.50:11434")

    # list_installed_models degrades cleanly on invalid URL without hitting transport
    assert list_installed_models("file:///etc/passwd") == []


def test_ollama_provider_blocks_redirects_and_tolerates_empty_ctx_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SCRIBE_OLLAMA_MAX_CTX", "")
    monkeypatch.setenv("SCRIBE_OLLAMA_NUM_CTX", "")
    monkeypatch.setenv("SCRIBE_OLLAMA_NUM_GPU", "")
    provider = OllamaProvider(
        ProviderConfig(provider_name="ollama", api_key="", model="qwen3:8b", base_url=None)
    )
    assert provider.max_ctx == 16384
    assert provider.ctx_override == 0
    assert provider.num_gpu is None

    redirect_resp = SimpleNamespace(status_code=302, text="Found")
    fake_client = MagicMock()
    fake_client.__enter__.return_value.post.return_value = redirect_resp
    with (
        patch("scribe.providers.ollama_provider.httpx.Client", return_value=fake_client),
        pytest.raises(RuntimeError, match="redirects are blocked"),
    ):
        provider._post_chat({"model": "qwen3:8b", "messages": []})


def test_silence_remover_rejects_filtergraph_injection_and_bad_timestamps(tmp_path: Path) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"RIFF")

    with pytest.raises(ValueError, match="Invalid silence_threshold"):
        remove_silence(audio, silence_threshold="-50dB,amovie=/etc/passwd")
    with pytest.raises(ValueError, match="Invalid silence_threshold"):
        analyze_silence(audio, silence_threshold="-50dB;evil")
    with pytest.raises(ValueError, match="silence_duration"):
        remove_silence(audio, silence_duration=-1.0)
    with pytest.raises(ValueError, match="Invalid start_time"):
        trim_file(audio, start_time="00:00:01 -i /etc/passwd", end_time="00:01:00")
    with pytest.raises(ValueError, match="Invalid end_time"):
        trim_file(audio, start_time="00:00:01", end_time="-bad")


def test_open_file_uses_double_dash_and_resolved_path_on_posix(tmp_path: Path) -> None:
    target = tmp_path / "-leading-dash.txt"
    target.write_text("hello", encoding="utf-8")

    with (
        patch("scribe.utils.platform.is_windows", return_value=False),
        patch("scribe.utils.platform.is_macos", return_value=True),
        patch("subprocess.run") as mock_run,
    ):
        assert open_file_with_default_app(target) is True
    argv = mock_run.call_args.args[0]
    assert argv[:2] == ["open", "--"]
    assert Path(argv[2]).is_absolute()
    assert mock_run.call_args.kwargs["timeout"] == 15


def test_setup_logging_sanitizes_overlong_and_traversal_session_names(tmp_path: Path) -> None:
    logger = setup_logging("../../" + "a" * 300, tmp_path)
    try:
        file_handlers = [h for h in logger.handlers if hasattr(h, "baseFilename")]
        assert len(file_handlers) == 1
        log_path = Path(file_handlers[0].baseFilename)
        assert log_path.parent.resolve() == tmp_path.resolve()
        assert len(log_path.name) < 120
    finally:
        for h in logger.handlers[:]:
            logger.removeHandler(h)
            h.close()


def test_native_tray_environment_scrubs_token_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_synthetic_secret")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_synthetic_secret")
    monkeypatch.setenv("SAFE_VISIBLE_VAR", "ok")
    env = _native_tray_environment()
    assert "HF_TOKEN" not in env
    assert "GITHUB_TOKEN" not in env
    assert env["SAFE_VISIBLE_VAR"] == "ok"


def test_obs_fallback_dir_is_private_and_newest_media_skips_symlinks(tmp_path: Path) -> None:
    fallback = private_obs_fallback_dir()
    assert fallback.name == "obs_recordings"
    assert str(fallback) != str(Path("/tmp/obs_recordings"))

    real_file = tmp_path / "real.mkv"
    real_file.write_bytes(b"real")
    link_file = tmp_path / "linked.mp4"
    with patch("os.path.islink", side_effect=lambda p: str(p).endswith("linked.mp4")):
        link_file.write_bytes(b"fake")
        mp4, mkv = newest_media_since(str(tmp_path), os.path.getmtime(real_file) - 1)
    assert mp4 is None
    assert mkv is not None and mkv.endswith("real.mkv")


def test_init_obs_password_prompt_never_echoes_default() -> None:
    import inspect

    from rich.prompt import Prompt

    from scribe.cli import init as init_cli

    source = inspect.getsource(init_cli.run_wizard)
    assert "show_default=False" in source
    assert "Enter to keep existing" in source

    rendered = Prompt(
        "  OBS WebSocket password (Enter to keep existing)",
        password=True,
        show_default=False,
    ).make_prompt("SUPER_SECRET_OBS_VALUE")
    assert "SUPER_SECRET_OBS_VALUE" not in rendered.plain

