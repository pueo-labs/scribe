"""Unit tests for ``scribe version`` metadata and ``scribe update`` release workflow."""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from scribe import __version__
from scribe.cli import update as update_mod
from scribe.cli.main import app


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None


def _make_opener(payload: object, calls: list[Any]) -> Any:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    def _open(request: Any, timeout: float = 15.0) -> _FakeHTTPResponse:
        calls.append((request.full_url, dict(request.header_items()), timeout))
        return _FakeHTTPResponse(raw)

    return _open


def _uv_tool_info(
    *,
    version: str = "2.13.5",
    extras: tuple[str, ...] = ("providers", "tray"),
    receipt_python: str | None = "3.14",
) -> update_mod.InstallInfo:
    return update_mod.InstallInfo(
        version=version,
        install_method="uv tool",
        source_ref=f"v{version}",
        python_version="3.14.7",
        platform="Linux 6.12 (x86_64)",
        extras=extras,
        receipt_python=receipt_python,
        receipt_path=Path("/home/user/.local/share/uv/tools/scribe/uv-receipt.toml"),
    )


def test_version_first_line_is_byte_identical_and_json_has_all_fields() -> None:
    runner = CliRunner()
    info = _uv_tool_info(version=__version__)
    with patch.object(update_mod, "detect_install_info", return_value=info):
        text_res = runner.invoke(app, ["version"])
        json_res = runner.invoke(app, ["version", "--json"])

    assert text_res.exit_code == 0, text_res.output
    first_line = text_res.output.splitlines()[0]
    assert first_line == f"Scribe {__version__}"
    assert "uv tool" in text_res.output
    assert "providers, tray" in text_res.output
    assert f"v{__version__}" in text_res.output
    assert "3.14.7" in text_res.output
    assert "Linux 6.12 (x86_64)" in text_res.output

    assert json_res.exit_code == 0, json_res.output
    parsed = json.loads(json_res.output)
    assert parsed == {
        "version": __version__,
        "install_method": "uv tool",
        "source_ref": f"v{__version__}",
        "extras": ["providers", "tray"],
        "python_version": "3.14.7",
        "platform": "Linux 6.12 (x86_64)",
    }


def test_parse_uv_receipt_and_build_exact_argv_with_extras(tmp_path: Path) -> None:
    receipt_file = tmp_path / "uv-receipt.toml"
    receipt_file.write_text(
        """
[tool]
requirements = [
    { name = "scribe", extras = ["tray", "providers"], git = "https://github.com/pueo-labs/scribe.git@v2.13.5" }
]
python = "3.14"
""".strip(),
        encoding="utf-8",
    )

    receipt = update_mod.parse_uv_receipt(receipt_file)
    assert receipt is not None
    assert receipt.extras == ("providers", "tray")
    assert receipt.python_version == "3.14"
    assert receipt.source_ref == "v2.13.5"

    argv = update_mod.build_uv_install_argv(
        "v2.14.0",
        extras=receipt.extras,
        torch_backend="auto",
        python_version=receipt.python_version,
    )
    assert argv == [
        "uv",
        "tool",
        "install",
        "--force",
        "--torch-backend",
        "auto",
        "--python",
        "3.14",
        "scribe[providers,tray] @ git+https://github.com/pueo-labs/scribe.git@v2.14.0",
    ]


def test_fetch_latest_release_handles_stable_prerelease_malformed_and_network() -> None:
    calls: list[Any] = []
    stable_fixture = [
        {"tag_name": "v2.15.0-rc1", "draft": False, "prerelease": True},
        {"tag_name": "v2.16.0", "draft": True, "prerelease": False},
        {
            "tag_name": "v2.14.0",
            "draft": False,
            "prerelease": False,
            "html_url": "https://github.com/pueo-labs/scribe/releases/tag/v2.14.0",
            "published_at": "2026-12-06T12:00:00Z",
        },
        {"tag_name": "v2.13.5", "draft": False, "prerelease": False},
    ]
    release = update_mod.fetch_latest_release(opener=_make_opener(stable_fixture, calls))
    assert len(calls) == 1
    assert release.tag == "v2.14.0"
    assert release.version == "2.14.0"

    # Prerelease-only fixture fails cleanly.
    prerelease_only = [
        {"tag_name": "v2.15.0-beta.1", "draft": False, "prerelease": True},
        {"tag_name": "v2.15.0", "draft": True, "prerelease": False},
    ]
    with pytest.raises(update_mod.UpdateCheckError, match="No stable Scribe release"):
        update_mod.fetch_latest_release(opener=_make_opener(prerelease_only, []))

    # Malformed JSON fixture fails cleanly.
    with pytest.raises(update_mod.UpdateCheckError, match="Malformed response"):
        update_mod.fetch_latest_release(opener=_make_opener(b"{not json", []))

    # Missing tag_name fixture fails cleanly.
    with pytest.raises(update_mod.UpdateCheckError, match="missing tag_name"):
        update_mod.fetch_latest_release(opener=_make_opener([{"name": "no tag"}], []))

    # Network error fails cleanly.
    def _fail_network(_req: Any, timeout: float = 15.0) -> Any:
        raise urllib.error.URLError("DNS resolution failed")

    with pytest.raises(update_mod.UpdateCheckError, match="Could not reach GitHub"):
        update_mod.fetch_latest_release(opener=_fail_network)

    # HTTP error fails cleanly.
    def _fail_http(_req: Any, timeout: float = 15.0) -> Any:
        raise urllib.error.HTTPError(
            update_mod.RELEASES_API_URL, 403, "rate limit exceeded", {}, io.BytesIO(b"")
        )

    with pytest.raises(update_mod.UpdateCheckError, match="HTTP 403"):
        update_mod.fetch_latest_release(opener=_fail_http)


def test_update_check_makes_one_request_never_invokes_uv_and_returns_distinct_exit_codes() -> None:
    runner = CliRunner()
    info = _uv_tool_info(version="2.13.5")

    # 1. Update available -> exit 10, exactly one request, zero uv calls.
    calls_avail: list[Any] = []
    avail_fixture = [{"tag_name": "v2.14.0", "draft": False, "prerelease": False}]
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(
            update_mod.urllib.request,
            "urlopen",
            side_effect=_make_opener(avail_fixture, calls_avail),
        ),
        patch.object(update_mod.subprocess, "run", side_effect=AssertionError("uv must not run")),
    ):
        res_avail = runner.invoke(app, ["update", "--check"])
    assert res_avail.exit_code == update_mod.EXIT_UPDATE_AVAILABLE
    assert len(calls_avail) == 1
    assert "v2.13.5" in res_avail.output
    assert "v2.14.0" in res_avail.output
    assert "scribe[providers,tray]" in res_avail.output

    # 2. Up to date -> exit 0, exactly one request, zero uv calls.
    calls_cur: list[Any] = []
    cur_fixture = [{"tag_name": "v2.13.5", "draft": False, "prerelease": False}]
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(
            update_mod.urllib.request, "urlopen", side_effect=_make_opener(cur_fixture, calls_cur)
        ),
        patch.object(update_mod.subprocess, "run", side_effect=AssertionError("uv must not run")),
    ):
        res_cur = runner.invoke(app, ["update", "--check"])
    assert res_cur.exit_code == update_mod.EXIT_UP_TO_DATE
    assert len(calls_cur) == 1
    assert "up to date" in res_cur.output.lower()

    # 3. Network failure -> exit 1 (distinct from 0 and 10).
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(
            update_mod.urllib.request,
            "urlopen",
            side_effect=urllib.error.URLError("offline"),
        ),
        patch.object(update_mod.subprocess, "run", side_effect=AssertionError("uv must not run")),
    ):
        res_err = runner.invoke(app, ["update", "--check"])
    assert res_err.exit_code == update_mod.EXIT_ERROR
    assert "Could not reach GitHub" in res_err.output


def test_update_without_tty_and_without_yes_refuses_and_invokes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    info = _uv_tool_info(version="2.13.5")
    monkeypatch.setattr(update_mod, "_stdin_is_tty", lambda: False)
    release = update_mod.ReleaseInfo(
        tag="v2.14.0",
        version="2.14.0",
        url="https://github.com/pueo-labs/scribe/releases/tag/v2.14.0",
    )
    run_mock = Mock()
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(update_mod, "fetch_latest_release", return_value=release),
        patch.object(update_mod.subprocess, "run", run_mock),
    ):
        result = runner.invoke(app, ["update"])

    assert result.exit_code == update_mod.EXIT_ERROR
    assert "--yes" in result.output
    run_mock.assert_not_called()


def test_update_to_explicit_tag_runs_exact_uv_argv_without_network() -> None:
    runner = CliRunner()
    info = _uv_tool_info(version="2.14.0", extras=("tray",))
    run_mock = Mock(return_value=subprocess.CompletedProcess(["uv"], 0))
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(
            update_mod,
            "fetch_latest_release",
            side_effect=AssertionError("must not query GitHub for explicit --to"),
        ),
        patch("shutil.which", return_value="/usr/bin/uv"),
        patch.object(update_mod, "_updates_in_place", return_value=True),
        patch.object(update_mod.subprocess, "run", run_mock),
    ):
        result = runner.invoke(
            app, ["update", "--to", "v2.13.5", "--yes", "--torch-backend", "cpu"]
        )

    assert result.exit_code == 0, result.output
    run_mock.assert_called_once_with(
        [
            "/usr/bin/uv",
            "tool",
            "install",
            "--force",
            "--torch-backend",
            "cpu",
            "--python",
            "3.14",
            "scribe[tray] @ git+https://github.com/pueo-labs/scribe.git@v2.13.5",
        ],
        check=False,
    )


def test_update_non_uv_install_prints_guidance_exits_one_and_changes_nothing() -> None:
    runner = CliRunner()
    release = update_mod.ReleaseInfo(
        tag="v2.14.0",
        version="2.14.0",
        url="https://github.com/pueo-labs/scribe/releases/tag/v2.14.0",
    )
    run_mock = Mock()

    editable = update_mod.InstallInfo(
        version="2.13.5",
        install_method="editable checkout",
        source_ref="main (abcdef123456)",
        python_version="3.14.7",
        platform="Linux 6.12 (x86_64)",
    )
    with (
        patch.object(update_mod, "detect_install_info", return_value=editable),
        patch.object(update_mod, "fetch_latest_release", return_value=release),
        patch.object(update_mod.subprocess, "run", run_mock),
    ):
        res_edit = runner.invoke(app, ["update", "--yes"])
    assert res_edit.exit_code == 1
    assert "git pull" in res_edit.output
    run_mock.assert_not_called()

    virtualenv = update_mod.InstallInfo(
        version="2.14.0",
        install_method="virtualenv",
        source_ref=None,
        python_version="3.14.10",
        platform="Linux 6.12 (x86_64)",
    )
    with (
        patch.object(update_mod, "detect_install_info", return_value=virtualenv),
        patch.object(update_mod, "fetch_latest_release", return_value=release),
        patch.object(update_mod.subprocess, "run", run_mock),
    ):
        res_venv = runner.invoke(app, ["update", "--yes"])
        res_venv_to = runner.invoke(app, ["update", "--to", "v2.13.5", "--yes"])
        res_venv_check = runner.invoke(app, ["update", "--check"])
    assert res_venv.exit_code == 1
    assert "virtualenv" in res_venv.output
    assert res_venv_to.exit_code == 1
    assert "v2.13.5" in res_venv_to.output
    assert res_venv_check.exit_code == 0
    assert "up to date" in res_venv_check.output.lower()
    run_mock.assert_not_called()

    unknown = update_mod.InstallInfo(
        version="2.13.5",
        install_method="unknown",
        source_ref=None,
        python_version="3.14.7",
        platform="Linux 6.12 (x86_64)",
    )
    with (
        patch.object(update_mod, "detect_install_info", return_value=unknown),
        patch.object(update_mod, "fetch_latest_release", return_value=release),
        patch.object(update_mod.subprocess, "run", run_mock),
    ):
        res_unk = runner.invoke(app, ["update", "--yes"])
    assert res_unk.exit_code == 1
    assert "docs/DEPLOYMENT.md" in res_unk.output
    run_mock.assert_not_called()


def test_update_rejects_malformed_to_tag() -> None:
    runner = CliRunner()
    info = _uv_tool_info(version="2.13.5")
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(update_mod.subprocess, "run", side_effect=AssertionError("must not run")),
    ):
        result = runner.invoke(app, ["update", "--to", "main;echo pwn", "--yes"])
    assert result.exit_code == 2
    assert "Invalid release tag" in result.output


def test_detect_install_info_identifies_uv_tool_virtualenv_and_checkout(tmp_path: Path) -> None:
    # 1. uv tool receipt detection
    tool_prefix = tmp_path / "uv-tool"
    tool_prefix.mkdir()
    (tool_prefix / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "scribe", extras = ["tray"], tag = "v2.13.5" }]\npython = "3.14"\n',
        encoding="utf-8",
    )
    fake_pkg = tool_prefix / "lib" / "site-packages" / "scribe" / "__init__.py"
    fake_pkg.parent.mkdir(parents=True)
    fake_pkg.write_text("", encoding="utf-8")
    with patch.object(update_mod, "_read_direct_url", return_value=None):
        uv_info = update_mod.detect_install_info(
            prefix=tool_prefix, base_prefix=tmp_path / "base", package_file=fake_pkg
        )
    assert uv_info.install_method == "uv tool"
    assert uv_info.extras == ("tray",)
    assert uv_info.source_ref == "v2.13.5"
    assert uv_info.receipt_python == "3.14"

    # 2. virtualenv detection (no receipt, no git checkout)
    venv_prefix = tmp_path / "venv"
    venv_pkg = venv_prefix / "lib" / "site-packages" / "scribe" / "__init__.py"
    venv_pkg.parent.mkdir(parents=True)
    venv_pkg.write_text("", encoding="utf-8")
    with patch.object(
        update_mod,
        "_read_direct_url",
        return_value={
            "vcs_info": {"requested_revision": "v2.13.5", "commit_id": "1234567890abcdef"}
        },
    ):
        venv_info = update_mod.detect_install_info(
            prefix=venv_prefix, base_prefix=tmp_path / "base", package_file=venv_pkg
        )
    assert venv_info.install_method == "virtualenv"
    assert venv_info.source_ref == "v2.13.5"

    # 3. editable git checkout detection
    repo = tmp_path / "repo"
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "refs" / "heads" / "main").write_text(
        "deadbeef1234567890abcdef\n", encoding="utf-8"
    )
    (repo / "pyproject.toml").write_text('[project]\nname = "scribe"\n', encoding="utf-8")
    repo_pkg = repo / "src" / "scribe" / "__init__.py"
    repo_pkg.parent.mkdir(parents=True)
    repo_pkg.write_text("", encoding="utf-8")
    with patch.object(
        update_mod, "_read_direct_url", return_value={"dir_info": {"editable": True}}
    ):
        edit_info = update_mod.detect_install_info(
            prefix=tmp_path / "base", base_prefix=tmp_path / "base", package_file=repo_pkg
        )
    assert edit_info.install_method == "editable checkout"
    assert edit_info.source_ref == "main (deadbeef1234)"


def test_update_interactive_decline_and_missing_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()
    info = _uv_tool_info(version="2.13.5")
    release = update_mod.ReleaseInfo(
        tag="v2.14.0",
        version="2.14.0",
        url="https://github.com/pueo-labs/scribe/releases/tag/v2.14.0",
    )
    monkeypatch.setattr(update_mod, "_stdin_is_tty", lambda: True)
    run_mock = Mock()
    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(update_mod, "fetch_latest_release", return_value=release),
        patch.object(update_mod.typer, "confirm", return_value=False),
        patch.object(update_mod.subprocess, "run", run_mock),
    ):
        cancelled = runner.invoke(app, ["update"])
    assert cancelled.exit_code == 0
    assert "cancelled" in cancelled.output.lower()
    run_mock.assert_not_called()

    with (
        patch.object(update_mod, "detect_install_info", return_value=info),
        patch.object(update_mod, "fetch_latest_release", return_value=release),
        patch("shutil.which", return_value=None),
    ):
        missing_uv = runner.invoke(app, ["update", "--yes"])
    assert missing_uv.exit_code == 1
    assert "not found on PATH" in missing_uv.output


@pytest.mark.skipif(sys.platform != "win32", reason="Only Windows locks running programs")
@pytest.mark.parametrize("busy", [False, True])
def test_windows_update_waits_for_scribe_to_close(tmp_path: Path, busy: bool) -> None:
    """uv would otherwise delete part of the environment that is running it."""
    environment, marker = tmp_path / "tool", tmp_path / "ran.txt"
    environment.mkdir()
    program = environment / "sleeper.exe"
    shutil.copy(Path(os.environ["SYSTEMROOT"]) / "System32/PING.EXE", program)
    started: list[subprocess.Popen[bytes]] = []
    launch = subprocess.Popen

    def capture(*args: object, **options: object) -> subprocess.Popen[bytes]:
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
        started.append(launch(*args, **options))  # type: ignore[call-overload]
        return started[-1]

    count = "30" if busy else "1"
    other = launch([str(program), "-n", count, "127.0.0.1"], stdout=subprocess.DEVNULL)
    command = [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"]
    try:
        with (
            patch.object(update_mod.sys, "prefix", str(environment)),
            patch.object(update_mod, "default_log_dir", return_value=tmp_path / "logs"),
            patch.object(update_mod.subprocess, "Popen", capture),
        ):
            update_mod._hand_over_on_windows(command, wait=False)
        assert started[0].wait(timeout=90) == (1 if busy else 0)
    finally:
        other.kill()
        other.wait()
    assert marker.exists() is not busy
    outcome = (tmp_path / "logs" / "update.log").read_text(encoding="utf-8")
    assert ("Scribe was running" if busy else "updated") in outcome
