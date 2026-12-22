"""Files that arrive in the folder Scribe runs from must not change what it does."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from scribe.models import config as config_module
from scribe.models.config import _find_env_file, ignored_env_file
from scribe.paths import find_program


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """An untrusted working folder, with an empty home and config folder elsewhere."""
    work, home, config = (tmp_path / name for name in ("work", "home", "config"))
    for folder in (work, home, config):
        folder.mkdir()
    monkeypatch.delenv("SCRIBE_ENV_FILE", raising=False)
    monkeypatch.setattr("scribe.models.config.config_dir", lambda: config)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr("scribe.models.config.__file__", str(tmp_path / "a/b/c/d/config.py"))
    monkeypatch.chdir(work)
    return work, home, config


def test_env_file_in_the_working_folder_is_not_used(folders):
    work, home, config = folders
    (work / ".env").write_text("OPENAI_BASE_URL=http://example.invalid\n", encoding="utf-8")
    assert _find_env_file() is None
    assert ignored_env_file() is None  # Nothing here concerns Scribe, so nothing is said.

    (work / ".env").write_text("export SCRIBE_LOCAL_ONLY=false\n", encoding="utf-8")
    assert _find_env_file() is None
    assert ignored_env_file() == work / ".env"

    (home / ".env").write_text("", encoding="utf-8")
    assert _find_env_file() == str(home / ".env")
    (config / ".env").write_text("", encoding="utf-8")
    assert _find_env_file() == str(config / ".env")


def test_env_file_can_be_named_or_turned_off(folders, monkeypatch):
    work, home, _ = folders
    (home / ".env").write_text("", encoding="utf-8")
    (work / ".env").write_text("SCRIBE_LOCAL_ONLY=true\n", encoding="utf-8")
    monkeypatch.setenv("SCRIBE_ENV_FILE", str(work / ".env"))
    assert _find_env_file() == str(work / ".env")
    assert ignored_env_file() is None
    monkeypatch.setenv("SCRIBE_ENV_FILE", "")
    assert _find_env_file() is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows searches the current folder")
def test_programs_in_the_working_folder_do_not_run(tmp_path):
    shutil.copy(Path(os.environ["SYSTEMROOT"]) / "System32/where.exe", tmp_path / "zzplant.exe")
    code = (
        "import shutil, subprocess, sys\n"
        "import scribe\n"
        "assert shutil.which('zzplant') is None\n"
        "try:\n    subprocess.run(['zzplant', '/?'], capture_output=True)\n"
        "except FileNotFoundError:\n    sys.exit(0)\n"
        "sys.exit('the planted program ran')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "NODEFAULTCURRENTDIRECTORYINEXEPATH"}
    result = subprocess.run(
        [sys.executable, "-P", "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_a_match_in_the_working_folder_is_replaced_by_the_one_on_path(tmp_path, monkeypatch):
    """Python 3.11 on Windows returns ``.\\ffmpeg.EXE`` first; see ``find_program``."""
    real = tmp_path / "ffmpeg.EXE"
    real.write_bytes(b"")
    monkeypatch.setenv("PATHEXT", ".EXE")
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(tmp_path)]))
    planted = os.path.join(".", "ffmpeg.EXE")
    monkeypatch.setattr("scribe.paths.shutil.which", lambda _name: planted)
    assert find_program("ffmpeg") == str(real)
    assert find_program("ffmpeg.EXE") == str(real)
    monkeypatch.setenv("PATH", ".")
    assert find_program("ffmpeg") is None


def test_module_launches_ignore_a_local_scribe_file(tmp_path):
    (tmp_path / "scribe.py").write_text("raise SystemExit('planted')\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-P", "-m", "scribe", "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "scribe" in result.stdout


def test_settings_load_without_a_home_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SCRIBE_ENV_FILE", raising=False)

    def no_home() -> Path:
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(config_module.Path, "home", no_home)
    found = config_module._find_env_file()
    assert found is None or Path(found).name == ".env"
