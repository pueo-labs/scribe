"""Deterministic unit and fault-injection tests for record_cmd and obs_lifecycle."""

from __future__ import annotations

import io
import logging
import signal
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from rich.console import Console

from scribe.cli.record_cmd import (
    RecordCommandDeps,
    RecordCommandRequest,
    run_obs_preflight_command,
    run_record_command,
)
from scribe.core.obs_lifecycle import (
    clean_obs_crash_sentinel,
    is_obs_auth_error,
    launch_obs,
    listen_readline,
    listen_windows,
    obs_config_dir,
    obs_process_running,
    obs_recording_process_running,
    port_listening,
    start_stop_listener,
)
from scribe.exceptions import ProcessError, ScribeError, TranscriptionError
from scribe.models.session import TranscriptionSession


def _recording_console() -> Console:
    return Console(record=True, width=120, force_terminal=False)


def test_obs_auth_and_process_probes_handle_windows_posix_and_errors() -> None:
    assert is_obs_auth_error("Failed to identify client")
    assert is_obs_auth_error("Invalid password")
    assert not is_obs_auth_error("Connection refused")

    win_calls: list[list[str]] = []

    def _win_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
        win_calls.append(cmd)
        if "obs64.exe" in cmd[2]:
            return SimpleNamespace(stdout="obs64.exe  1234 Console", returncode=0)
        return SimpleNamespace(stdout="INFO: No tasks", returncode=0)

    assert obs_process_running(is_windows_fn=lambda: True, run_fn=_win_run) is True
    assert len(win_calls) == 1

    assert (
        obs_process_running(
            is_windows_fn=lambda: True,
            run_fn=lambda *_a, **_kw: SimpleNamespace(stdout="INFO: No tasks", returncode=0),
        )
        is False
    )

    posix_seen: list[list[str]] = []

    def _posix_run(cmd: list[str], **_kw: object) -> SimpleNamespace:
        posix_seen.append(cmd)
        return SimpleNamespace(stdout="", returncode=0 if cmd[-1] == "OBS" else 1)

    assert obs_process_running(is_windows_fn=lambda: False, run_fn=_posix_run) is True
    assert posix_seen == [["pgrep", "-x", "obs"], ["pgrep", "-x", "OBS"]]

    assert (
        obs_process_running(
            is_windows_fn=lambda: False,
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("pgrep", 5)),
        )
        is False
    )

    assert (
        obs_recording_process_running(
            is_windows_fn=lambda: True,
            run_fn=lambda *_a, **_kw: SimpleNamespace(stdout="obs-ffmpeg-mux.exe 99", returncode=0),
        )
        is True
    )
    assert (
        obs_recording_process_running(
            is_windows_fn=lambda: False,
            run_fn=lambda *_a, **_kw: SimpleNamespace(stdout="", returncode=1),
        )
        is False
    )
    assert (
        obs_recording_process_running(
            is_windows_fn=lambda: False,
            run_fn=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("pgrep missing")),
        )
        is False
    )


def test_obs_config_dir_and_crash_sentinel_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert obs_config_dir(is_windows_fn=lambda: True, is_macos_fn=lambda: False) == (
        tmp_path / "obs-studio"
    )
    monkeypatch.delenv("APPDATA", raising=False)
    assert obs_config_dir(is_windows_fn=lambda: True, is_macos_fn=lambda: False) is None
    mac_dir = obs_config_dir(is_windows_fn=lambda: False, is_macos_fn=lambda: True)
    assert mac_dir is not None and mac_dir.name == "obs-studio"

    cfg_dir = tmp_path / "obs-cfg"
    cfg_dir.mkdir()
    global_ini = cfg_dir / "global.ini"
    global_ini.write_text(
        "[General]\nLastCrash=1\nSafeMode=true\nLanguage=en-US\n",
        encoding="utf-8",
    )
    clean_obs_crash_sentinel(cfg_dir, logger=logging.getLogger("test.obs"))
    content = global_ini.read_text(encoding="utf-8")
    assert "LastCrash" not in content
    assert "SafeMode" not in content
    assert "Language=en-US" in content

    # Missing dir and unreadable file degrade silently without raising.
    clean_obs_crash_sentinel(None, logger=logging.getLogger("test.obs"))
    clean_obs_crash_sentinel(tmp_path / "missing-dir", logger=logging.getLogger("test.obs"))
    monkeypatch.setattr(
        Path, "read_text", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("perm"))
    )
    clean_obs_crash_sentinel(cfg_dir, logger=logging.getLogger("test.obs"))


def test_launch_obs_builds_platform_specific_invocations_and_port_probe() -> None:
    launches: list[tuple[list[str], dict[str, object]]] = []

    def _capture_popen(cmd: list[str], **kwargs: object) -> None:
        launches.append((cmd, kwargs))

    launch_obs(
        Path("/Applications/OBS.app/Contents/MacOS/OBS"),
        start_recording=True,
        allow_multi=True,
        is_macos_fn=lambda: True,
        is_windows_fn=lambda: False,
        popen_fn=_capture_popen,
    )
    assert launches[-1][0][:4] == ["open", "-n", "-a", str(Path("/Applications/OBS.app"))]
    assert "--startrecording" in launches[-1][0]
    assert "--multi" in launches[-1][0]

    launch_obs(
        Path("/opt/obs/bin/obs64.exe"),
        start_recording=False,
        allow_multi=False,
        is_macos_fn=lambda: False,
        is_windows_fn=lambda: True,
        popen_fn=_capture_popen,
    )
    assert "--minimize-to-tray" in launches[-1][0]
    assert launches[-1][1]["cwd"] == str(Path("/opt/obs/bin"))

    launch_obs(
        Path("/usr/bin/obs"),
        start_recording=True,
        allow_multi=False,
        is_macos_fn=lambda: False,
        is_windows_fn=lambda: False,
        popen_fn=_capture_popen,
    )
    assert launches[-1][0] == [
        str(Path("/usr/bin/obs")),
        "--disable-shutdown-check",
        "--startrecording",
    ]
    assert "cwd" not in launches[-1][1]

    class _FakeConn:
        def __enter__(self) -> _FakeConn:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

    assert (
        port_listening("127.0.0.1", 4455, create_connection_fn=lambda *_a, **_kw: _FakeConn())
        is True
    )
    assert (
        port_listening(
            "127.0.0.1",
            4455,
            create_connection_fn=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("refused")),
        )
        is False
    )


def test_stop_input_listeners_handle_windows_typing_ctrl_c_readline_and_sigint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Windows listener: invalid word resets, backspace edits, 'stop\r' sets event.
    ev = threading.Event()
    buf: list[str] = []
    lock = threading.Lock()
    keys = iter(list("xy\rsto\bop\r"))

    class _FakeMsvcrt:
        def kbhit(self) -> bool:
            return True

        def getwch(self) -> str:
            return next(keys)

    monkeypatch.setattr("sys.stdout", io.StringIO())
    listen_windows(
        ev,
        terminal_input_lock=lock,
        stop_input_buffer=buf,
        msvcrt_module=_FakeMsvcrt(),
        sleep_fn=lambda _s: None,
    )
    assert ev.is_set()

    # 2. Windows listener Ctrl-C (\x03) sets event immediately.
    ev_ctrl = threading.Event()

    class _CtrlCMsvcrt:
        def kbhit(self) -> bool:
            return True

        def getwch(self) -> str:
            return "\x03"

    listen_windows(
        ev_ctrl,
        terminal_input_lock=lock,
        stop_input_buffer=[],
        msvcrt_module=_CtrlCMsvcrt(),
        sleep_fn=lambda _s: None,
    )
    assert ev_ctrl.is_set()

    # 3. Readline listener accepts 'quit' and handles OSError gracefully.
    ev_rl = threading.Event()
    monkeypatch.setattr("sys.stdin", io.StringIO("hello\nquit\n"))
    listen_readline(ev_rl, logger=logging.getLogger("test.rl"))
    assert ev_rl.is_set()

    class _BrokenStdin:
        def readline(self) -> str:
            raise OSError("closed pipe")

    ev_err = threading.Event()
    monkeypatch.setattr("sys.stdin", _BrokenStdin())
    listen_readline(ev_err, logger=logging.getLogger("test.rl"))
    assert not ev_err.is_set()

    # 4. start_stop_listener wires SIGINT and restores cleanly.
    installed: list[object] = []
    original_handler = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    console = _recording_console()

    def _capture_signal(_sig: int, handler: object) -> object:
        installed.append(handler)
        return original_handler

    monkeypatch.setattr(signal, "signal", _capture_signal)
    ev_sig, restore = start_stop_listener(
        terminal_input_lock=lock,
        stop_input_buffer=[],
        listen_windows_fn=lambda _e: None,
        listen_readline_fn=lambda _e: None,
        console=console,
        logger=logging.getLogger("test.sig"),
    )
    assert callable(installed[0])
    installed[0](signal.SIGINT, None)  # type: ignore[operator]
    assert ev_sig.is_set()
    restore()


def test_obs_preflight_command_formats_pass_and_fail(tmp_path: Path) -> None:
    console = _recording_console()
    ok_result = SimpleNamespace(
        ok=True,
        status="pass",
        message="OBS ready",
        endpoint="127.0.0.1:4455",
        recording_active=False,
        details=["WebSocket connected"],
        fix_suggestion=None,
    )
    code = run_obs_preflight_command(
        console=console,
        config_factory=lambda: SimpleNamespace(output_folder=tmp_path),
        recorder_factory=lambda _c: SimpleNamespace(check_obs_preflight=lambda: ok_result),
    )
    assert code == 0
    text = console.export_text()
    assert "PASS" in text
    assert "127.0.0.1:4455" in text

    fail_result = SimpleNamespace(
        ok=False,
        status="fail",
        message="OBS unreachable",
        endpoint=None,
        recording_active=None,
        details=[],
        fix_suggestion="Enable WebSocket server in OBS Tools menu.",
    )
    code_fail = run_obs_preflight_command(
        console=console,
        config_factory=lambda: SimpleNamespace(output_folder=tmp_path),
        recorder_factory=lambda _c: SimpleNamespace(check_obs_preflight=lambda: fail_result),
    )
    assert code_fail == 1
    assert "Enable WebSocket server" in console.export_text()


def _make_record_deps(
    tmp_path: Path,
    *,
    console: Console,
    recorder_factory,
    transcriber_factory,
    txt_to_docx_fn=None,
    joke_fn=None,
    preflight_code: int = 0,
    persisted_errors: list[tuple[BaseException, bool]] | None = None,
) -> RecordCommandDeps:
    out_dir = tmp_path / "out"
    log_dir = tmp_path / "logs"
    out_dir.mkdir(exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    cfg = SimpleNamespace(
        output_folder=out_dir,
        log_folder=log_dir,
        default_model="large-v3",
        default_method="local",
        default_language=None,
        transcription_quality="max",
        verification_policy="off",
        verification_model=None,
        audio_frontend="conditioned",
        keep_intermediate_files=False,
        max_recording_hours=2.0,
        openrouter_max_spend_usd=5.0,
        enable_notes=False,
        notes_model="llama3",
        enable_joke=False,
        enable_meme=False,
    )

    def _persist(
        _session: object,
        _out: object,
        exc: BaseException,
        *,
        summary_saved: bool = False,
    ) -> None:
        if persisted_errors is not None:
            persisted_errors.append((exc, summary_saved))

    return RecordCommandDeps(
        console=console,
        show_banner=lambda _c: None,
        config_factory=lambda: cfg,
        load_config=lambda _spend: cfg,
        setup_logging=lambda _name, _dir: logging.getLogger("test.record"),
        get_current_log_file=lambda: None,
        session_factory=TranscriptionSession.create,
        recorder_factory=recorder_factory,
        transcriber_factory=transcriber_factory,
        skips_local_preconversion=lambda _t: True,
        place_transcript_in_output_dir=lambda p, _d, _s: p,
        write_structured_outputs=lambda *_a: [],
        txt_to_docx=txt_to_docx_fn or (lambda p: p.with_suffix(".docx")),
        generate_transcript_joke=joke_fn or (lambda _p: ("Good joke", "wit")),
        resolve_feature=lambda override, default: default if override is None else override,
        notify_saved_summary=lambda _p: None,
        persist_terminal_session_error=_persist,
        exit_on_cli_error=lambda exc, **_kw: (_ for _ in ()).throw(exc),
        run_obs_preflight=lambda: preflight_code,
    )


def test_run_record_command_check_and_consent_decline_and_no_auto_transcribe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = _recording_console()
    deps = _make_record_deps(
        tmp_path,
        console=console,
        recorder_factory=lambda _c: SimpleNamespace(record=lambda _n: tmp_path / "rec.mp4"),
        transcriber_factory=lambda _c: SimpleNamespace(),
        preflight_code=1,
    )
    with pytest.raises(typer.Exit) as check_exit:
        run_record_command(RecordCommandRequest(check=True), deps)
    assert check_exit.value.exit_code == 1

    monkeypatch.setattr("scribe.cli.consent.ensure_recording_consent", lambda _c: False)
    with pytest.raises(typer.Exit) as consent_exit:
        run_record_command(RecordCommandRequest(name="Sync"), deps)
    assert consent_exit.value.exit_code == 0

    rec_file = tmp_path / "sync.mp4"
    rec_file.write_bytes(b"mp4")
    monkeypatch.setattr("scribe.cli.consent.ensure_recording_consent", lambda _c: True)
    deps_no_auto = _make_record_deps(
        tmp_path,
        console=console,
        recorder_factory=lambda _c: SimpleNamespace(record=lambda _n: rec_file),
        transcriber_factory=lambda _c: (_ for _ in ()).throw(
            AssertionError("should not transcribe")
        ),
    )
    run_record_command(RecordCommandRequest(name="Sync", auto_transcribe=False), deps_no_auto)
    assert "Media capture complete" in console.export_text()


def test_run_record_command_partial_artifacts_and_openai_oversize_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    console = _recording_console()
    rec_file = tmp_path / "team.mp4"
    rec_file.write_bytes(b"mp4")
    txt_file = tmp_path / "out" / "team.txt"
    txt_file.parent.mkdir(exist_ok=True)
    txt_file.write_text("Transcript body", encoding="utf-8")

    monkeypatch.setattr("scribe.cli.consent.ensure_recording_consent", lambda _c: True)
    monkeypatch.setattr(
        "scribe.utils.notes_generator.NotesGenerator",
        lambda **_kw: SimpleNamespace(
            generate_notes=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("ollama down"))
        ),
    )
    monkeypatch.setattr(
        "scribe.utils.meme_generator.generate_meeting_meme",
        lambda *_a, **_kw: None,
    )

    class _FakeTranscriber:
        review_phase_callback = None

        def choose_method(self, _m: str) -> str:
            return "local"

        def transcribe(self, _audio: Path, **_kw: object) -> Path:
            return txt_file

    deps = _make_record_deps(
        tmp_path,
        console=console,
        recorder_factory=lambda _c: SimpleNamespace(record=lambda _n: rec_file),
        transcriber_factory=lambda _c: _FakeTranscriber(),
        txt_to_docx_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("docx broken")),
        joke_fn=lambda _p: None,
    )

    with pytest.raises(typer.Exit) as partial_exit:
        run_record_command(
            RecordCommandRequest(
                name="Team Sync",
                auto_transcribe=True,
                notes=True,
                joke=True,
                meme=True,
            ),
            deps,
        )
    assert partial_exit.value.exit_code == 1
    out_text = console.export_text()
    assert "Recording & Transcription Partial" in out_text
    assert "DOCX generation failed" in out_text
    assert "Notes generation failed" in out_text
    assert "Joke generation returned no result" in out_text
    assert "Meme generation returned no result" in out_text

    # OpenAI >24MB compressed file still >24MB fails with TranscriptionError and persists session.
    persisted: list[tuple[BaseException, bool]] = []
    big_mp3 = tmp_path / "big.mp3"
    big_mp3.write_bytes(b"0")

    class _OpenAITranscriber:
        review_phase_callback = None

        def choose_method(self, _m: str) -> str:
            return "openai"

    class _FakeConverter:
        def convert_to_mp3(self, *_a: object, **_kw: object) -> Path:
            return big_mp3

    monkeypatch.setattr("scribe.core.converter.Converter", _FakeConverter)
    real_stat = Path.stat
    monkeypatch.setattr(
        Path,
        "stat",
        lambda self, *a, **kw: (
            SimpleNamespace(st_size=26 * 1024 * 1024)
            if self in {rec_file, big_mp3}
            else real_stat(self, *a, **kw)
        ),
    )

    deps_big = _make_record_deps(
        tmp_path,
        console=console,
        recorder_factory=lambda _c: SimpleNamespace(record=lambda _n: rec_file),
        transcriber_factory=lambda _c: _OpenAITranscriber(),
        persisted_errors=persisted,
    )
    with pytest.raises(TranscriptionError, match="still too large"):
        run_record_command(
            RecordCommandRequest(name="Big", auto_transcribe=True, method="openai"),
            deps_big,
        )
    assert len(persisted) == 1
    assert isinstance(persisted[0][0], ScribeError)
    assert persisted[0][1] is False

    # ProcessError during OpenAI MP3 conversion also wraps into TranscriptionError.
    class _FailingConverter:
        def convert_to_mp3(self, *_a: object, **_kw: object) -> Path:
            raise ProcessError("ffmpeg dead")

    monkeypatch.setattr("scribe.core.converter.Converter", _FailingConverter)
    with pytest.raises(TranscriptionError, match="Recording conversion failed: ffmpeg dead"):
        run_record_command(
            RecordCommandRequest(name="BigFail", auto_transcribe=True, method="openai"),
            deps_big,
        )
