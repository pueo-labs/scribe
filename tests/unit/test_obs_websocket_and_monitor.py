"""Deterministic unit and fault-injection tests for `obs_websocket` and `obs_monitor`."""

from __future__ import annotations

import io
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from scribe.core.obs_monitor import (
    RecordingStopResult,
    check_recording_duration_limit,
    clear_recording_status,
    format_recording_status,
    wait_for_stop_cli,
    wait_for_stop_with_input,
    write_recording_status,
)
from scribe.core.obs_websocket import (
    candidate_obs_hosts,
    candidate_obs_ports,
    check_obs_preflight,
    get_effective_record_dir,
    numeric_status_value,
    reconnect_obs_client,
    set_record_dir_if_possible,
    start_recording_if_needed,
    try_connect_to_running_obs,
    wait_for_obs_startup,
)
from scribe.core.recording_policy import OBSActiveRecordingError, OBSAuthenticationError
from scribe.exceptions import ProcessError

_TEST_CREDENTIAL = "synthetic-test-value"
_BAD_TEST_CREDENTIAL = "synthetic-wrong-value"


class _FakeConsole:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, *args: Any, **kwargs: Any) -> None:
        del kwargs
        self.lines.append(" ".join(str(a) for a in args))


class _FakeReqError(Exception):
    pass


class _FakeErrorMod:
    OBSSDKRequestError = _FakeReqError


def _obs_cfg(**overrides: Any) -> SimpleNamespace:
    defaults: dict[str, Any] = {
        "exists": False,
        "path": None,
        "error": None,
        "server_enabled": None,
        "server_port": None,
        "auth_required": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_candidate_hosts_ports_and_numeric_status() -> None:
    assert candidate_obs_hosts("127.0.0.1") == ["127.0.0.1", "::1"]
    assert candidate_obs_hosts("localhost") == ["localhost", "127.0.0.1", "::1"]
    assert candidate_obs_ports(4455) == [4455]
    assert candidate_obs_ports(4466) == [4466, 4455]

    status = SimpleNamespace(output_bytes=1024, output_duration=2.5, flag=True, text="10")
    assert numeric_status_value(status, "output_bytes") == 1024
    assert numeric_status_value(status, "output_duration") == 2.5
    assert numeric_status_value(status, "flag") is None
    assert numeric_status_value(status, "text") is None
    assert numeric_status_value(status, "missing") is None


def test_check_obs_preflight_covers_config_auth_and_mux_failures() -> None:
    # Port mismatch
    res_port = check_obs_preflight(
        obs_host="127.0.0.1",
        obs_port=4455,
        obs_password="",
        obs_available=True,
        obs_reqs_mod=SimpleNamespace(),
        obs_error_mod=_FakeErrorMod,
        hosts=["127.0.0.1"],
        ports=[4455],
        obs_process_running_fn=lambda: True,
        obs_recording_process_running_fn=lambda: False,
        read_obs_websocket_config_fn=lambda: _obs_cfg(
            exists=True, server_enabled=True, server_port=4499
        ),
        port_listening_fn=lambda *_a: False,
    )
    assert not res_port.ok
    assert "port mismatch" in res_port.message.lower()

    # Auth required without configured password
    res_pw = check_obs_preflight(
        obs_host="127.0.0.1",
        obs_port=4455,
        obs_password=None,
        obs_available=True,
        obs_reqs_mod=SimpleNamespace(),
        obs_error_mod=_FakeErrorMod,
        hosts=["127.0.0.1"],
        ports=[4455],
        obs_process_running_fn=lambda: True,
        obs_recording_process_running_fn=lambda: False,
        read_obs_websocket_config_fn=lambda: _obs_cfg(
            exists=True, server_enabled=True, server_port=4455, auth_required=True
        ),
        port_listening_fn=lambda *_a: False,
    )
    assert not res_pw.ok
    assert "password" in res_pw.message.lower()

    # Port closed while recording mux is active
    res_mux = check_obs_preflight(
        obs_host="127.0.0.1",
        obs_port=4455,
        obs_password=_TEST_CREDENTIAL,
        obs_available=True,
        obs_reqs_mod=SimpleNamespace(),
        obs_error_mod=_FakeErrorMod,
        hosts=["127.0.0.1"],
        ports=[4455],
        obs_process_running_fn=lambda: True,
        obs_recording_process_running_fn=lambda: True,
        read_obs_websocket_config_fn=_obs_cfg,
        port_listening_fn=lambda *_a: False,
    )
    assert not res_mux.ok
    assert "appears to be recording" in res_mux.message.lower()

    # Port open, SDK raises auth failure
    bad_reqs = SimpleNamespace(
        ReqClient=MagicMock(side_effect=_FakeReqError("authentication failed"))
    )
    res_auth = check_obs_preflight(
        obs_host="127.0.0.1",
        obs_port=4455,
        obs_password=_BAD_TEST_CREDENTIAL,
        obs_available=True,
        obs_reqs_mod=bad_reqs,
        obs_error_mod=_FakeErrorMod,
        hosts=["127.0.0.1"],
        ports=[4455],
        obs_process_running_fn=lambda: True,
        obs_recording_process_running_fn=lambda: False,
        read_obs_websocket_config_fn=_obs_cfg,
        port_listening_fn=lambda *_a: True,
    )
    assert not res_auth.ok
    assert "authentication failed" in res_auth.message.lower()

    # Port open, non-auth failure across all hosts
    err_reqs = SimpleNamespace(ReqClient=MagicMock(side_effect=ValueError("invalid host")))
    res_open_fail = check_obs_preflight(
        obs_host="127.0.0.1",
        obs_port=4455,
        obs_password=_TEST_CREDENTIAL,
        obs_available=True,
        obs_reqs_mod=err_reqs,
        obs_error_mod=_FakeErrorMod,
        hosts=["127.0.0.1"],
        ports=[4455],
        obs_process_running_fn=lambda: True,
        obs_recording_process_running_fn=lambda: False,
        read_obs_websocket_config_fn=_obs_cfg,
        port_listening_fn=lambda *_a: True,
    )
    assert not res_open_fail.ok
    assert "status request failed" in res_open_fail.message.lower()


def test_try_connect_and_wait_for_startup_retry_and_auth_paths() -> None:
    logger = logging.getLogger("test.obs_ws")

    # Retry "not ready" twice, succeed on third attempt
    client = MagicMock()
    client.get_record_status.side_effect = [
        _FakeReqError("OBS not ready"),
        _FakeReqError("OBS not ready"),
        SimpleNamespace(output_active=False),
    ]
    reqs = SimpleNamespace(ReqClient=MagicMock(return_value=client))
    connected = try_connect_to_running_obs(
        hosts=["127.0.0.1"],
        ports=[4455],
        obs_password=_TEST_CREDENTIAL,
        obs_reqs_mod=reqs,
        obs_error_mod=_FakeErrorMod,
        port_listening_fn=lambda *_a: True,
        sleep_fn=lambda _s: None,
        logger=logger,
    )
    assert connected is client

    # Auth error raises OBSAuthenticationError and disconnects client
    auth_client = MagicMock()
    auth_client.get_record_status.side_effect = _FakeReqError("authentication failed")
    reqs_auth = SimpleNamespace(ReqClient=MagicMock(return_value=auth_client))
    with pytest.raises(OBSAuthenticationError):
        try_connect_to_running_obs(
            hosts=["127.0.0.1"],
            ports=[4455],
            obs_password=_BAD_TEST_CREDENTIAL,
            obs_reqs_mod=reqs_auth,
            obs_error_mod=_FakeErrorMod,
            port_listening_fn=lambda *_a: True,
            sleep_fn=lambda _s: None,
            logger=logger,
        )
    auth_client.disconnect.assert_called_once()

    # wait_for_obs_startup recovers after "not ready"
    startup_client = MagicMock()
    startup_client.get_record_status.side_effect = [
        _FakeReqError("not ready"),
        SimpleNamespace(output_active=False),
    ]
    reqs_startup = SimpleNamespace(ReqClient=MagicMock(return_value=startup_client))
    found = wait_for_obs_startup(
        hosts=["127.0.0.1"],
        ports=[4455],
        max_wait_seconds=2,
        obs_password=_TEST_CREDENTIAL,
        obs_reqs_mod=reqs_startup,
        obs_error_mod=_FakeErrorMod,
        port_listening_fn=lambda *_a: True,
        sleep_fn=lambda _s: None,
        logger=logger,
    )
    assert found is startup_client


def test_reconnect_set_dir_effective_dir_and_start_recording_faults(tmp_path: Path) -> None:
    logger = logging.getLogger("test.obs_ws")
    console = _FakeConsole()

    # Reconnect fails on socket error then succeeds on second host
    good_client = MagicMock()
    bad_client = MagicMock()
    bad_client.get_record_status.side_effect = ConnectionResetError("drop")
    reqs = SimpleNamespace(ReqClient=MagicMock(side_effect=[bad_client, good_client]))
    reconnected = reconnect_obs_client(
        obs_host="localhost",
        obs_port=4455,
        obs_password=_TEST_CREDENTIAL,
        obs_reqs_mod=reqs,
        port_listening_fn=lambda *_a: True,
        logger=logger,
    )
    assert reconnected is good_client
    bad_client.disconnect.assert_called_once()

    # set_record_dir_if_possible rejects active recording and handles SDK error
    active_client = MagicMock()
    active_client.get_record_status.return_value = SimpleNamespace(output_active=True)
    assert (
        set_record_dir_if_possible(
            active_client,
            str(tmp_path),
            obs_error_mod=_FakeErrorMod,
            console=console,
            logger=logger,
        )
        is False
    )

    err_client = MagicMock()
    err_client.get_record_status.return_value = SimpleNamespace(output_active=False)
    err_client.get_record_directory.side_effect = RuntimeError("query fail")
    err_client.set_record_directory.side_effect = _FakeReqError("rejected")
    assert (
        set_record_dir_if_possible(
            err_client,
            str(tmp_path),
            obs_error_mod=_FakeErrorMod,
            console=console,
            logger=logger,
        )
        is False
    )
    assert get_effective_record_dir(err_client, str(tmp_path), logger=logger) == str(
        tmp_path.resolve()
    )

    # start_recording_if_needed refuses active recording
    with pytest.raises(OBSActiveRecordingError):
        start_recording_if_needed(
            active_client,
            console=console,
            logger=logger,
            sleep_fn=lambda _s: None,
        )

    # start_recording_if_needed fails when counters never advance
    stalled_client = MagicMock()
    stalled_client.get_record_status.side_effect = [
        SimpleNamespace(output_active=False),
        SimpleNamespace(output_active=True, output_bytes=100, output_duration=0),
        SimpleNamespace(output_active=True, output_bytes=100, output_duration=0),
    ]
    ticks = iter([0.0, 0.1, 0.2, 5.0])
    with pytest.raises(ProcessError, match="counters did not advance"):
        start_recording_if_needed(
            stalled_client,
            timeout=1.0,
            console=console,
            logger=logger,
            monotonic_fn=lambda: next(ticks),
            sleep_fn=lambda _s: None,
        )


def test_monitor_status_rendering_and_duration_limit() -> None:
    buf = io.StringIO()
    lock = threading.Lock()
    assert format_recording_status(65.0, "st", include_prompt=True) == (
        "Recording: 01:05  |  Stop [s/stop, Enter]: st"
    )
    write_recording_status(
        65.0,
        include_prompt=False,
        terminal_input_lock=lock,
        stop_input_buffer=["s"],
        stdout=buf,
    )
    assert "\rRecording: 01:05" in buf.getvalue()
    clear_recording_status(terminal_input_lock=lock, stdout=buf)

    stop_event = threading.Event()
    console = _FakeConsole()
    logger = logging.getLogger("test.obs_monitor")
    warned, auto = check_recording_duration_limit(
        elapsed_seconds=3000.0,
        stop_event=stop_event,
        warning_issued=False,
        auto_stop_announced=False,
        max_recording_hours=1.0,
        recording_warning_fraction=0.8,
        console=console,
        logger=logger,
    )
    assert warned is True
    assert auto is False
    assert not stop_event.is_set()

    warned, auto = check_recording_duration_limit(
        elapsed_seconds=3600.0,
        stop_event=stop_event,
        warning_issued=warned,
        auto_stop_announced=auto,
        max_recording_hours=1.0,
        recording_warning_fraction=0.8,
        console=console,
        logger=logger,
    )
    assert warned is True
    assert auto is True
    assert stop_event.is_set()


def test_wait_for_stop_with_input_stall_reconnect_and_deadman() -> None:
    console = _FakeConsole()
    logger = logging.getLogger("test.obs_monitor")

    # 1. Stall warning emitted when output_bytes stops advancing, then unexpected stop
    stall_client = MagicMock()
    stall_client.get_record_status.side_effect = [
        SimpleNamespace(output_active=True, output_bytes=500),
        SimpleNamespace(output_active=True, output_bytes=500),
        SimpleNamespace(output_active=False, output_bytes=500),
    ]
    mono_ticks = iter([0.0, 1.0, 20.0])
    stop_event = threading.Event()
    res = wait_for_stop_with_input(
        stall_client,
        stop_event,
        reconnect_fn=lambda: None,
        check_duration_limit_fn=lambda _e, _ev, w, a: (w, a),
        write_status_fn=lambda *_a: None,
        clear_status_fn=lambda: None,
        console=console,
        logger=logger,
        time_fn=lambda: 1.0,
        monotonic_fn=lambda: next(mono_ticks, 25.0),
        sleep_fn=lambda _s: None,
    )
    assert res == RecordingStopResult(None, True)
    assert any("stopped advancing" in line for line in console.lines)

    # 2. Stop command fails -> reconnect succeeds -> retries stop_record -> deadman expires
    console.lines.clear()
    broken_client = MagicMock()
    broken_client.get_record_status.return_value = SimpleNamespace(output_active=True)
    broken_client.stop_record.side_effect = ConnectionError("broken pipe")

    replacement = MagicMock()
    replacement.get_record_status.return_value = SimpleNamespace(output_active=True)
    replacement.stop_record.return_value = SimpleNamespace(output_path="/tmp/out.mkv")

    wall_ticks = iter([100.0, 101.0, 102.0, 140.0])
    stop_event2 = threading.Event()
    stop_event2.set()
    res2 = wait_for_stop_with_input(
        broken_client,
        stop_event2,
        reconnect_fn=lambda: replacement,
        check_duration_limit_fn=lambda _e, _ev, w, a: (w, a),
        write_status_fn=lambda *_a: None,
        clear_status_fn=lambda: None,
        console=console,
        logger=logger,
        time_fn=lambda: next(wall_ticks, 200.0),
        monotonic_fn=lambda: 0.0,
        sleep_fn=lambda _s: None,
        deadman_seconds=30.0,
    )
    assert res2 == RecordingStopResult("/tmp/out.mkv", False)
    replacement.disconnect.assert_called_once()


def test_wait_for_stop_cli_websocket_and_manual_paths() -> None:
    console = _FakeConsole()
    logger = logging.getLogger("test.obs_monitor")

    ev = threading.Event()
    ev.set()

    # With working WebSocket client
    ok_client = MagicMock()
    ok_client.stop_record.return_value = SimpleNamespace(output_path="/tmp/cli.mp4")
    assert (
        wait_for_stop_cli(
            ev,
            ok_client,
            check_duration_limit_fn=lambda _e, _ev, w, a: (w, a),
            write_status_fn=lambda *_a: None,
            clear_status_fn=lambda: None,
            console=console,
            logger=logger,
            sleep_fn=lambda _s: None,
        )
        == "/tmp/cli.mp4"
    )

    # With failing WebSocket client -> manual fallback
    bad_client = MagicMock()
    bad_client.stop_record.side_effect = RuntimeError("refused")
    assert (
        wait_for_stop_cli(
            ev,
            bad_client,
            check_duration_limit_fn=lambda _e, _ev, w, a: (w, a),
            write_status_fn=lambda *_a: None,
            clear_status_fn=lambda: None,
            console=console,
            logger=logger,
            sleep_fn=lambda _s: None,
        )
        is None
    )

    # Without client -> manual fallback
    assert (
        wait_for_stop_cli(
            ev,
            None,
            check_duration_limit_fn=lambda _e, _ev, w, a: (w, a),
            write_status_fn=lambda *_a: None,
            clear_status_fn=lambda: None,
            console=console,
            logger=logger,
            sleep_fn=lambda _s: None,
        )
        is None
    )
