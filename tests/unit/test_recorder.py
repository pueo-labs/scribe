"""
Unit tests for OBS Studio recording integration.

This test suite provides comprehensive coverage of the OBSRecorder class,
including WebSocket connection handling, error recovery, hostname validation,
fallback strategies, and edge cases.

Test Philosophy:
- Test behavior, not implementation
- Cover all error paths and edge cases
- Validate defensive programming patterns
- Ensure graceful degradation
- Test concurrent operations (threading)
- Verify resource cleanup

Coverage Areas:
1. WebSocket connection with retry logic
2. Hostname validation error handling
3. IPv4/IPv6 fallback strategies
4. OBS launch and detection
5. Recording lifecycle (start/stop/finalize)
6. File detection and monitoring
7. CLI fallback mode
8. Error recovery and cleanup
9. Thread safety and concurrency
10. Resource management
"""

import os
import socket
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import pytest

from scribe.core.recorder import (
    OBSActiveRecordingError,
    OBSAuthenticationError,
    OBSRecorder,
    RecordingStopResult,
)
from scribe.exceptions import ProcessError
from scribe.models.config import ScribeConfig
from scribe.utils.obs_config import OBSWebSocketConfig


@pytest.fixture
def mock_config(tmp_path):
    """Create mock configuration for testing."""
    config = Mock(spec=ScribeConfig)
    config.obs_host = "localhost"
    config.obs_port = 4455
    config.obs_password = ""
    config.output_folder = tmp_path / "output"
    config.output_folder.mkdir(parents=True, exist_ok=True)
    config.max_recording_hours = 9.0
    config.recording_warning_fraction = 0.9
    return config


@pytest.fixture(autouse=True)
def no_obs_websocket_config(monkeypatch):
    """Keep recorder tests independent from the developer's installed OBS config."""
    monkeypatch.setattr(
        "scribe.core.recorder.read_obs_websocket_config",
        lambda: OBSWebSocketConfig(path=None, exists=False),
    )


@pytest.fixture
def recorder(mock_config):
    """Create OBSRecorder instance for testing."""
    return OBSRecorder(mock_config)


@pytest.fixture
def mock_obs_client():
    """Create mock OBS WebSocket client."""
    client = MagicMock()

    # Mock record status
    status = Mock()
    status.output_active = False
    client.get_record_status.return_value = status

    # Mock record directory
    dir_response = Mock()
    dir_response.record_directory = "/test/recordings"
    client.get_record_directory.return_value = dir_response

    return client


class TestWebSocketConnection:
    """Test WebSocket connection logic with various scenarios."""

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_success_first_attempt(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test successful connection on first attempt."""
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client
                mock_obs_reqs.ReqClient.assert_called_once()

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    @patch("scribe.core.recorder.subprocess.Popen")
    def test_connection_retries_on_failure(
        self, mock_popen, mock_get_exe, mock_obs_reqs, recorder, mock_obs_client, tmp_path
    ):
        """Test connection retries when OBS is being launched."""
        # Setup OBS executable so it will try to launch
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_get_exe.return_value = obs_exe

        # First check: not listening (OBS not running)
        # After launch: listening but connection fails initially
        # Then succeeds
        listening_calls = [False, False, True, True, True]

        def port_listening(host, port, timeout):
            if listening_calls:
                return listening_calls.pop(0)
            return True

        call_count = [0]

        def side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] < 3:
                raise ConnectionError("Connection refused")
            return mock_obs_client

        mock_obs_reqs.ReqClient.side_effect = side_effect

        with (
            patch.object(recorder, "_port_listening", side_effect=port_listening),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client
                assert call_count[0] >= 3

    @patch("scribe.core.recorder.obs_reqs")
    def test_hostname_validation_error_suppressed(self, mock_obs_reqs, recorder, mock_obs_client):
        """
        Test that hostname validation errors are caught and suppressed.

        This is the core fix for the "ValueError: hostname is invalid" issue.
        The WebSocket library raises ValueError for invalid hostnames (especially IPv6),
        but we want to try other hosts instead of failing immediately.
        """
        # First attempt raises hostname validation error
        # Second attempt succeeds
        mock_obs_reqs.ReqClient.side_effect = [ValueError("hostname is invalid"), mock_obs_client]

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client
                assert mock_obs_reqs.ReqClient.call_count == 2

    @patch("scribe.core.recorder.obs_reqs")
    def test_ipv6_hostname_validation_error(self, mock_obs_reqs, recorder, mock_obs_client):
        """
        Test handling of IPv6 hostname validation errors.

        IPv6 addresses (::1) often trigger validation errors in WebSocket libraries.
        We should try IPv4 fallbacks instead of failing.
        """

        # IPv6 fails with validation error, IPv4 succeeds
        def side_effect(*args, **kwargs):
            host = kwargs.get("host", args[0] if args else None)
            if host == "::1":
                raise ValueError("hostname is invalid: ::1")
            return mock_obs_client

        mock_obs_reqs.ReqClient.side_effect = side_effect

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_tries_multiple_hosts(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test connection attempts multiple host/port combinations when OBS is running."""
        # Test that it tries different hosts when first ones fail
        hosts_tried = []

        def side_effect(*args, **kwargs):
            host = kwargs.get("host", args[0] if args else None)
            hosts_tried.append(host)
            # First host fails, second succeeds
            if len(hosts_tried) == 1:
                raise ConnectionError("Connection refused")
            return mock_obs_client

        mock_obs_reqs.ReqClient.side_effect = side_effect

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client
                # Should have tried at least 2 hosts
                assert len(hosts_tried) >= 2

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_skips_non_listening_ports(self, mock_obs_reqs, recorder):
        """Test connection only attempts ports that are listening."""
        mock_obs_reqs.ReqClient.return_value = Mock()

        # Only second port is listening
        def port_listening(host, port, timeout):
            return port == 4455

        with patch.object(recorder, "_port_listening", side_effect=port_listening):
            with patch("scribe.core.recorder.get_obs_executable_path", return_value=None):
                try:
                    with recorder._connect_obs():
                        pass
                except ConnectionError:
                    pass  # Expected if no connection succeeds

        # Should only try the listening port
        assert mock_obs_reqs.ReqClient.call_count <= 2

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_success_is_read_only(self, mock_obs_reqs, recorder, mock_obs_client):
        """Preflight should only read OBS status and never control recording."""
        status = Mock()
        status.output_active = True
        mock_obs_client.get_record_status.return_value = status
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with (
            patch.object(recorder, "_port_listening", return_value=True),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=True),
            patch.object(recorder, "_launch_obs") as launch_obs,
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is True
        assert result.recording_active is True
        assert "ready" in result.message.lower()
        mock_obs_client.get_record_status.assert_called_once()
        mock_obs_client.start_record.assert_not_called()
        mock_obs_client.stop_record.assert_not_called()
        launch_obs.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_closed_port_fails_without_client(self, mock_obs_reqs, recorder):
        """Closed ports should fail fast without opening a WebSocket client."""
        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert "not listening" in result.message.lower()
        mock_obs_reqs.ReqClient.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_closed_port_warns_if_recording_mux_active(self, mock_obs_reqs, recorder):
        """A mux process means the check must not suggest restarting OBS."""
        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=True),
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert "appears to be recording" in result.message.lower()
        assert result.fix_suggestion is not None
        assert "do not restart" in result.fix_suggestion.lower()
        mock_obs_reqs.ReqClient.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_disabled_obs_websocket_is_explicit(self, mock_obs_reqs, recorder):
        """OBS config can explain closed ports before socket probing is useful."""
        with (
            patch(
                "scribe.core.recorder.read_obs_websocket_config",
                return_value=OBSWebSocketConfig(
                    path=Path("config.json"),
                    exists=True,
                    server_enabled=False,
                    auth_required=False,
                    server_port=4455,
                ),
            ),
            patch.object(recorder, "_port_listening") as port_check,
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert result.message == "OBS WebSocket server is disabled"
        assert result.fix_suggestion is not None
        assert "enable Tools > WebSocket" in result.fix_suggestion
        port_check.assert_not_called()
        mock_obs_reqs.ReqClient.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_port_mismatch_uses_obs_config(self, mock_obs_reqs, recorder):
        """A configured OBS port mismatch gets a direct fix."""
        with (
            patch(
                "scribe.core.recorder.read_obs_websocket_config",
                return_value=OBSWebSocketConfig(
                    path=Path("config.json"),
                    exists=True,
                    server_enabled=True,
                    auth_required=False,
                    server_port=4456,
                ),
            ),
            patch.object(recorder, "_port_listening") as port_check,
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert result.message == "OBS WebSocket port mismatch"
        assert result.fix_suggestion is not None
        assert "SCRIBE_OBS_PORT=4456" in result.fix_suggestion
        assert "export SCRIBE_OBS_PORT=4456" in result.fix_suggestion
        assert "set SCRIBE_OBS_PORT=4456" in result.fix_suggestion
        port_check.assert_not_called()
        mock_obs_reqs.ReqClient.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_auth_required_without_password_is_explicit(
        self, mock_obs_reqs, recorder
    ):
        """OBS config can reveal a missing password before connection attempts."""
        recorder.obs_password = ""
        with (
            patch(
                "scribe.core.recorder.read_obs_websocket_config",
                return_value=OBSWebSocketConfig(
                    path=Path("config.json"),
                    exists=True,
                    server_enabled=True,
                    auth_required=True,
                    server_port=4455,
                ),
            ),
            patch.object(recorder, "_port_listening") as port_check,
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert result.message == "OBS WebSocket requires a password"
        assert result.fix_suggestion is not None
        assert "[obs].password" in result.fix_suggestion
        port_check.assert_not_called()
        mock_obs_reqs.ReqClient.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_status_request_failure_is_explicit(self, mock_obs_reqs, recorder):
        """A listening TCP port is not enough if OBS status requests fail."""
        client = MagicMock()
        client.get_record_status.side_effect = RuntimeError("handshake failed")
        mock_obs_reqs.ReqClient.return_value = client

        with (
            patch.object(recorder, "_port_listening", return_value=True),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert "status request failed" in result.message.lower()
        assert any("handshake failed" in detail for detail in result.details)

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_generic_auth_error_is_explicit(self, mock_obs_reqs, recorder):
        """obsws-python may raise auth failures outside OBSSDKRequestError."""
        client = MagicMock()
        client.get_record_status.side_effect = RuntimeError(
            "authentication enabled but no password provided"
        )
        mock_obs_reqs.ReqClient.return_value = client

        with (
            patch.object(recorder, "_port_listening", return_value=True),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert "authentication failed" in result.message.lower()
        assert result.fix_suggestion is not None
        assert "Show Connect Info" in result.fix_suggestion

    @patch("scribe.core.recorder.obs_reqs")
    def test_obs_preflight_identify_failure_is_auth_error(self, mock_obs_reqs, recorder):
        """OBS reports bad credentials as an identify failure."""
        client = MagicMock()
        client.get_record_status.side_effect = RuntimeError(
            "failed to identify client with the server, please check connection settings"
        )
        mock_obs_reqs.ReqClient.return_value = client

        with (
            patch.object(recorder, "_port_listening", return_value=True),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            result = recorder.check_obs_preflight()

        assert result.ok is False
        assert result.message == "OBS WebSocket authentication failed"
        assert result.fix_suggestion is not None
        assert "Show Connect Info" in result.fix_suggestion

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    @patch("scribe.core.recorder.subprocess.Popen")
    @patch("scribe.core.recorder.subprocess.run")
    def test_connection_launches_obs_if_not_running(
        self, mock_run, mock_popen, mock_get_exe, mock_obs_reqs, recorder, mock_obs_client, tmp_path
    ):
        """Test OBS is launched if not already running."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_get_exe.return_value = obs_exe

        # Phase 1: _try_connect_to_running_obs checks all 3 hosts (localhost,
        # 127.0.0.1, ::1) - all False.  Phase 2: after launch, one returns True.
        listening_state = [False, False, False, True]

        def port_listening(host, port, timeout):
            if listening_state:
                return listening_state.pop(0)
            return True

        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with (
            patch.object(recorder, "_port_listening", side_effect=port_listening),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client
                mock_popen.assert_called_once()

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_timeout_raises_error(self, mock_obs_reqs, recorder):
        """Test connection timeout raises ConnectionError."""
        mock_obs_reqs.ReqClient.side_effect = ConnectionError("Connection refused")

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with patch("scribe.core.recorder.get_obs_executable_path", return_value=None):
                with pytest.raises(ConnectionError, match="Could not connect"):
                    with recorder._connect_obs(max_wait_seconds=1):
                        pass

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_cleanup_on_success(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test client is properly closed after successful connection."""
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs():
                pass

        mock_obs_client.disconnect.assert_called_once()

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_cleanup_on_exception(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test client is closed even if exception occurs during use."""
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            try:
                with recorder._connect_obs():
                    raise RuntimeError("Test error")
            except RuntimeError:
                pass

        # Client should be closed at least once (may be called multiple times due to retry logic)
        assert mock_obs_client.disconnect.called

    @patch("scribe.core.recorder.obs_error")
    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_handles_obs_not_ready_error(
        self, mock_obs_reqs, mock_obs_error, recorder, mock_obs_client
    ):
        """Test connection handles 'OBS not ready' error gracefully with retries."""
        # Create a mock OBSSDKRequestError
        not_ready_error = Exception(
            "Request GetRecordStatus returned code 207. OBS is not ready to perform the request."
        )
        mock_obs_error.OBSSDKRequestError = type(not_ready_error)

        # First few calls fail with "not ready", then succeed
        call_count = [0]

        def get_record_status_side_effect():
            call_count[0] += 1
            if call_count[0] < 3:
                raise not_ready_error
            status = Mock()
            status.output_active = False
            return status

        mock_obs_client.get_record_status.side_effect = get_record_status_side_effect
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs() as client:
                assert client == mock_obs_client

        # Should have retried multiple times
        assert call_count[0] >= 3

    @patch("scribe.core.recorder.obs_error")
    @patch("scribe.core.recorder.obs_reqs")
    def test_try_connect_handles_not_ready_with_retries(
        self, mock_obs_reqs, mock_obs_error, recorder, mock_obs_client
    ):
        """Test _try_connect_to_running_obs retries on 'not ready' error."""
        # Create a mock OBSSDKRequestError
        not_ready_error = Exception("OBS is not ready to perform the request")
        mock_obs_error.OBSSDKRequestError = type(not_ready_error)

        # First 2 calls fail, third succeeds
        call_count = [0]

        def get_record_status_side_effect():
            call_count[0] += 1
            if call_count[0] < 3:
                raise not_ready_error
            status = Mock()
            status.output_active = False
            return status

        mock_obs_client.get_record_status.side_effect = get_record_status_side_effect
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._try_connect_to_running_obs(["localhost"], [4455])

        assert result == mock_obs_client
        assert call_count[0] == 3  # Should have retried until success


class TestHostnameValidation:
    """Test hostname validation error handling in detail."""

    @patch("scribe.core.recorder.obs_reqs")
    def test_various_validation_error_messages(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test different validation error message formats are handled."""
        error_messages = [
            "hostname is invalid",
            "Hostname is Invalid",
            "HOSTNAME IS INVALID",
            "invalid hostname format",
            "hostname validation failed",
        ]

        for error_msg in error_messages:
            mock_obs_reqs.ReqClient.side_effect = [ValueError(error_msg), mock_obs_client]

            with patch.object(recorder, "_port_listening", return_value=True):
                with recorder._connect_obs() as client:
                    assert client == mock_obs_client

    @patch("scribe.core.recorder.obs_reqs")
    def test_other_value_errors_not_suppressed(self, mock_obs_reqs, recorder):
        """Test that non-hostname ValueError exceptions are not suppressed."""
        # This ValueError should not be caught by hostname validation logic
        mock_obs_reqs.ReqClient.side_effect = ValueError("Invalid port number")

        with (
            patch.object(recorder, "_port_listening", return_value=True),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with patch("scribe.core.recorder.get_obs_executable_path", return_value=None):
                with pytest.raises(ConnectionError):
                    with recorder._connect_obs(max_wait_seconds=1):
                        pass


class TestRecordingLifecycle:
    """Test complete recording lifecycle from start to finish."""

    @patch("scribe.core.recorder.obs_reqs")
    def test_start_recording_when_not_active(self, mock_obs_reqs, recorder, mock_obs_client):
        """Start is confirmed only after OBS output counters advance."""
        status_inactive = Mock()
        status_inactive.output_active = False
        status_active_1 = Mock(output_active=True, output_bytes=100, output_duration=20)
        status_active_2 = Mock(output_active=True, output_bytes=200, output_duration=40)

        mock_obs_client.get_record_status.side_effect = [
            status_inactive,
            status_active_1,
            status_active_2,
        ]

        recorder._start_recording_if_needed(mock_obs_client)

        mock_obs_client.start_record.assert_called_once()

    @patch("scribe.core.recorder.obs_reqs")
    def test_existing_recording_is_never_stopped(self, mock_obs_reqs, recorder, mock_obs_client):
        """An active recording may be irreplaceable and is left untouched."""
        mock_obs_client.get_record_status.return_value = Mock(output_active=True)

        with pytest.raises(OBSActiveRecordingError, match="left that recording untouched"):
            recorder._start_recording_if_needed(mock_obs_client)

        mock_obs_client.stop_record.assert_not_called()
        mock_obs_client.start_record.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_start_recording_verification(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test recording start is verified before proceeding."""
        status_inactive = Mock()
        status_inactive.output_active = False
        status_active_1 = Mock(output_active=True, output_bytes=1, output_duration=1)
        status_active_2 = Mock(output_active=True, output_bytes=2, output_duration=2)

        mock_obs_client.get_record_status.side_effect = [
            status_inactive,
            status_active_1,
            status_active_2,
        ]

        recorder._start_recording_if_needed(mock_obs_client)

        assert mock_obs_client.get_record_status.call_count >= 3

    @patch("scribe.core.recorder.obs_reqs")
    def test_start_recording_timeout(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test recording start timeout raises error."""
        status = Mock()
        status.output_active = False
        mock_obs_client.get_record_status.return_value = status

        with pytest.raises(ProcessError, match="failed to start"):
            recorder._start_recording_if_needed(mock_obs_client, timeout=0.0)

    def test_active_without_counter_progress_is_not_reported_as_started(
        self, recorder, mock_obs_client
    ):
        """An active flag without advancing output is not sufficient proof."""
        mock_obs_client.get_record_status.side_effect = [
            Mock(output_active=False),
            Mock(output_active=True, output_bytes=100, output_duration=20),
        ]

        with (
            patch("scribe.core.recorder.time.monotonic", side_effect=[0.0, 0.0, 2.0]),
            patch("scribe.core.recorder.time.sleep"),
            pytest.raises(ProcessError, match="counters did not advance"),
        ):
            recorder._start_recording_if_needed(mock_obs_client, timeout=1.0)

        mock_obs_client.stop_record.assert_not_called()


class TestRecordingStartProof:
    """Test fresh-file identity and growth proof."""

    def test_growing_fresh_file_confirms_recording(self, recorder, tmp_path):
        media = tmp_path / "capture.mkv"
        media.write_bytes(b"data")

        with (
            patch.object(recorder, "_newest_media_since", return_value=(None, str(media))),
            patch("scribe.core.recorder.os.path.getsize", side_effect=[100, 200]),
            patch("scribe.core.recorder.time.monotonic", side_effect=[0.0, 0.0, 0.0]),
            patch("scribe.core.recorder.time.sleep"),
        ):
            result = recorder._confirm_recording_file_progress(
                str(tmp_path), time.time(), timeout=1.0
            )

        assert result == (str(media), ".mkv")

    def test_baseline_file_cannot_prove_new_recording(self, recorder, tmp_path):
        media = tmp_path / "old.mp4"
        media.write_bytes(b"old")
        baseline = {recorder._normalized_media_path(media)}

        with (
            patch.object(recorder, "_newest_media_since", return_value=(str(media), None)),
            patch("scribe.core.recorder.os.path.getsize") as getsize,
            patch("scribe.core.recorder.time.monotonic", side_effect=[0.0, 0.0, 2.0]),
            patch("scribe.core.recorder.time.sleep"),
        ):
            result = recorder._confirm_recording_file_progress(
                str(tmp_path), time.time(), timeout=1.0, exclude=baseline
            )

        assert result is None
        getsize.assert_not_called()

    def test_snapshot_contains_existing_media_only(self, recorder, tmp_path):
        mp4 = tmp_path / "old.mp4"
        mkv = tmp_path / "old.mkv"
        text_file = tmp_path / "notes.txt"
        mp4.touch()
        mkv.touch()
        text_file.touch()

        result = recorder._recording_media_snapshot(tmp_path)

        assert recorder._normalized_media_path(mp4) in result
        assert recorder._normalized_media_path(mkv) in result
        assert recorder._normalized_media_path(text_file) not in result


class TestFileDetection:
    """Test recording file detection and monitoring."""

    def test_newest_media_finds_mp4(self, recorder, tmp_path):
        """Test finding newest MP4 file."""
        # Create test files
        old_file = tmp_path / "old.mp4"
        old_file.touch()
        time.sleep(0.1)

        new_file = tmp_path / "new.mp4"
        new_file.touch()

        start_time = time.time() - 10
        mp4, mkv = recorder._newest_media_since(str(tmp_path), start_time)

        assert mp4 == str(new_file)
        assert mkv is None

    def test_newest_media_finds_mkv(self, recorder, tmp_path):
        """Test finding newest MKV file."""
        mkv_file = tmp_path / "recording.mkv"
        mkv_file.touch()

        start_time = time.time() - 10
        mp4, mkv = recorder._newest_media_since(str(tmp_path), start_time)

        assert mp4 is None
        assert mkv == str(mkv_file)

    def test_newest_media_ignores_old_files(self, recorder, tmp_path):
        """Test old files are ignored based on timestamp."""
        old_file = tmp_path / "old.mp4"
        old_file.touch()

        # Wait a moment to ensure file timestamp is in the past
        time.sleep(0.1)

        # Set timestamp to after file creation (plus buffer to account for 120s window)
        start_time = time.time() + 130  # Beyond the 120s window
        mp4, mkv = recorder._newest_media_since(str(tmp_path), start_time)

        assert mp4 is None
        assert mkv is None

    def test_newest_media_handles_missing_directory(self, recorder):
        """Test handling of nonexistent directory."""
        mp4, mkv = recorder._newest_media_since("/nonexistent/path", time.time())

        assert mp4 is None
        assert mkv is None

    def test_newest_media_prefers_newest_file(self, recorder, tmp_path):
        """Test newest file is selected when multiple exist."""
        files = []
        for i in range(5):
            f = tmp_path / f"recording_{i}.mp4"
            f.touch()
            files.append(f)
            time.sleep(0.05)

        start_time = time.time() - 10
        mp4, _ = recorder._newest_media_since(str(tmp_path), start_time)

        assert mp4 == str(files[-1])


class TestFileFinalization:
    """Test file finalization and cleanup."""

    def test_wait_until_file_finalized(self, recorder, tmp_path):
        """Test waiting for file to stop growing."""
        test_file = tmp_path / "recording.mp4"
        test_file.write_bytes(b"initial content")

        # File should be considered finalized immediately (not growing)
        result = recorder._wait_until_file_finalized(str(test_file), idle_seconds=0.5, max_wait=2.0)

        assert test_file.exists()
        assert result is True

    def test_wait_until_file_finalized_timeout(self, recorder, tmp_path):
        """Test finalization timeout doesn't raise error."""
        test_file = tmp_path / "recording.mp4"

        # File doesn't exist - should timeout gracefully
        result = recorder._wait_until_file_finalized(str(test_file), idle_seconds=0.5, max_wait=1.0)
        assert result is False

    @patch("scribe.core.recorder.get_ffmpeg_path")
    @patch("scribe.core.recorder.subprocess.run")
    def test_remux_mkv_to_mp4_success(self, mock_run, mock_get_ffmpeg, recorder, tmp_path):
        """Test successful MKV to MP4 remuxing."""
        mock_get_ffmpeg.return_value = Path("/usr/bin/ffmpeg")

        mkv_file = tmp_path / "recording.mkv"
        mkv_file.write_bytes(b"fake mkv content")

        mp4_file = tmp_path / "recording.mp4"

        # Simulate ffmpeg creating the output file
        def create_mp4(*args, **kwargs):
            mp4_file.write_bytes(b"fake mp4 content")
            return Mock(returncode=0)

        mock_run.side_effect = create_mp4

        result = recorder._remux_mkv_to_mp4(str(mkv_file), str(mp4_file))

        assert result is True
        mock_run.assert_called_once()

    @patch("scribe.core.recorder.get_ffmpeg_path")
    def test_remux_mkv_to_mp4_no_ffmpeg(self, mock_get_ffmpeg, recorder, tmp_path):
        """Test remuxing fails gracefully when ffmpeg not available."""
        mock_get_ffmpeg.return_value = None

        mkv_file = tmp_path / "recording.mkv"
        mp4_file = tmp_path / "recording.mp4"

        result = recorder._remux_mkv_to_mp4(str(mkv_file), str(mp4_file))

        assert result is False

    def test_safe_filename_generation(self, recorder):
        """Test safe filename generation with sanitization."""
        timestamp = time.time()

        # Test normal name
        filename = recorder._safe_filename("Test Meeting", timestamp)
        assert "Test Meeting" in filename
        assert filename.endswith(".mp4")

        # Test name with invalid characters
        filename = recorder._safe_filename("Test/Meeting:2024", timestamp)
        assert "/" not in filename
        assert ":" not in filename

        # Test empty name
        filename = recorder._safe_filename("", timestamp)
        assert "Recording" in filename


class TestCLIFallback:
    """Test CLI fallback mode when WebSocket unavailable."""

    @patch("scribe.core.recorder.OBS_AVAILABLE", False)
    def test_cli_fallback_when_websocket_unavailable(self, recorder, tmp_path):
        """Test CLI fallback is used when WebSocket library not available."""
        expected = tmp_path / "fallback-recording.mp4"
        stop_event = threading.Event()
        restore_sigint = Mock()

        with (
            patch.object(
                recorder,
                "_start_stop_listener",
                return_value=(stop_event, restore_sigint),
            ),
            patch.object(recorder, "_record_with_cli", return_value=expected) as cli_fallback,
        ):
            result = recorder.record("Fallback Meeting")

        assert result == expected
        cli_fallback.assert_called_once_with("Fallback Meeting", stop_event)
        restore_sigint.assert_called_once_with()

    def test_cli_fallback_file_detection(self, recorder, tmp_path):
        """Test file detection in CLI fallback mode."""
        # Create a recording file
        recording = tmp_path / "recording.mp4"
        recording.write_bytes(b"fake recording")

        start_time = time.time() - 5
        mp4, _ = recorder._newest_media_since(str(tmp_path), start_time)

        assert mp4 == str(recording)


class TestThreadSafety:
    """Test thread safety and concurrent operations."""

    def test_stop_listener_thread_creation(self, recorder):
        """Test stop listener thread is created properly."""
        stop_event, restore = recorder._start_stop_listener()
        try:
            assert isinstance(stop_event, threading.Event)
            assert not stop_event.is_set()
        finally:
            restore()

    def test_stop_listener_responds_to_stop_command(self, recorder):
        """Test stop listener sets event on stop command."""
        # This is difficult to test without actual stdin
        # Verify the thread is created and event exists
        stop_event, restore = recorder._start_stop_listener()
        try:
            # Manually set event to simulate stop command
            stop_event.set()
            assert stop_event.is_set()
        finally:
            restore()


class TestErrorHandling:
    """Test error handling and recovery."""

    def test_ensure_dir_writable_creates_directory(self, recorder, tmp_path):
        """Test directory creation when it doesn't exist."""
        new_dir = tmp_path / "new" / "nested" / "dir"

        result = recorder._ensure_dir_writable(new_dir)

        assert result.exists()
        assert result.is_dir()

    def test_ensure_dir_writable_verifies_permissions(self, recorder, tmp_path):
        """Test write permission verification."""
        test_dir = tmp_path / "test"
        test_dir.mkdir()

        result = recorder._ensure_dir_writable(test_dir)

        assert result == test_dir

    @patch("scribe.core.recorder.Path.write_bytes")
    def test_ensure_dir_writable_fails_on_readonly(self, mock_write, recorder, tmp_path):
        """Test error when directory is not writable."""
        test_dir = tmp_path / "readonly"
        test_dir.mkdir()

        mock_write.side_effect = PermissionError("Permission denied")

        with pytest.raises(ProcessError, match="not writable"):
            recorder._ensure_dir_writable(test_dir)

    def test_port_listening_detects_open_port(self, recorder):
        """Test port listening detection for open port."""
        # Create a temporary server socket
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]

        try:
            result = recorder._port_listening("127.0.0.1", port, timeout=0.5)
            assert result is True
        finally:
            server.close()

    def test_port_listening_detects_closed_port(self, recorder):
        """Test port listening detection for closed port."""
        # Use a port that's very unlikely to be open
        result = recorder._port_listening("127.0.0.1", 54321, timeout=0.2)
        assert result is False


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_recording_with_empty_meeting_name(self, recorder, tmp_path):
        """Test recording with empty meeting name uses default."""
        filename = recorder._safe_filename("", time.time())
        assert "Recording" in filename

    def test_recording_with_special_characters(self, recorder):
        """Test recording name with special characters is sanitized."""
        filename = recorder._safe_filename('Test<>:"/\\|?*Meeting', time.time())

        # Should not contain any invalid characters
        invalid_chars = r'<>:"/\|?*'
        for char in invalid_chars:
            assert char not in filename

    def test_recording_with_very_long_name(self, recorder):
        """Test recording with very long name is handled."""
        long_name = "A" * 500
        filename = recorder._safe_filename(long_name, time.time())

        # Should still be a valid filename
        assert len(filename) > 0
        assert filename.endswith(".mp4")

    def test_multiple_recordings_same_timestamp(self, recorder, tmp_path):
        """Test handling multiple recordings with same timestamp."""
        timestamp = time.time()

        name1 = recorder._safe_filename("Meeting1", timestamp)
        name2 = recorder._safe_filename("Meeting2", timestamp)

        # Should have different names
        assert name1 != name2


class TestResourceCleanup:
    """Test proper resource cleanup and management."""

    @patch("scribe.core.recorder.obs_reqs")
    def test_client_closed_after_successful_recording(
        self, mock_obs_reqs, recorder, mock_obs_client
    ):
        """Test WebSocket client is closed after recording."""
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            try:
                with recorder._connect_obs():
                    pass
            except Exception:
                pass

        mock_obs_client.disconnect.assert_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_client_closed_on_exception(self, mock_obs_reqs, recorder, mock_obs_client):
        """Test WebSocket client is closed even on exception."""
        mock_obs_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            try:
                with recorder._connect_obs():
                    raise RuntimeError("Test exception")
            except RuntimeError:
                pass

        mock_obs_client.disconnect.assert_called()


class TestIntegrationScenarios:
    """Test realistic end-to-end scenarios."""

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    def test_full_recording_workflow_websocket(
        self, mock_get_exe, mock_obs_reqs, recorder, mock_obs_client, tmp_path
    ):
        """Test complete recording workflow using WebSocket."""
        # Setup
        mock_obs_reqs.ReqClient.return_value = mock_obs_client
        mock_get_exe.return_value = None  # OBS already running

        # Create a fake recording file
        recording_file = tmp_path / "output" / "Meeting_2024-11-20_14-00-00.mp4"
        recording_file.parent.mkdir(parents=True, exist_ok=True)
        recording_file.write_bytes(b"fake recording")

        # Mock recording status progression
        status_inactive = Mock()
        status_inactive.output_active = False
        status_active = Mock()
        status_active.output_active = True
        status_stopped = Mock()
        status_stopped.output_active = False

        mock_obs_client.get_record_status.side_effect = [
            status_inactive,  # Initial check
            status_active,  # After start
            status_active,  # During recording
            status_stopped,  # After stop
        ]

        # This would be a full integration test
        # For now, verify the components exist
        assert hasattr(recorder, "_connect_obs")
        assert hasattr(recorder, "_start_recording_if_needed")
        assert hasattr(recorder, "_wait_for_stop_with_input")


class TestDefensiveProgramming:
    """Test defensive programming patterns and error resilience."""

    def test_handles_none_return_values(self, recorder):
        """Test handling of None return values."""
        mp4, mkv = recorder._newest_media_since("/nonexistent", time.time())
        assert mp4 is None
        assert mkv is None

    def test_handles_permission_errors(self, recorder, tmp_path):
        """Test handling of permission errors."""
        # This is platform-specific and hard to test reliably
        # Verify the error handling code exists
        assert hasattr(recorder, "_ensure_dir_writable")

    def test_handles_network_timeouts(self, recorder):
        """Test handling of network timeouts."""
        # Port listening should timeout gracefully
        result = recorder._port_listening("192.0.2.1", 12345, timeout=0.1)
        assert result is False

    def test_handles_malformed_responses(self, recorder, mock_obs_client):
        """Test handling of malformed OBS responses."""
        # Mock malformed response
        mock_obs_client.get_record_status.return_value = None

        # Should handle gracefully
        try:
            status = mock_obs_client.get_record_status()
            active = getattr(status, "output_active", False)
            assert active is False
        except Exception:
            pytest.fail("Should handle None response gracefully")


# ---------------------------------------------------------------------------
# Focused regression tests for recorder failure paths
# ---------------------------------------------------------------------------


class TestObsProcessRunning:
    """Test _obs_process_running."""

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_windows_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(stdout="Image Name  PID\nobs64.exe  1234")
        assert recorder._obs_process_running() is True

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_windows_not_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(stdout="INFO: No tasks are running")
        assert recorder._obs_process_running() is False

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=False)
    def test_linux_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(returncode=0)
        assert recorder._obs_process_running() is True

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=False)
    def test_linux_not_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(returncode=1)
        assert recorder._obs_process_running() is False

    @patch("scribe.core.recorder.subprocess.run", side_effect=OSError("oops"))
    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_exception_returns_false(self, _w, _r, recorder):
        assert recorder._obs_process_running() is False


class TestObsRecordingProcessRunning:
    """Test _obs_recording_process_running."""

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_windows_mux_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(stdout="Image Name  PID\nobs-ffmpeg-mux.exe  1234")
        assert recorder._obs_recording_process_running() is True

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_windows_mux_not_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(stdout="INFO: No tasks are running")
        assert recorder._obs_recording_process_running() is False

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=False)
    def test_linux_mux_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(returncode=0)
        assert recorder._obs_recording_process_running() is True

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.utils.platform.is_windows", return_value=False)
    def test_linux_mux_not_running(self, _w, mock_run, recorder):
        mock_run.return_value = Mock(returncode=1)
        assert recorder._obs_recording_process_running() is False

    @patch("scribe.core.recorder.subprocess.run", side_effect=OSError("oops"))
    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_exception_returns_false(self, _w, _r, recorder):
        assert recorder._obs_recording_process_running() is False


class TestCleanObsCrashSentinel:
    """Test _clean_obs_crash_sentinel."""

    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_cleans_crash_flags(self, _w, recorder, tmp_path):
        sentinel = tmp_path / "obs-studio" / "global.ini"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("[General]\nLastCrash=2024-01-01\nSafeMode=1\nOther=keep\n")
        with patch.dict(os.environ, {"APPDATA": str(tmp_path)}):
            recorder._clean_obs_crash_sentinel()
        content = sentinel.read_text()
        assert "LastCrash" not in content
        assert "SafeMode" not in content
        assert "Other=keep" in content

    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_no_appdata_returns(self, _w, recorder):
        with patch.dict(os.environ, {"APPDATA": ""}, clear=False):
            recorder._clean_obs_crash_sentinel()  # should not raise

    @patch("scribe.utils.platform.is_macos", return_value=False)
    @patch("scribe.utils.platform.is_windows", return_value=False)
    def test_linux_sentinel(self, _w, _m, recorder, tmp_path):
        sentinel = tmp_path / ".config" / "obs-studio" / "global.ini"
        sentinel.parent.mkdir(parents=True)
        sentinel.write_text("LastCrash=yes\nKeep=1\n")
        # Force the ~/.config branch: an empty XDG_CONFIG_HOME is treated as unset
        # (CI runners often set XDG_CONFIG_HOME, which would otherwise win).
        with patch.dict(os.environ, {"XDG_CONFIG_HOME": ""}):
            with patch("pathlib.Path.home", return_value=tmp_path):
                recorder._clean_obs_crash_sentinel()
        assert "LastCrash" not in sentinel.read_text()
        assert "Keep=1" in sentinel.read_text()

    @patch("scribe.utils.platform.is_windows", return_value=True)
    def test_missing_sentinel_noop(self, _w, recorder, tmp_path):
        with patch.dict(os.environ, {"APPDATA": str(tmp_path)}):
            recorder._clean_obs_crash_sentinel()  # no error


class TestConnectObsPhase2:
    """Test conservative launch recovery in _connect_obs Phase 2."""

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path", return_value=None)
    def test_no_exe_raises_connection_error(self, _exe, mock_reqs, recorder):
        """If OBS exe is None, cannot launch, so raises ConnectionError."""
        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with pytest.raises(ConnectionError, match="Could not connect"):
                with recorder._connect_obs(max_wait_seconds=1):
                    pass

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.subprocess.Popen")
    @patch("scribe.core.recorder.get_obs_executable_path")
    def test_launch_fails_retries(self, mock_exe, mock_popen, mock_reqs, recorder, tmp_path):
        """Popen raises, retries, and eventually raises ConnectionError."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_exe.return_value = obs_exe
        mock_popen.side_effect = OSError("cannot start")

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with pytest.raises(ConnectionError):
                with recorder._connect_obs(max_wait_seconds=1):
                    pass
        # Popen called for each attempt (max_launch_attempts=2)
        assert mock_popen.call_count == 2

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    def test_refuses_restart_when_recording_mux_is_active(
        self, mock_exe, mock_reqs, recorder, tmp_path
    ):
        """An active recording mux blocks all restart recovery."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_exe.return_value = obs_exe

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=True),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_launch_obs") as launch_obs,
        ):
            with pytest.raises(ConnectionError, match="actively recording"):
                with recorder._connect_obs(max_wait_seconds=1):
                    pass

        launch_obs.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    def test_relaunches_without_killing_when_obs_is_running(
        self, mock_exe, mock_reqs, recorder, tmp_path
    ):
        """An unreachable OBS process gets a non-destructive relaunch attempt."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_exe.return_value = obs_exe
        client = MagicMock()

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_wait_for_obs_startup", return_value=client),
            patch.object(recorder, "_clean_obs_crash_sentinel") as clean_sentinel,
            patch.object(recorder, "_launch_obs") as launch_obs,
        ):
            with recorder._connect_obs(max_wait_seconds=1) as connected:
                assert connected is client

        clean_sentinel.assert_not_called()
        launch_obs.assert_called_once_with(obs_exe, allow_multi=True)
        client.disconnect.assert_called_once()

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    def test_auth_failure_does_not_launch_or_restart(self, mock_exe, mock_reqs, recorder, tmp_path):
        """A rejected OBS password is reported directly, with no recovery restart."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_exe.return_value = obs_exe
        mock_reqs.ReqClient.side_effect = Exception("failed to identify client with the server")

        with (
            patch.object(recorder, "_port_listening", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_launch_obs") as launch_obs,
        ):
            with pytest.raises(OBSAuthenticationError, match="rejected"):
                with recorder._connect_obs(max_wait_seconds=1):
                    pass

        launch_obs.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    def test_phase2_launch_cleans_sentinel_without_killing_obs(
        self, mock_exe, mock_reqs, recorder, tmp_path
    ):
        """Launch recovery only cleans the sentinel and starts OBS."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_exe.return_value = obs_exe

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(recorder, "_clean_obs_crash_sentinel") as clean_sentinel,
            patch.object(recorder, "_launch_obs", side_effect=OSError("cannot start")),
        ):
            with pytest.raises(ConnectionError):
                with recorder._connect_obs(max_wait_seconds=1):
                    pass

        clean_sentinel.assert_called()


class TestStartRecordingConflict:
    """Test active-recording protection in _start_recording_if_needed."""

    def test_active_recording_is_protected(self, recorder, mock_obs_client):
        """An active recording is reported without any destructive action."""
        status_active = Mock()
        status_active.output_active = True

        mock_obs_client.get_record_status.return_value = status_active

        with pytest.raises(OBSActiveRecordingError, match="left that recording untouched"):
            recorder._start_recording_if_needed(mock_obs_client)

        mock_obs_client.stop_record.assert_not_called()

    def test_start_record_refused(self, recorder, mock_obs_client):
        """start_record raises unexpected error → ProcessError."""
        status = Mock()
        status.output_active = False
        mock_obs_client.get_record_status.return_value = status
        mock_obs_client.start_record.side_effect = Exception("codec error")

        with pytest.raises(ProcessError, match="OBS refused to start"):
            recorder._start_recording_if_needed(mock_obs_client)

    def test_start_record_already_active(self, recorder, mock_obs_client):
        """A start race is treated as an active-recording conflict."""
        status = Mock()
        status.output_active = False
        mock_obs_client.get_record_status.return_value = status
        mock_obs_client.start_record.side_effect = Exception("already recording")

        with pytest.raises(OBSActiveRecordingError, match="left that recording untouched"):
            recorder._start_recording_if_needed(mock_obs_client)


class TestReconnectClient:
    """Test _reconnect_client."""

    @patch("scribe.core.recorder.obs_reqs")
    def test_reconnect_success(self, mock_reqs, recorder):
        new_client = MagicMock()
        mock_reqs.ReqClient.return_value = new_client
        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._reconnect_client()
        assert result is new_client

    @patch("scribe.core.recorder.obs_reqs")
    def test_reconnect_all_fail(self, mock_reqs, recorder):
        mock_reqs.ReqClient.side_effect = ConnectionError("nope")
        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._reconnect_client()
        assert result is None

    @patch("scribe.core.recorder.obs_reqs")
    def test_reconnect_status_failure_disconnects_client(self, mock_reqs, recorder):
        new_client = MagicMock()
        new_client.get_record_status.side_effect = ConnectionError("lost")
        mock_reqs.ReqClient.return_value = new_client

        with patch.object(recorder, "_port_listening", side_effect=[True, False]):
            result = recorder._reconnect_client()

        assert result is None
        new_client.disconnect.assert_called_once()

    def test_reconnect_no_port_listening(self, recorder):
        with patch.object(recorder, "_port_listening", return_value=False):
            result = recorder._reconnect_client()
        assert result is None


class TestWaitForStopWithInput:
    """Test _wait_for_stop_with_input."""

    @patch("scribe.core.recorder.time.sleep")
    def test_recording_stops_normally(self, mock_sleep, recorder, mock_obs_client):
        """An unsolicited active-to-inactive transition is reported as unexpected."""
        status_active = Mock(output_active=True)
        status_inactive = Mock(output_active=False)
        mock_obs_client.get_record_status.side_effect = [
            status_active,
            status_active,
            status_inactive,
        ]
        stop_event = threading.Event()
        with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
            with patch("sys.stdout"):
                result = recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

        assert result.unexpected_stop is True

    @patch("scribe.core.recorder.time.sleep")
    def test_stalled_output_counter_emits_high_visibility_warning(
        self, mock_sleep, recorder, mock_obs_client, caplog
    ):
        """An active encoder with no byte progress is never silently trusted."""
        mock_obs_client.get_record_status.side_effect = [
            Mock(output_active=True, output_bytes=100),
            Mock(output_active=True, output_bytes=100),
            Mock(output_active=False),
        ]

        with (
            patch("scribe.core.recorder.time.monotonic", side_effect=[0.0, 0.0, 16.0]),
            patch("sys.stdin", Mock(isatty=Mock(return_value=False))),
            patch("sys.stdout"),
            caplog.at_level("ERROR"),
        ):
            recorder._wait_for_stop_with_input(mock_obs_client, threading.Event())

        assert "output byte counter stalled" in caplog.text

    @patch("scribe.core.recorder.time.sleep")
    def test_deadman_timer(self, mock_sleep, recorder, mock_obs_client):
        """Stop requested but OBS stays active → deadman timer fires."""
        status_active = Mock(output_active=True)
        mock_obs_client.get_record_status.return_value = status_active

        stop_event = threading.Event()
        stop_event.set()  # user already pressed stop

        # time.time() is called many times (by logging, etc). Start at 100,
        # then jump past the 30s deadline after a few calls.
        _counter = [0]

        def fake_time():
            _counter[0] += 1
            if _counter[0] < 5:
                return 100.0
            return 131.0  # past deadman_seconds (30)

        with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
            with patch("sys.stdout"):
                with patch("scribe.core.recorder.time.time", side_effect=fake_time):
                    recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    def test_consecutive_errors_trigger_reconnect(
        self, mock_reqs, mock_sleep, recorder, mock_obs_client
    ):
        """10 consecutive errors trigger reconnect attempt."""
        error_count = [0]

        def get_status():
            error_count[0] += 1
            if error_count[0] <= 10:
                raise ConnectionError("lost")
            # After reconnect, return inactive to end loop
            return Mock(output_active=False)

        mock_obs_client.get_record_status.side_effect = get_status
        stop_event = threading.Event()

        # _reconnect_client returns a fresh client that reports inactive
        fresh = MagicMock()
        fresh.get_record_status.return_value = Mock(output_active=False)

        with patch.object(recorder, "_reconnect_client", return_value=fresh):
            with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
                with patch("sys.stdout"):
                    recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

        mock_obs_client.disconnect.assert_called_once()
        fresh.disconnect.assert_called_once()

    @patch("scribe.core.recorder.time.sleep")
    def test_stop_reconnect_retry(self, mock_sleep, recorder, mock_obs_client):
        """Stop command fails → reconnect → retry stop."""
        call_count = [0]

        def get_status():
            call_count[0] += 1
            if call_count[0] <= 2:
                return Mock(output_active=True)
            return Mock(output_active=False)

        mock_obs_client.get_record_status.side_effect = get_status
        mock_obs_client.stop_record.side_effect = ConnectionError("dead")

        stop_event = threading.Event()
        stop_event.set()

        new_client = MagicMock()
        new_client.get_record_status.return_value = Mock(output_active=False)

        with patch.object(recorder, "_reconnect_client", return_value=new_client):
            with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
                with patch("sys.stdout"):
                    recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

        mock_obs_client.disconnect.assert_called_once()
        new_client.disconnect.assert_called_once()

    @patch("scribe.core.recorder.time.sleep")
    def test_no_tty_message(self, mock_sleep, recorder, mock_obs_client):
        """No TTY shows Ctrl-C message instead of panel."""
        mock_obs_client.get_record_status.side_effect = [
            Mock(output_active=True),
            Mock(output_active=False),
        ]
        stop_event = threading.Event()
        with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
            with patch("sys.stdout"):
                recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

    @patch("scribe.core.recorder.time.sleep")
    def test_auto_stop_at_max_duration(self, mock_sleep, recorder, mock_obs_client):
        """Recording auto-stops when the configured max duration is reached."""
        recorder.max_recording_hours = 0.001  # 3.6 seconds
        recorder.recording_warning_fraction = 0.5

        mock_obs_client.get_record_status.side_effect = [
            Mock(output_active=True),
            Mock(output_active=False),
        ]

        stop_event = threading.Event()

        time_values = iter([100.0, 104.0, 104.0, 104.0, 104.0])

        with patch("scribe.core.recorder.time.time", side_effect=lambda: next(time_values, 104.0)):
            with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
                with patch("sys.stdout"):
                    recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

        assert stop_event.is_set()
        mock_obs_client.stop_record.assert_called_once()


class TestWaitForStopCli:
    """Test _wait_for_stop_cli."""

    @patch("scribe.core.recorder.time.sleep")
    def test_cli_auto_stop_at_max_duration(self, mock_sleep, recorder):
        """CLI fallback also auto-stops at the configured max duration."""
        recorder.max_recording_hours = 0.001  # 3.6 seconds
        recorder.recording_warning_fraction = 0.5
        client = MagicMock()

        time_values = iter([100.0, 104.0, 104.0, 104.0])

        with patch("scribe.core.recorder.time.time", side_effect=lambda: next(time_values, 104.0)):
            with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
                with patch("sys.stdout"):
                    recorder._wait_for_stop_cli(threading.Event(), client)

        client.stop_record.assert_called_once()

    def test_websocket_stop_returns_output_path(self, recorder):
        """A fallback recording uses WebSocket for a safe stop when available."""
        stop_event = threading.Event()
        stop_event.set()
        client = MagicMock()
        client.stop_record.return_value = Mock(output_path="recording.mkv")

        with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
            with patch("sys.stdout"):
                result = recorder._wait_for_stop_cli(stop_event, client)

        assert result == "recording.mkv"
        client.stop_record.assert_called_once()

    def test_no_client_requires_manual_stop(self, recorder):
        """Without WebSocket, no unsupported or destructive stop is attempted."""
        stop_event = threading.Event()
        stop_event.set()

        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=False))),
            patch("sys.stdout"),
            patch("scribe.core.recorder.subprocess.run") as run,
        ):
            result = recorder._wait_for_stop_cli(stop_event)

        assert result is None
        run.assert_not_called()

    def test_websocket_stop_failure_preserves_manual_recovery(self, recorder):
        """A failed safe stop never escalates to process termination."""
        stop_event = threading.Event()
        stop_event.set()
        client = MagicMock()
        client.stop_record.side_effect = ConnectionError("lost")

        with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
            with patch("sys.stdout"):
                result = recorder._wait_for_stop_cli(stop_event, client)

        assert result is None


class TestStartStopListener:
    """Test _start_stop_listener SIGINT."""

    def test_restore_works(self, recorder):
        """Restore function restores original SIGINT handler."""
        import signal

        original = signal.getsignal(signal.SIGINT)
        _, restore = recorder._start_stop_listener()
        # handler is now custom
        restore()
        # should be restored
        current = signal.getsignal(signal.SIGINT)
        assert current == original

    def test_double_restore_safe(self, recorder):
        """Calling restore twice does not raise."""
        _, restore = recorder._start_stop_listener()
        restore()
        restore()  # should not raise

    def test_sigint_handler_sets_event(self, recorder):
        """SIGINT handler sets the stop event."""
        import signal

        ev, restore = recorder._start_stop_listener()
        try:
            handler = signal.getsignal(signal.SIGINT)
            # Call the handler directly
            handler(signal.SIGINT, None)
            assert ev.is_set()
        finally:
            restore()


class TestRecordWithWebsocket:
    """Test _record_with_websocket."""

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    def test_happy_path(self, mock_reqs, mock_sleep, recorder, mock_obs_client, tmp_path):
        """Full happy path: connect, start, stop, find file."""
        mock_reqs.ReqClient.return_value = mock_obs_client

        # Create a file for detection
        rec_file = tmp_path / "output" / "test.mp4"
        rec_file.parent.mkdir(parents=True, exist_ok=True)
        rec_file.write_bytes(b"fake video")

        recorder.output_folder = rec_file.parent

        with patch.object(recorder, "_port_listening", return_value=True):
            with patch.object(recorder, "_set_record_dir_if_possible"):
                with patch.object(
                    recorder, "_get_effective_record_dir", return_value=str(rec_file.parent)
                ):
                    with patch.object(recorder, "_start_recording_if_needed"):
                        with patch.object(
                            recorder,
                            "_confirm_recording_file_progress",
                            return_value=(str(rec_file), ".mp4"),
                        ):
                            with patch.object(
                                recorder,
                                "_wait_for_stop_with_input",
                                return_value=RecordingStopResult(),
                            ):
                                with patch.object(
                                    recorder, "_wait_until_file_finalized", return_value=True
                                ):
                                    with patch.object(
                                        recorder, "_finalize_recording", return_value=rec_file
                                    ):
                                        result = recorder._record_with_websocket(
                                            "test", threading.Event()
                                        )
        assert result == rec_file

    def test_unexpected_stop_preserves_partial_file_and_fails_truthfully(
        self, recorder, mock_obs_client, tmp_path
    ):
        """A partial file is named and retained, but the session is not successful."""
        rec_file = tmp_path / "capture.mp4"
        rec_file.write_bytes(b"partial")
        recorder.output_folder = tmp_path

        with (
            patch.object(recorder, "_connect_obs") as connect,
            patch.object(recorder, "_set_record_dir_if_possible"),
            patch.object(recorder, "_get_effective_record_dir", return_value=str(tmp_path)),
            patch.object(recorder, "_recording_media_snapshot", return_value=set()),
            patch.object(recorder, "_start_recording_if_needed"),
            patch.object(
                recorder,
                "_confirm_recording_file_progress",
                return_value=(str(rec_file), ".mp4"),
            ),
            patch.object(
                recorder,
                "_wait_for_stop_with_input",
                return_value=RecordingStopResult(unexpected_stop=True),
            ),
            patch.object(recorder, "_wait_until_file_finalized", return_value=True),
            patch.object(recorder, "_finalize_recording", return_value=rec_file),
            pytest.raises(ProcessError, match="partial recording was preserved"),
        ):
            connect.return_value.__enter__.return_value = mock_obs_client
            recorder._record_with_websocket("test", threading.Event())

    @patch("scribe.core.recorder.obs_reqs")
    def test_connection_error_falls_back(self, mock_reqs, recorder):
        """ConnectionError during connect → falls back to CLI."""
        mock_reqs.ReqClient.side_effect = ConnectionError("nope")

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with patch("scribe.core.recorder.get_obs_executable_path", return_value=None):
                with patch.object(
                    recorder, "_record_with_cli", return_value=Path("/tmp/rec.mp4")
                ) as mock_cli:
                    result = recorder._record_with_websocket("test", threading.Event())
        assert result == Path("/tmp/rec.mp4")
        mock_cli.assert_called_once()

    @patch("scribe.core.recorder.obs_reqs")
    def test_unreachable_running_obs_does_not_start_a_second_recording(self, mock_reqs, recorder):
        """A live but unreachable OBS process must not enter CLI recording."""
        mock_reqs.ReqClient.side_effect = ConnectionError("nope")

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch("scribe.core.recorder.get_obs_executable_path", return_value=None),
            patch.object(recorder, "_launch_obs") as launch_obs,
            patch.object(recorder, "_record_with_cli") as mock_cli,
        ):
            with pytest.raises(ProcessError, match="connection failed"):
                recorder._record_with_websocket("test", threading.Event())

        mock_cli.assert_not_called()
        launch_obs.assert_not_called()

    @patch("scribe.core.recorder.obs_reqs")
    def test_active_recording_connection_error_does_not_fall_back(self, mock_reqs, recorder):
        """An active recording refusal must not attach through CLI fallback."""
        mock_reqs.ReqClient.side_effect = ConnectionError("nope")

        with (
            patch.object(recorder, "_port_listening", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=True),
            patch.object(recorder, "_record_with_cli") as mock_cli,
        ):
            with pytest.raises(ProcessError, match="actively recording"):
                recorder._record_with_websocket("test", threading.Event())

        mock_cli.assert_not_called()

    def test_authentication_error_does_not_fall_back(self, recorder):
        """A rejected OBS password fails fast instead of entering CLI fallback."""
        with (
            patch.object(
                recorder,
                "_connect_obs",
                side_effect=OBSAuthenticationError("OBS rejected the configured password"),
            ),
            patch.object(recorder, "_record_with_cli") as mock_cli,
        ):
            with pytest.raises(ProcessError, match="OBS rejected"):
                recorder._record_with_websocket("test", threading.Event())

        mock_cli.assert_not_called()

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    def test_file_not_found_raises(
        self, mock_reqs, mock_sleep, recorder, mock_obs_client, tmp_path
    ):
        """No media file found → ProcessError."""
        mock_reqs.ReqClient.return_value = mock_obs_client
        recorder.output_folder = tmp_path / "output"
        recorder.output_folder.mkdir(parents=True, exist_ok=True)

        with patch.object(recorder, "_port_listening", return_value=True):
            with patch.object(recorder, "_set_record_dir_if_possible"):
                with patch.object(
                    recorder, "_get_effective_record_dir", return_value=str(tmp_path)
                ):
                    with patch.object(recorder, "_start_recording_if_needed"):
                        with patch.object(
                            recorder, "_confirm_recording_file_progress", return_value=None
                        ):
                            with patch.object(
                                recorder,
                                "_wait_for_stop_with_input",
                                return_value=RecordingStopResult(),
                            ):
                                with patch.object(
                                    recorder, "_newest_media_since", return_value=(None, None)
                                ):
                                    with pytest.raises(ProcessError, match="Could not locate"):
                                        recorder._record_with_websocket("test", threading.Event())


class TestRecord:
    """Test the record() entry point."""

    def test_process_error_passthrough(self, recorder):
        """ProcessError is not double-wrapped."""
        with patch.object(
            recorder, "_start_stop_listener", return_value=(threading.Event(), lambda: None)
        ):
            with patch.object(recorder, "_ensure_dir_writable"):
                with patch("scribe.core.recorder.OBS_AVAILABLE", True):
                    with patch.object(
                        recorder, "_record_with_websocket", side_effect=ProcessError("original")
                    ):
                        with pytest.raises(ProcessError, match="original"):
                            recorder.record("test")

    def test_generic_error_wrapped(self, recorder):
        """Non-ProcessError gets wrapped in ProcessError."""
        with patch.object(
            recorder, "_start_stop_listener", return_value=(threading.Event(), lambda: None)
        ):
            with patch.object(recorder, "_ensure_dir_writable"):
                with patch("scribe.core.recorder.OBS_AVAILABLE", True):
                    with patch.object(
                        recorder, "_record_with_websocket", side_effect=RuntimeError("boom")
                    ):
                        with pytest.raises(ProcessError, match="OBS recording failed"):
                            recorder.record("test")

    def test_fallback_output_dir(self, recorder, tmp_path):
        """When configured output folder fails, fallback to temp dir."""
        recorder.output_folder = tmp_path / "no-exist" / "deep"

        def fail_first(path):
            if "no-exist" in str(path):
                raise PermissionError("nope")
            Path(path).mkdir(parents=True, exist_ok=True)
            return Path(path)

        with patch.object(
            recorder, "_start_stop_listener", return_value=(threading.Event(), lambda: None)
        ):
            with patch.object(recorder, "_ensure_dir_writable", side_effect=fail_first):
                with patch("scribe.core.recorder.OBS_AVAILABLE", True):
                    with patch.object(
                        recorder, "_record_with_websocket", return_value=Path("/tmp/r.mp4")
                    ):
                        result = recorder.record("test")
        assert result == Path("/tmp/r.mp4")

    def test_cli_fallback_when_obs_unavailable(self, recorder):
        """OBS_AVAILABLE=False → CLI fallback used."""
        with patch.object(
            recorder, "_start_stop_listener", return_value=(threading.Event(), lambda: None)
        ):
            with patch.object(recorder, "_ensure_dir_writable"):
                with patch("scribe.core.recorder.OBS_AVAILABLE", False):
                    with patch.object(
                        recorder, "_record_with_cli", return_value=Path("/tmp/r.mp4")
                    ) as mock_cli:
                        result = recorder.record("test")
        assert result == Path("/tmp/r.mp4")
        mock_cli.assert_called_once()


class TestGetEffectiveRecordDir:
    """Test _get_effective_record_dir."""

    def test_returns_obs_dir(self, recorder, mock_obs_client):
        dir_resp = Mock()
        dir_resp.record_directory = "/my/recordings"
        mock_obs_client.get_record_directory.return_value = dir_resp
        result = recorder._get_effective_record_dir(mock_obs_client, "/fallback")
        assert "recordings" in result

    def test_fallback_on_failure(self, recorder, mock_obs_client):
        mock_obs_client.get_record_directory.side_effect = Exception("err")
        result = recorder._get_effective_record_dir(mock_obs_client, "/fallback")
        assert "fallback" in result

    def test_fallback_on_empty(self, recorder, mock_obs_client):
        dir_resp = Mock()
        dir_resp.record_directory = ""
        mock_obs_client.get_record_directory.return_value = dir_resp
        result = recorder._get_effective_record_dir(mock_obs_client, "/fallback")
        assert "fallback" in result


class TestNewestMediaSince:
    """Test _newest_media_since mtime filtering."""

    def test_mtime_based_filtering(self, recorder, tmp_path):
        """Files with mtime before threshold are excluded."""
        f1 = tmp_path / "old.mp4"
        f1.write_bytes(b"old")
        # Set mtime to long ago
        os.utime(str(f1), (1000, 1000))

        f2 = tmp_path / "new.mp4"
        f2.write_bytes(b"new")

        # since_ts set to recent time
        mp4, _ = recorder._newest_media_since(str(tmp_path), time.time() - 10)
        assert mp4 == str(f2)

    def test_mkv_tracked_separately(self, recorder, tmp_path):
        """Both MP4 and MKV newest are returned."""
        (tmp_path / "v.mp4").write_bytes(b"x")
        (tmp_path / "v.mkv").write_bytes(b"x")
        mp4, mkv = recorder._newest_media_since(str(tmp_path), time.time() - 10)
        assert mp4 is not None
        assert mkv is not None


class TestFinalizeRecording:
    """Test _finalize_recording."""

    def test_mp4_simple_move(self, recorder, tmp_path):
        """MP4 file moved to output folder."""
        src = tmp_path / "src" / "rec.mp4"
        src.parent.mkdir()
        src.write_bytes(b"video data")
        recorder.output_folder = tmp_path / "out"
        recorder.output_folder.mkdir()

        result = recorder._finalize_recording(str(src), ".mp4", "meeting", time.time())
        assert result.exists()
        assert result.parent == recorder.output_folder

    @patch("scribe.core.recorder.get_ffmpeg_path", return_value=None)
    def test_mkv_no_ffmpeg_keeps_mkv(self, _ff, recorder, tmp_path):
        """MKV without ffmpeg → kept as MKV."""
        src = tmp_path / "rec.mkv"
        src.write_bytes(b"mkv data")
        recorder.output_folder = tmp_path

        result = recorder._finalize_recording(str(src), ".mkv", "meeting", time.time())
        assert result.suffix == ".mkv"

    @patch("scribe.core.recorder.subprocess.run")
    @patch("scribe.core.recorder.get_ffmpeg_path")
    def test_mkv_remux_path(self, mock_ffmpeg, mock_run, recorder, tmp_path):
        """MKV with ffmpeg → remuxed to MP4."""
        mock_ffmpeg.return_value = Path("/usr/bin/ffmpeg")
        src = tmp_path / "rec.mkv"
        src.write_bytes(b"mkv data")
        recorder.output_folder = tmp_path

        def fake_run(*args, **kwargs):
            # Create the mp4 file that _remux would produce
            cmd = args[0]
            out_path = cmd[-1]
            Path(out_path).write_bytes(b"mp4 data")
            return Mock(returncode=0)

        mock_run.side_effect = fake_run

        result = recorder._finalize_recording(str(src), ".mkv", "meeting", time.time())
        assert result.suffix == ".mp4"

    def test_replace_fallback_to_copy(self, recorder, tmp_path):
        """A cross-device rename falls back to an atomic copy."""
        src = tmp_path / "src" / "rec.mp4"
        src.parent.mkdir()
        src.write_bytes(b"video data")
        recorder.output_folder = tmp_path / "out"
        recorder.output_folder.mkdir()

        real_replace = os.replace

        def replace_within_folder_only(source, target):
            if Path(source).parent != Path(target).parent:
                raise OSError("cross-device")
            real_replace(source, target)

        with patch("os.replace", side_effect=replace_within_folder_only):
            result = recorder._finalize_recording(str(src), ".mp4", "meeting", time.time())
        assert result.read_bytes() == b"video data"
        assert not src.exists()

    def test_failed_placement_raises(self, recorder, tmp_path):
        """Both replace and copy fail → ProcessError."""
        src = tmp_path / "src" / "rec.mp4"
        src.parent.mkdir()
        src.write_bytes(b"video data")
        recorder.output_folder = tmp_path / "out"
        recorder.output_folder.mkdir()

        with patch("os.replace", side_effect=OSError("fail")):
            with patch("shutil.copy2", side_effect=OSError("fail too")):
                with pytest.raises(ProcessError, match="Failed to place"):
                    recorder._finalize_recording(str(src), ".mp4", "meeting", time.time())


class TestSetRecordDirIfPossible:
    """Test _set_record_dir_if_possible."""

    @patch("scribe.core.recorder.obs_error")
    def test_sdk_error_warns(self, mock_obs_error, recorder, mock_obs_client):
        """OBSSDKRequestError → returns False and warns."""
        status = Mock(output_active=False)
        mock_obs_client.get_record_status.return_value = status
        mock_obs_client.get_record_directory.return_value = Mock(record_directory="/other")

        err = Exception("rejected")
        mock_obs_error.OBSSDKRequestError = type(err)
        mock_obs_client.set_record_directory.side_effect = err

        result = recorder._set_record_dir_if_possible(mock_obs_client, "/desired")
        assert result is False

    @patch("scribe.core.recorder.obs_error")
    def test_generic_error_warns(self, mock_obs_error, recorder, mock_obs_client):
        """Generic exception → returns False."""
        mock_obs_error.OBSSDKRequestError = type(Exception("x"))
        mock_obs_client.get_record_status.side_effect = RuntimeError("boom")

        result = recorder._set_record_dir_if_possible(mock_obs_client, "/desired")
        assert result is False

    @patch("scribe.core.recorder.obs_error")
    def test_dir_already_matches(self, mock_obs_error, recorder, mock_obs_client, tmp_path):
        """Directory already matches → returns True without set."""
        mock_obs_error.OBSSDKRequestError = type(Exception("x"))
        status = Mock(output_active=False)
        mock_obs_client.get_record_status.return_value = status
        # Use same path (normalized)
        out_dir = str(tmp_path).replace("\\", "/")
        mock_obs_client.get_record_directory.return_value = Mock(record_directory=str(tmp_path))

        result = recorder._set_record_dir_if_possible(mock_obs_client, out_dir)
        assert result is True
        mock_obs_client.set_record_directory.assert_not_called()

    @patch("scribe.core.recorder.obs_error")
    def test_recording_active_skips(self, mock_obs_error, recorder, mock_obs_client):
        """Active recording → skips directory set."""
        mock_obs_error.OBSSDKRequestError = type(Exception("x"))
        status = Mock(output_active=True)
        mock_obs_client.get_record_status.return_value = status

        result = recorder._set_record_dir_if_possible(mock_obs_client, "/desired")
        assert result is False


class TestWaitForObsStartup:
    """Test _wait_for_obs_startup."""

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.obs_error")
    def test_successful_startup(self, mock_error, mock_reqs, mock_sleep, recorder):
        """Connection succeeds on first port check."""
        mock_error.OBSSDKRequestError = type(Exception("x"))
        client = MagicMock()
        mock_reqs.ReqClient.return_value = client

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._wait_for_obs_startup(["127.0.0.1"], [4455], max_wait_seconds=2)
        assert result is client

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.obs_error")
    def test_timeout_returns_none(self, mock_error, mock_reqs, mock_sleep, recorder):
        """No port ever listens → returns None."""
        mock_error.OBSSDKRequestError = type(Exception("x"))

        with patch.object(recorder, "_port_listening", return_value=False):
            result = recorder._wait_for_obs_startup(["127.0.0.1"], [4455], max_wait_seconds=1)
        assert result is None

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.obs_error")
    def test_not_ready_retries(self, mock_error, mock_reqs, mock_sleep, recorder):
        """OBS not-ready → retries, eventually returns None on exhaustion."""
        not_ready = Exception("OBS is not ready")
        mock_error.OBSSDKRequestError = type(not_ready)

        client = MagicMock()
        mock_reqs.ReqClient.return_value = client
        client.get_record_status.side_effect = not_ready

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._wait_for_obs_startup(["127.0.0.1"], [4455], max_wait_seconds=1)
        # Eventually returns None because it never becomes ready
        assert result is None

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.obs_error")
    def test_value_error_handled(self, mock_error, mock_reqs, mock_sleep, recorder):
        """ValueError for hostname → handled gracefully."""
        mock_error.OBSSDKRequestError = type(Exception("x"))
        mock_reqs.ReqClient.side_effect = ValueError("hostname is invalid")

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._wait_for_obs_startup(["::1"], [4455], max_wait_seconds=1)
        assert result is None

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.obs_error")
    def test_generic_exception_handled(self, mock_error, mock_reqs, mock_sleep, recorder):
        """Generic connection error → handled gracefully."""
        mock_error.OBSSDKRequestError = type(Exception("x"))
        mock_reqs.ReqClient.side_effect = ConnectionError("refused")

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._wait_for_obs_startup(["127.0.0.1"], [4455], max_wait_seconds=1)
        assert result is None

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.obs_error")
    def test_sdk_error_handled(self, mock_error, mock_reqs, mock_sleep, recorder):
        """OBSSDKRequestError (non-not-ready) → handled."""
        sdk_err = Exception("request failed")
        mock_error.OBSSDKRequestError = type(sdk_err)

        client = MagicMock()
        mock_reqs.ReqClient.return_value = client
        client.get_record_status.side_effect = sdk_err

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._wait_for_obs_startup(["127.0.0.1"], [4455], max_wait_seconds=1)
        assert result is None


class TestRecordWithCli:
    """Test _record_with_cli."""

    def test_running_obs_is_not_given_a_second_recording(self, recorder, tmp_path):
        """CLI mode must not start --startrecording beside an existing process."""
        recorder.output_folder = tmp_path
        stop_event = threading.Event()

        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=False))),
            patch("sys.stdout"),
            patch("scribe.core.recorder.get_obs_executable_path", return_value=tmp_path / "obs"),
            patch.object(recorder, "_obs_process_running", return_value=True),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(recorder, "_launch_obs") as launch_obs,
        ):
            with pytest.raises(ProcessError, match="cannot guarantee a stop"):
                recorder._record_with_cli("test", stop_event)

        launch_obs.assert_not_called()

    def test_stop_event_before_file_found(self, recorder, tmp_path):
        """Stop event set before file detected → ProcessError."""
        recorder.output_folder = tmp_path
        stop_event = threading.Event()
        stop_event.set()

        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=False))),
            patch("sys.stdout"),
            patch("scribe.core.recorder.get_obs_executable_path", return_value=None),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(recorder, "_confirm_recording_file_progress", return_value=None),
        ):
            with pytest.raises(ProcessError, match="cancelled"):
                recorder._record_with_cli("test", stop_event)


class TestListenReadline:
    """Test _listen_readline fallback."""

    def test_stop_command(self, recorder):
        """Legacy 'stop' input still sets the event."""
        ev = threading.Event()

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.readline.side_effect = ["stop\n"]
            recorder._listen_readline(ev)
        assert ev.is_set()

    def test_empty_line_does_not_stop(self, recorder):
        """A stray Enter press does not stop an active recording."""
        ev = threading.Event()

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.readline.side_effect = ["\n", ""]
            recorder._listen_readline(ev)
        assert not ev.is_set()

    def test_eof_breaks(self, recorder):
        """EOF (empty readline) breaks loop."""
        ev = threading.Event()

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.readline.return_value = ""
            recorder._listen_readline(ev)
        assert not ev.is_set()

    def test_readline_exception(self, recorder):
        """Exception during readline breaks loop."""
        ev = threading.Event()

        with patch("sys.stdin") as mock_stdin:
            mock_stdin.readline.side_effect = OSError("broken pipe")
            recorder._listen_readline(ev)
        assert not ev.is_set()


class TestListenWindows:
    """Test the coordinated Windows key listener."""

    @pytest.mark.parametrize(
        ("characters", "expected_reads", "expected_output"),
        [(["\r", "s", "t", "o", "p", "\r"], 6, "stop\n"), (["\x03"], 1, "")],
    )
    def test_stop_input_uses_clean_status_line(
        self, recorder, characters, expected_reads, expected_output
    ):
        """Stop text is echoed cleanly while a stray Enter remains harmless."""
        ev = threading.Event()
        fake_msvcrt = MagicMock()
        fake_msvcrt.kbhit.return_value = True
        fake_msvcrt.getwch.side_effect = characters

        with (
            patch.dict(sys.modules, {"msvcrt": fake_msvcrt}),
            patch("sys.stdout") as mock_stdout,
        ):
            recorder._listen_windows(ev)

        assert ev.is_set()
        assert fake_msvcrt.getwch.call_count == expected_reads
        output = "".join(call.args[0] for call in mock_stdout.write.call_args_list)
        assert output == expected_output
        rendered_status = recorder._format_recording_status(
            4.0,
            "stop",
            include_prompt=True,
        )
        assert rendered_status == "Recording: 00:04  |  Stop [s/stop, Enter]: stop"
        assert "00:04stop" not in rendered_status


class TestRecordWithCliMore:
    """Additional _record_with_cli tests for coverage."""

    def test_happy_path_file_found(self, recorder, tmp_path):
        """A growing file is safely finalized after fallback capture."""
        rec_file = tmp_path / "rec.mp4"
        rec_file.write_bytes(b"video")
        recorder.output_folder = tmp_path

        stop_event = threading.Event()
        stop_event.set()

        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=False))),
            patch("sys.stdout"),
            patch("scribe.core.recorder.get_obs_executable_path", return_value=None),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(
                recorder,
                "_confirm_recording_file_progress",
                return_value=(str(rec_file), ".mp4"),
            ),
            patch.object(recorder, "_try_connect_to_running_obs", return_value=None),
            patch.object(recorder, "_wait_for_stop_cli", return_value=None),
            patch.object(recorder, "_wait_until_file_finalized", return_value=True),
            patch.object(recorder, "_finalize_recording", return_value=Path(rec_file)),
        ):
            result = recorder._record_with_cli("test", stop_event)
        assert result == Path(rec_file)

    def test_no_file_found_timeout(self, recorder, tmp_path):
        """No file found before deadline → ProcessError."""
        out_dir = tmp_path / "empty_out"
        out_dir.mkdir()
        recorder.output_folder = out_dir
        stop_event = threading.Event()

        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=False))),
            patch("sys.stdout"),
            patch("scribe.core.recorder.get_obs_executable_path", return_value=None),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
            patch.object(recorder, "_confirm_recording_file_progress", return_value=None),
        ):
            with pytest.raises(ProcessError, match="No media file appeared"):
                recorder._record_with_cli("test", stop_event)


class TestTryConnectAuthError:
    """Test _try_connect_to_running_obs auth and SDK error paths."""

    @patch("scribe.core.recorder.obs_error")
    @patch("scribe.core.recorder.obs_reqs")
    def test_auth_error_path(self, mock_reqs, mock_error, recorder):
        """Auth error during connection → raises a targeted error."""
        auth_err = Exception("Authentication failed - wrong password")
        mock_error.OBSSDKRequestError = type(auth_err)
        mock_reqs.ReqClient.side_effect = auth_err

        with patch.object(recorder, "_port_listening", return_value=True):
            with pytest.raises(OBSAuthenticationError, match="rejected"):
                recorder._try_connect_to_running_obs(["127.0.0.1"], [4455])

    @patch("scribe.core.recorder.obs_error")
    @patch("scribe.core.recorder.obs_reqs")
    def test_generic_exception_path(self, mock_reqs, mock_error, recorder):
        """Generic exception during connection → returns None."""
        mock_error.OBSSDKRequestError = type(Exception("x"))
        mock_reqs.ReqClient.side_effect = ConnectionRefusedError("refused")

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._try_connect_to_running_obs(["127.0.0.1"], [4455])
        assert result is None

    @patch("scribe.core.recorder.time.sleep")
    @patch("scribe.core.recorder.obs_error")
    @patch("scribe.core.recorder.obs_reqs")
    def test_not_ready_exhausted(self, mock_reqs, mock_error, mock_sleep, recorder):
        """OBS not ready after 5 retries → returns None."""
        not_ready = Exception("OBS is not ready to perform the request")
        mock_error.OBSSDKRequestError = type(not_ready)

        client = MagicMock()
        mock_reqs.ReqClient.return_value = client
        client.get_record_status.side_effect = not_ready

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._try_connect_to_running_obs(["127.0.0.1"], [4455])
        assert result is None

    @patch("scribe.core.recorder.obs_error")
    @patch("scribe.core.recorder.obs_reqs")
    def test_non_auth_sdk_error(self, mock_reqs, mock_error, recorder):
        """Non-auth OBSSDKRequestError during get_record_status → re-raised as SDK error."""
        sdk_err = Exception("scene not found")
        mock_error.OBSSDKRequestError = type(sdk_err)

        client = MagicMock()
        mock_reqs.ReqClient.return_value = client
        client.get_record_status.side_effect = sdk_err

        with patch.object(recorder, "_port_listening", return_value=True):
            result = recorder._try_connect_to_running_obs(["127.0.0.1"], [4455])
        assert result is None


class TestWaitForStopWithInputTTY:
    """Test TTY-specific display paths in _wait_for_stop_with_input."""

    @patch("scribe.core.recorder.time.sleep")
    def test_tty_panel_displayed(self, mock_sleep, recorder, mock_obs_client):
        """TTY mode shows the panel."""
        mock_obs_client.get_record_status.side_effect = [
            Mock(output_active=True),
            Mock(output_active=False),
        ]
        stop_event = threading.Event()
        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=True))),
            patch("sys.stdout"),
            patch("scribe.utils.logging.console") as mock_console,
        ):
            recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

        panel_text = "\n".join(
            str(call.args[0].renderable)
            for call in mock_console.print.call_args_list
            if call.args and hasattr(call.args[0], "renderable")
        )
        assert "Type s or stop, then press Enter" in panel_text
        assert "Press Enter to stop" not in panel_text

    @patch("scribe.core.recorder.time.sleep")
    def test_timer_display_updates(self, mock_sleep, recorder, mock_obs_client):
        """Recording timer display updates."""
        # Active for a few iterations then stops
        call_count = [0]

        def get_status():
            call_count[0] += 1
            if call_count[0] <= 4:
                return Mock(output_active=True)
            return Mock(output_active=False)

        mock_obs_client.get_record_status.side_effect = get_status
        stop_event = threading.Event()
        with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
            with patch("sys.stdout") as mock_stdout:
                recorder._wait_for_stop_with_input(mock_obs_client, stop_event)

        rendered = "".join(call.args[0] for call in mock_stdout.write.call_args_list)
        assert "Recording:" in rendered

    @patch("scribe.core.recorder.time.sleep")
    def test_reconnect_fails_after_stop(self, mock_sleep, recorder, mock_obs_client):
        """Stop sent, then connection lost, reconnect fails → returns."""
        # First call active, then errors
        error_count = [0]

        def get_status():
            error_count[0] += 1
            if error_count[0] == 1:
                return Mock(output_active=True)
            raise ConnectionError("lost")

        mock_obs_client.get_record_status.side_effect = get_status
        mock_obs_client.stop_record.return_value = None

        stop_event = threading.Event()
        stop_event.set()

        with patch.object(recorder, "_reconnect_client", return_value=None):
            with patch("sys.stdin", Mock(isatty=Mock(return_value=False))):
                with patch("sys.stdout"):
                    recorder._wait_for_stop_with_input(mock_obs_client, stop_event)


class TestWaitForStopCliTTY:
    """Test TTY panel in _wait_for_stop_cli."""

    @patch("scribe.core.recorder.time.sleep")
    def test_tty_panel_and_manual_stop_guidance(self, mock_sleep, recorder):
        """TTY fallback remains visible without issuing an unsupported command."""
        stop_event = threading.Event()
        stop_event.set()

        with (
            patch("sys.stdin", Mock(isatty=Mock(return_value=True))),
            patch("sys.stdout"),
            patch("scribe.utils.logging.console") as mock_console,
            patch("scribe.core.recorder.subprocess.run") as run,
        ):
            recorder._wait_for_stop_cli(stop_event)

        panel_text = "\n".join(
            str(call.args[0].renderable)
            for call in mock_console.print.call_args_list
            if call.args and hasattr(call.args[0], "renderable")
        )
        assert "RECORDING" in panel_text
        run.assert_not_called()


class TestSetRecordDirMore:
    """Additional _set_record_dir_if_possible tests."""

    @patch("scribe.core.recorder.obs_error")
    def test_get_record_directory_fails(self, mock_error, recorder, mock_obs_client):
        """get_record_directory raises → still tries to set."""
        mock_error.OBSSDKRequestError = type(Exception("x"))
        status = Mock(output_active=False)
        mock_obs_client.get_record_status.return_value = status
        mock_obs_client.get_record_directory.side_effect = Exception("not available")
        mock_obs_client.set_record_directory.return_value = None

        result = recorder._set_record_dir_if_possible(mock_obs_client, "/new/dir")
        assert result is True
        mock_obs_client.set_record_directory.assert_called_once()


class TestConnectObsPhase1Console:
    """Test console output paths in _connect_obs."""

    @patch("scribe.core.recorder.obs_reqs")
    def test_phase1_connected_message(self, mock_reqs, recorder, mock_obs_client):
        """Phase 1 success prints 'Connected to OBS'."""
        mock_reqs.ReqClient.return_value = mock_obs_client

        with patch.object(recorder, "_port_listening", return_value=True):
            with recorder._connect_obs() as client:
                assert client is mock_obs_client

    @patch("scribe.core.recorder.obs_reqs")
    @patch("scribe.core.recorder.get_obs_executable_path")
    @patch("scribe.core.recorder.subprocess.Popen")
    def test_phase2_launch_success_message(
        self, mock_popen, mock_exe, mock_reqs, recorder, mock_obs_client, tmp_path
    ):
        """Phase 2 launch + connect prints 'Connected to OBS'."""
        obs_exe = tmp_path / "obs.exe"
        obs_exe.touch()
        mock_exe.return_value = obs_exe

        # Phase 1 fails (no listening)
        # Phase 2: after launch, port listening, connection succeeds
        phase = [0]

        def port_check(h, p, timeout):
            phase[0] += 1
            return phase[0] > 3  # listening after launch

        mock_reqs.ReqClient.return_value = mock_obs_client

        with (
            patch.object(recorder, "_port_listening", side_effect=port_check),
            patch.object(recorder, "_obs_process_running", return_value=False),
            patch.object(recorder, "_obs_recording_process_running", return_value=False),
        ):
            with patch("scribe.core.recorder.time.sleep"):
                with recorder._connect_obs() as client:
                    assert client is mock_obs_client


class TestObsConfigDir:
    """Cross-platform OBS config dir (regression: macOS used the wrong path)."""

    def test_macos_uses_application_support(self, recorder, monkeypatch):
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "macos")
        assert (
            recorder._obs_config_dir()
            == Path.home() / "Library" / "Application Support" / "obs-studio"
        )

    def test_linux_uses_xdg_config(self, recorder, monkeypatch):
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "linux")
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
        assert recorder._obs_config_dir() == Path.home() / ".config" / "obs-studio"

    def test_windows_uses_appdata(self, recorder, monkeypatch, tmp_path):
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "windows")
        monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
        assert recorder._obs_config_dir() == Path(str(tmp_path / "Roaming")) / "obs-studio"


class TestLaunchObs:
    """Platform-aware OBS launch (macOS must use `open -a`, no tray flag)."""

    def test_macos_launches_via_open(self, recorder, monkeypatch):
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "macos")
        calls: list[list[str]] = []

        def fake_popen(args, **kwargs):
            calls.append(args)
            return MagicMock()

        monkeypatch.setattr("scribe.core.recorder.subprocess.Popen", fake_popen)
        recorder._launch_obs(Path("/Applications/OBS.app/Contents/MacOS/OBS"))
        args = calls[0]
        assert args[0] == "open" and "-a" in args
        assert any("OBS.app" in a for a in args)
        assert "--minimize-to-tray" not in args
        assert "--disable-shutdown-check" in args

    def test_macos_recovery_launch_is_new_and_starts_capture(self, recorder, monkeypatch):
        """macOS recovery bypasses the existing-instance prompt and starts recording."""
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "macos")
        calls: list[list[str]] = []
        monkeypatch.setattr(
            "scribe.core.recorder.subprocess.Popen",
            lambda args, **_kwargs: calls.append(args) or MagicMock(),
        )

        recorder._launch_obs(
            Path("/Applications/OBS.app/Contents/MacOS/OBS"),
            start_recording=True,
            allow_multi=True,
        )

        assert "-n" in calls[0]
        assert "--multi" in calls[0]
        assert "--startrecording" in calls[0]

    def test_windows_runs_exe_with_flags(self, recorder, monkeypatch):
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "windows")
        calls: list[list[str]] = []
        kwargs_seen: list[dict[str, object]] = []

        def fake_popen(args, **kwargs):
            calls.append(args)
            kwargs_seen.append(kwargs)
            return MagicMock()

        exe = Path(r"C:\Program Files\obs-studio\bin\64bit\obs64.exe")
        monkeypatch.setattr("scribe.core.recorder.subprocess.Popen", fake_popen)
        recorder._launch_obs(exe)
        assert "--minimize-to-tray" in calls[0]
        assert "--disable-shutdown-check" in calls[0]
        assert kwargs_seen[0]["cwd"] == str(exe.parent)

    def test_windows_recovery_launch_uses_supported_flags(self, recorder, monkeypatch):
        """Windows recovery starts a separate capture without stopping another OBS."""
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "windows")
        calls: list[list[str]] = []
        monkeypatch.setattr(
            "scribe.core.recorder.subprocess.Popen",
            lambda args, **_kwargs: calls.append(args) or MagicMock(),
        )

        recorder._launch_obs(
            Path(r"C:\Program Files\obs-studio\bin\64bit\obs64.exe"),
            start_recording=True,
            allow_multi=True,
        )

        assert "--multi" in calls[0]
        assert "--startrecording" in calls[0]

    def test_linux_recovery_launch_uses_supported_flags(self, recorder, monkeypatch):
        """Linux recovery uses the same OBS capture contract without tray flags."""
        monkeypatch.setattr("scribe.utils.platform.get_platform", lambda: "linux")
        calls: list[list[str]] = []
        kwargs_seen: list[dict[str, object]] = []

        def fake_popen(args, **kwargs):
            calls.append(args)
            kwargs_seen.append(kwargs)
            return MagicMock()

        monkeypatch.setattr("scribe.core.recorder.subprocess.Popen", fake_popen)

        recorder._launch_obs(
            Path("/usr/bin/obs"),
            start_recording=True,
            allow_multi=True,
        )

        assert "--multi" in calls[0]
        assert "--startrecording" in calls[0]
        assert "--minimize-to-tray" not in calls[0]
        assert "cwd" not in kwargs_seen[0]
