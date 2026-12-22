"""Nothing that happens beside a dictation may lose it."""

import io
import socket
import threading
import types
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from rich.console import Console

from scribe.cli import voice as cli_voice
from scribe.voice import control, overlay, startup
from scribe.voice.omarchy import upsert_marked_block
from scribe.voice.service import VoiceTrayService, key_name_from_object
from scribe.voice.settings import TraySettings

F9 = types.SimpleNamespace(name="f9")


class _Microphone:
    """A sounddevice stream that never opens a device."""

    current: "_Microphone"
    unplugged = False

    def __init__(self, **options: Any) -> None:
        type(self).current = self
        self.callback = options["callback"]
        self.closed = False

    def start(self) -> None:
        return None

    def stop(self) -> None:
        if self.unplugged:
            raise RuntimeError("device unplugged")

    def close(self) -> None:
        self.closed = True

    def speak(self) -> None:
        for _ in range(10):
            self.callback(b"\1" * 3200, 1600, None, None)


class _Voice:
    """A running service whose queued actions run at once on this thread."""

    def __init__(self) -> None:
        self.heard: list[int] = []
        self.messages: list[str] = []
        self.service = VoiceTrayService(TraySettings(), Console(file=io.StringIO()))
        self.service.running = True
        self.service.set_notifier(lambda _title, message: self.messages.append(message))
        service: Any = self.service
        service._queue_action = lambda action: (action(), True)[1]
        service._transcribe_and_inject = self._transcribe
        service._persist_hotkeys = lambda: None

    def _transcribe(self, pcm: bytes) -> None:
        self.heard.append(len(pcm))
        self.service._return_to_idle()

    def tap(self) -> None:
        self.service._on_press(F9)
        self.service._on_release(F9)
        worker = self.service._worker
        if worker is not None:
            worker.join(5)


@pytest.fixture
def voice(monkeypatch: pytest.MonkeyPatch) -> _Voice:
    module = types.SimpleNamespace(RawInputStream=_Microphone)
    monkeypatch.setitem(__import__("sys").modules, "sounddevice", module)
    monkeypatch.setattr(_Microphone, "unplugged", False)
    result = _Voice()
    result.tap()
    _Microphone.current.speak()
    assert result.service.state == "recording"
    return result


def test_reading_aloud_waits_for_the_dictation(voice: _Voice) -> None:
    voice.service.last_transcript = "earlier words"
    assert voice.service.read_last_transcript() == "busy"
    assert not voice.service.read_selection_now()
    voice.tap()
    assert voice.heard == [32000]


def test_a_background_failure_is_reported_without_ending_the_dictation(voice: _Voice) -> None:
    with patch.object(voice.service, "_load_model", side_effect=RuntimeError("network down")):
        voice.service._preload_model_worker()
    assert "Model preload failed: network down" in voice.messages
    _Microphone.current.speak()
    voice.tap()
    assert voice.heard == [64000]


def test_a_background_failure_still_shows_when_idle(voice: _Voice) -> None:
    voice.tap()
    voice.service._report_background_error("hotkey reconnect failed")
    assert voice.service.state == "error"


def test_hotkeys_that_failed_during_a_dictation_show_as_broken_after_it(voice: _Voice) -> None:
    voice.service._watchdog_error_message = "hotkey reconnect failed"
    voice.service._report_background_error("hotkey reconnect failed")
    voice.tap()
    assert voice.heard == [32000]
    assert (voice.service.state, voice.service.error_message) == (
        "error",
        "hotkey reconnect failed",
    )


def test_changing_a_hotkey_keeps_the_next_tap_as_stop(voice: _Voice) -> None:
    assert voice.service.set_hotkey("read", "f7")
    voice.tap()
    assert voice.heard == [32000]


def test_an_unplugged_microphone_keeps_what_was_said(
    voice: _Voice, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_Microphone, "unplugged", True)
    voice.tap()
    assert _Microphone.current.closed
    assert voice.heard == [32000]


def test_stopping_while_the_voice_loads_stays_silent(voice: _Voice) -> None:
    voice.tap()
    voice.service.last_transcript = "earlier words"
    loading, stopped, spoken = threading.Event(), threading.Event(), []

    def slow_speaker(*_args: object, **_options: object) -> object:
        loading.set()
        assert stopped.wait(5)
        return types.SimpleNamespace(speak=spoken.append, close=lambda: None)

    with patch("scribe.voice.tts.make_speaker", slow_speaker):
        assert voice.service.read_last_transcript() == "accepted"
        assert loading.wait(5)
        assert voice.service.read_last_transcript() == "stopped"
        stopped.set()
        assert voice.service._worker is not None
        voice.service._worker.join(5)
    assert spoken == []


@pytest.mark.parametrize("method", ["_inject_text", "_read_selection_text"])
def test_a_copied_image_is_never_replaced(
    voice: _Voice, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    typed: list[str] = []
    copied: list[str] = []
    controller = types.SimpleNamespace(type=typed.append)
    keyboard = types.SimpleNamespace(Controller=lambda: controller)
    monkeypatch.setitem(
        __import__("sys").modules, "pynput", types.SimpleNamespace(keyboard=keyboard)
    )
    monkeypatch.setattr(cli_voice, "clipboard_paste", lambda: "")
    monkeypatch.setattr(cli_voice, "clipboard_holds_other_content", lambda: True)
    monkeypatch.setattr(cli_voice, "clipboard_copy", lambda text: copied.append(text) or True)
    if method == "_inject_text":
        voice.service._inject_text("dictated words")
        assert typed == ["dictated words "]
    else:
        with pytest.raises(RuntimeError, match="image or files"):
            voice.service._read_selection_text()
    assert copied == []


def test_windows_reports_ctrl_letter_as_the_letter(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scribe.voice.service.os", types.SimpleNamespace(name="nt"))
    assert key_name_from_object(types.SimpleNamespace(char="\x04", vk=0x44)) == "d"
    assert key_name_from_object(types.SimpleNamespace(char=None, vk=0x31)) == "1"
    assert key_name_from_object(types.SimpleNamespace(name="tab")) == "tab"
    assert key_name_from_object(types.SimpleNamespace(name="backspace")) == "backspace"


class _Owner:
    """A socket that accepts a command and does not answer in time."""

    sent = 0

    def __init__(self, *_args: object) -> None:
        return None

    def settimeout(self, _seconds: float) -> None:
        return None

    def connect(self, _path: str) -> None:
        return None

    def sendall(self, _data: bytes) -> None:
        type(self).sent += 1

    def recv(self, _size: int) -> bytes:
        raise TimeoutError("timed out")

    def close(self) -> None:
        return None


def test_a_slow_command_is_sent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    socket_path, token_path = tmp_path / "voice.sock", tmp_path / "voice.token"
    for path in (socket_path, token_path):
        path.write_text("t" * 43, encoding="utf-8")
    fake = types.SimpleNamespace(AF_UNIX=1, SOCK_STREAM=1, socket=_Owner)
    monkeypatch.setattr(_Owner, "sent", 0)
    monkeypatch.setattr(control, "socket", fake)
    monkeypatch.setattr(control, "control_socket_path", lambda _home: socket_path)
    monkeypatch.setattr(control, "control_token_path", lambda _home: token_path)
    monkeypatch.setattr("scribe.paths.validate_runtime_file", lambda *_args, **_options: None)
    spawned: list[bool] = []
    with pytest.raises(control.ControlError, match="did not answer"):
        control.transact("INSERT", spawn=lambda: spawned.append(True))
    assert _Owner.sent == 1
    assert spawned == []


def test_the_overlay_cannot_paste_into_itself() -> None:
    assert "INSERT" not in overlay._LOCAL_KEYS.values()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX") or __import__("os").name == "nt", reason="POSIX")
def test_pasted_text_is_not_read_as_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import pty

    primary, secondary = pty.openpty()
    try:
        with os.fdopen(secondary, encoding="utf-8") as terminal, overlay_cbreak(secondary):
            monkeypatch.setattr("sys.stdin", terminal)
            os.write(primary, b"Did we agree")
            assert overlay._read_key() is None
            for typed, key in ((b"d", "d"), (b"qq", "q")):
                os.write(primary, typed)
                assert overlay._read_key() == key
    finally:
        os.close(primary)


def overlay_cbreak(descriptor: int) -> Any:
    import contextlib
    import tty

    tty.setcbreak(descriptor)
    return contextlib.nullcontext()


@pytest.mark.parametrize(("own_job", "calls"), [(True, 0), (False, 1)])
def test_turning_off_login_start_does_not_end_this_process_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_job: bool, calls: int
) -> None:
    entry = tmp_path / "agent.plist"
    entry.write_text("plist", encoding="utf-8")
    monkeypatch.setattr(startup, "startup_path", lambda: entry)
    monkeypatch.setattr(startup, "is_macos", lambda: True)
    monkeypatch.setenv("XPC_SERVICE_NAME", startup.MACOS_LABEL if own_job else "0")
    with patch.object(startup.subprocess, "run") as run:
        run.return_value.returncode = 0
        assert startup.remove_startup() == entry
    assert run.call_count == calls
    assert not entry.exists()


def test_a_lost_end_marker_does_not_remove_other_settings() -> None:
    damaged = "# start\nold\nmy own binding\n"
    once = upsert_marked_block(damaged, "# start", "# end", "# start\nnew\n# end")
    twice = upsert_marked_block(once, "# start", "# end", "# start\nnewer\n# end")
    assert "my own binding" in twice
    assert "newer" in twice
    assert "\nnew\n" not in twice
