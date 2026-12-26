"""Untrusted media, links, and text must not reach the network or the terminal."""

import contextlib
import http.server
import socket
import subprocess
import threading
from io import StringIO
from pathlib import Path

import pytest

from scribe.exceptions import DownloadError, ValidationError
from scribe.utils.audio import get_audio_duration
from scribe.utils.logging import TerminalSafeConsole
from scribe.utils.network import only_public_addresses
from scribe.utils.notes_content import format_notes
from scribe.utils.platform import MEDIA_INPUT_OPTIONS, get_ffmpeg_path
from scribe.utils.resource_limits import reject_linked_media

FFMPEG = get_ffmpeg_path()
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="FFmpeg is not installed")


@pytest.fixture
def server():
    """A loopback web server that records each path it is asked for."""
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.path)
            self.send_response(404)
            self.end_headers()

        do_HEAD = do_GET

        def log_message(self, *_args: object) -> None:
            pass

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as instance:
        threading.Thread(target=instance.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{instance.server_port}", seen
        instance.shutdown()


@needs_ffmpeg
def test_a_manifest_named_like_a_video_is_refused_without_a_request(tmp_path: Path, server):
    address, seen = server
    media = tmp_path / "Interview.mp4"
    media.write_text(
        '<?xml version="1.0"?><MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" '
        'mediaPresentationDuration="PT5S" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">'
        '<Period><AdaptationSet mimeType="audio/mp4"><Representation id="1" bandwidth="1">'
        f'<BaseURL>{address}/x.mp4</BaseURL><SegmentBase indexRange="0-1"/></Representation>'
        "</AdaptationSet></Period></MPD>",
        encoding="utf-8",
    )
    playlist = tmp_path / "talk.mp3"
    playlist.write_text(f"#EXTM3U\n#EXTINF:5,\n{address}/a.ts\n#EXT-X-ENDLIST\n", encoding="utf-8")
    assert get_audio_duration(media) is None
    assert get_audio_duration(playlist) is None
    # An FFmpeg built without the DASH reader reports an unknown file instead.
    with contextlib.suppress(ValidationError):
        reject_linked_media(media)
    assert seen == []


@needs_ffmpeg
@pytest.mark.parametrize("name", ["a.wav", "a.mp3", "a.m4a", "a.mkv", "a.flac", "a.ogg", "a.avi"])
def test_ordinary_media_is_still_read(tmp_path: Path, name: str):
    media = tmp_path / name
    make = [str(FFMPEG), "-v", "error", "-f", "lavfi", "-i", "sine=duration=1", str(media)]
    subprocess.run(make, check=True)
    reject_linked_media(media)
    command = [str(FFMPEG), "-v", "error", *MEDIA_INPUT_OPTIONS, "-i", str(media)]
    subprocess.run([*command, "-f", "null", "-"], check=True)


def test_connections_to_local_addresses_are_refused(server, monkeypatch):
    import urllib.request

    address, seen = server
    monkeypatch.delenv("SCRIBE_ALLOW_LOCAL_URLS", raising=False)
    monkeypatch.setattr("scribe.utils.network.getproxies", dict)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with only_public_addresses() as refused, pytest.raises(OSError, match="Refused a local"):
        opener.open(f"{address}/admin", timeout=5)
    assert refused == ["127.0.0.1"]
    assert seen == []
    with pytest.raises(OSError, match="404"):
        opener.open(f"{address}/after", timeout=5)
    assert seen == ["/after"]


def test_streams_are_not_handed_to_ffmpeg(monkeypatch):
    external = pytest.importorskip("yt_dlp.downloader.external")
    from scribe.core.downloader import URLDownloader

    monkeypatch.delenv("SCRIBE_ALLOW_LOCAL_URLS", raising=False)
    monkeypatch.setattr(external.FFmpegFD, "available", external.FFmpegFD.available)
    monkeypatch.setattr(external.FFmpegFD, "real_download", external.FFmpegFD.real_download)
    URLDownloader._keep_ffmpeg_off_the_network()
    assert not external.FFmpegFD.available()
    with pytest.raises(DownloadError, match="SCRIBE_ALLOW_LOCAL_URLS"):
        external.FFmpegFD.real_download(None, "x", {})


@pytest.mark.parametrize("no_color", [False, True])
def test_escape_sequences_in_text_do_not_reach_the_terminal(no_color: bool):
    output = StringIO()
    console = TerminalSafeConsole(
        file=output, force_terminal=True, color_system="truecolor", no_color=no_color
    )
    console.print("a\x1b]52;c;QQ==\x07b\n[red]c\td[/red]\x9b2J")
    assert "\x1b]" not in output.getvalue()
    assert "\x07" not in output.getvalue()
    assert "\x9b" not in output.getvalue()
    if no_color:
        assert "\x1b[31m" not in output.getvalue()
    else:
        assert "\x1b[31m" in output.getvalue()


@pytest.mark.parametrize(
    "text",
    [
        '\\<img src="http://example.invalid/x.png">',
        "\\![x](http://example.invalid/x.png)",
        "\\[a](http://example.invalid)",
        "[b]: http://example.invalid",
        "![x][b]",
    ],
)
def test_a_backslash_does_not_turn_generated_markup_back_on(text: str):
    html = pytest.importorskip("markdown_it").MarkdownIt().render(format_notes(text, {}, {}))
    assert "<img" not in html
    assert "<a " not in html
    assert "example.invalid" in html or text == "![x][b]"


@pytest.mark.parametrize("proxy", ["127.0.0.1:8080", "http://127.0.0.1:8080"])
def test_a_configured_proxy_stays_reachable(monkeypatch, proxy: str):
    monkeypatch.delenv("SCRIBE_ALLOW_LOCAL_URLS", raising=False)
    monkeypatch.setattr("scribe.utils.network.getproxies", lambda: {"http": proxy})
    with only_public_addresses() as refused:
        assert socket.getaddrinfo("127.0.0.1", 8080)
        with pytest.raises(OSError, match="Refused a local"):
            socket.getaddrinfo("127.0.0.2", 8080)
    assert refused == ["127.0.0.2"]


@pytest.mark.parametrize("bypass", ["127.0.0.2", "localhost,127.0.0.2,[::1]"])
def test_no_proxy_does_not_open_local_addresses(monkeypatch, bypass: str):
    monkeypatch.delenv("SCRIBE_ALLOW_LOCAL_URLS", raising=False)
    monkeypatch.setattr("scribe.utils.network.getproxies", lambda: {"no": bypass})
    with only_public_addresses(), pytest.raises(OSError, match="Refused a local"):
        socket.getaddrinfo("127.0.0.2", 80)


def test_notes_do_not_load_images_or_html():
    notes = format_notes(
        "See ![x](https://example.invalid/?d=secret).",
        {"decisions": ["[a](https://example.invalid) <img src=x>"]},
        {},
    )
    assert "![" not in notes
    assert "](" not in notes
    assert "<img" not in notes
    assert "< img" in notes
