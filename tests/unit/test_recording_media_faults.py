"""Deterministic fault-injection and property tests for OBS recording media boundaries."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scribe.core.recording_media import (
    confirm_recording_file_progress,
    discover_recorded_media,
    ensure_dir_writable,
    finalize_recording_media,
    newest_media_since,
    normalized_media_path,
    other_new_media,
    recording_media_snapshot,
    remux_mkv_to_mp4,
    safe_recording_filename,
    select_recording_media,
    split_recording_parts,
    usable_reported_media,
    wait_until_file_finalized,
)
from scribe.exceptions import ProcessError


def test_usable_reported_media_filters_missing_stale_and_non_media(tmp_path: Path) -> None:
    now = time.time()
    fresh_mp4 = tmp_path / "fresh.mp4"
    fresh_mp4.write_bytes(b"mp4")
    stale_mkv = tmp_path / "stale.mkv"
    stale_mkv.write_bytes(b"mkv")
    os.utime(stale_mkv, (now - 120, now - 120))
    text_file = tmp_path / "notes.txt"
    text_file.write_text("not video", encoding="utf-8")

    assert usable_reported_media(None, now) is None
    assert usable_reported_media(str(tmp_path / "missing.mp4"), now) is None
    assert usable_reported_media(str(stale_mkv), now) is None
    assert usable_reported_media(str(text_file), now) is None
    assert usable_reported_media(str(fresh_mp4), now) == (str(fresh_mp4), ".mp4")


def test_snapshot_and_newest_media_since_handle_unreadable_dirs(tmp_path: Path) -> None:
    now = time.time()
    old_file = tmp_path / "old.mp4"
    old_file.write_bytes(b"old")
    os.utime(old_file, (now - 60, now - 60))
    new_mkv = tmp_path / "new.mkv"
    new_mkv.write_bytes(b"new")

    snap = recording_media_snapshot(tmp_path, temp_obs_dir=tmp_path / "absent")
    assert normalized_media_path(old_file) in snap
    assert normalized_media_path(new_mkv) in snap

    mp4, mkv = newest_media_since(str(tmp_path), now)
    assert mp4 is None
    assert mkv == str(new_mkv)
    assert newest_media_since(str(tmp_path / "does-not-exist"), now) == (None, None)


def test_confirm_recording_file_progress_requires_strict_growth_and_respects_exclusions(
    tmp_path: Path,
) -> None:
    now = time.time()
    existing = tmp_path / "existing.mp4"
    existing.write_bytes(b"already there")
    fresh = tmp_path / "capture.mkv"
    fresh.write_bytes(b"a")

    ticks = iter([0.0, 0.1, 0.2, 0.3, 10.0])
    grew = {"done": False}

    def fake_sleep(_seconds: float) -> None:
        if not grew["done"]:
            fresh.write_bytes(b"a" * 64)
            grew["done"] = True

    result = confirm_recording_file_progress(
        str(tmp_path),
        now,
        timeout=5.0,
        exclude={normalized_media_path(existing)},
        sleep_fn=fake_sleep,
        monotonic_fn=lambda: next(ticks),
        logger=logging.getLogger(__name__),
    )
    assert result == (str(fresh), ".mkv")

    # Stop event terminates proof polling immediately.
    stop_event = threading.Event()
    stop_event.set()
    assert (
        confirm_recording_file_progress(
            str(tmp_path),
            now,
            timeout=5.0,
            stop_event=stop_event,
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: 0.0,
        )
        is None
    )


def test_discover_recorded_media_excludes_snapshot_and_raises_when_missing(tmp_path: Path) -> None:
    now = time.time()
    existing = tmp_path / "old_capture.mp4"
    existing.write_bytes(b"preexisting")

    with pytest.raises(ProcessError, match="Could not locate recorded media"):
        discover_recorded_media(
            str(tmp_path),
            now,
            phase_value="awaiting_media",
            max_attempts=2,
            exclude={normalized_media_path(existing)},
            sleep_fn=lambda _s: None,
        )

    fresh = tmp_path / "new_capture.mkv"
    fresh.write_bytes(b"fresh")
    found_path, found_ext = discover_recorded_media(
        str(tmp_path),
        now,
        phase_value="awaiting_media",
        max_attempts=2,
        exclude={normalized_media_path(existing)},
        sleep_fn=lambda _s: None,
        logger=logging.getLogger(__name__),
    )
    assert found_path == str(fresh)
    assert found_ext == ".mkv"


def test_wait_until_file_finalized_handles_transient_missing_growth_and_timeout(
    tmp_path: Path,
) -> None:
    media = tmp_path / "clip.mp4"
    sizes = iter([FileNotFoundError("not flushed yet"), 10, 20, 20, 20, 20])

    def fake_getsize(_path: str) -> int:
        val = next(sizes)
        if isinstance(val, BaseException):
            raise val
        return val

    with patch("scribe.core.recording_media.os.path.getsize", side_effect=fake_getsize):
        assert wait_until_file_finalized(
            str(media),
            idle_seconds=1.0,
            max_wait=10.0,
            sleep_fn=lambda _s: None,
        )

    warnings: list[str] = []
    growing = iter([10, 20, 30, 40])
    with patch("scribe.core.recording_media.os.path.getsize", side_effect=lambda _p: next(growing)):
        assert not wait_until_file_finalized(
            str(media),
            idle_seconds=3.0,
            max_wait=1.5,
            sleep_fn=lambda _s: None,
            logger=logging.getLogger(__name__),
            warn_timeout=warnings.append,
        )
    assert warnings and "still be writing" in warnings[0]


def test_remux_mkv_to_mp4_fault_paths_preserve_source(tmp_path: Path) -> None:
    mkv = tmp_path / "source.mkv"
    mkv.write_bytes(b"mkv-data")
    mp4 = tmp_path / "target.mp4"

    # Missing ffmpeg returns False cleanly.
    assert not remux_mkv_to_mp4(str(mkv), str(mp4), ffmpeg_path_fn=lambda: None)

    # Nonzero exit returns False.
    bad_proc = subprocess.CompletedProcess(args=["ffmpeg"], returncode=1, stdout=b"", stderr=b"err")
    assert not remux_mkv_to_mp4(
        str(mkv),
        str(mp4),
        ffmpeg_path_fn=lambda: Path("ffmpeg"),
        run_fn=lambda *_a, **_kw: bad_proc,
        logger=logging.getLogger(__name__),
    )

    # Timeout returns False.
    def raise_timeout(*_a: object, **_kw: object) -> subprocess.CompletedProcess[bytes]:
        raise subprocess.TimeoutExpired(cmd=["ffmpeg"], timeout=600)

    assert not remux_mkv_to_mp4(
        str(mkv),
        str(mp4),
        ffmpeg_path_fn=lambda: Path("ffmpeg"),
        run_fn=raise_timeout,
        logger=logging.getLogger(__name__),
    )

    # OSError returns False.
    def raise_oserror(*_a: object, **_kw: object) -> subprocess.CompletedProcess[bytes]:
        raise OSError("exec failed")

    assert not remux_mkv_to_mp4(
        str(mkv),
        str(mp4),
        ffmpeg_path_fn=lambda: Path("ffmpeg"),
        run_fn=raise_oserror,
        logger=logging.getLogger(__name__),
    )

    # Success creates non-empty mp4 and returns True.
    def succeed(*_a: object, **_kw: object) -> subprocess.CompletedProcess[bytes]:
        mp4.write_bytes(b"mp4-remuxed")
        return subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout=b"", stderr=b"")

    assert remux_mkv_to_mp4(
        str(mkv),
        str(mp4),
        ffmpeg_path_fn=lambda: Path("ffmpeg"),
        run_fn=succeed,
    )
    assert mkv.exists()


def test_finalize_recording_media_handles_mkv_fallback_and_cross_device_copy(
    tmp_path: Path,
) -> None:
    capture_dir = tmp_path / "capture"
    out_dir = tmp_path / "out"
    capture_dir.mkdir()
    out_dir.mkdir()

    # 1. MKV remux failure preserves MKV and falls back to an atomic copy across devices.
    real_replace = os.replace

    def replace_within_folder_only(source: str | Path, target: str | Path) -> None:
        if Path(source).parent != Path(target).parent:
            raise OSError("cross-device link")
        real_replace(source, target)

    mkv = capture_dir / "raw.mkv"
    mkv.write_bytes(b"original-mkv")
    notices: list[str] = []
    with patch("scribe.core.recording_media.os.replace", side_effect=replace_within_folder_only):
        final_mkv = finalize_recording_media(
            mkv,
            ".mkv",
            "Board: Call?",
            1_700_000_000.0,
            out_dir,
            ffmpeg_path_fn=lambda: Path("ffmpeg"),
            remux_fn=lambda _src, _dst: False,
            notify_fn=notices.append,
            logger=logging.getLogger(__name__),
        )
    assert final_mkv.suffix == ".mkv"
    assert final_mkv.read_bytes() == b"original-mkv"
    assert any("keeping MKV" in msg for msg in notices)

    # 2. MKV remux success removes redundant source MKV and places MP4.
    mkv2 = capture_dir / "raw2.mkv"
    mkv2.write_bytes(b"original-mkv-2")

    def fake_remux(_src: str, dst: str) -> bool:
        Path(dst).write_bytes(b"remuxed-mp4-2")
        return True

    final_mp4 = finalize_recording_media(
        mkv2,
        ".mkv",
        "Standup",
        1_700_000_000.0,
        out_dir,
        ffmpeg_path_fn=lambda: Path("ffmpeg"),
        remux_fn=fake_remux,
        logger=logging.getLogger(__name__),
    )
    assert final_mp4.suffix == ".mp4"
    assert final_mp4.read_bytes() == b"remuxed-mp4-2"
    assert not mkv2.exists()

    # 3. Unwritable output dir surfaces ProcessError cleanly.
    with (
        patch("scribe.core.recording_media.Path.write_bytes", side_effect=OSError("read-only")),
        pytest.raises(ProcessError, match="Directory not writable"),
    ):
        ensure_dir_writable(out_dir)


def test_reported_original_keeps_its_bytes_when_a_newer_file_exists(tmp_path: Path) -> None:
    now = time.time()
    original_dir = tmp_path / "obs"
    other_dir = tmp_path / "other"
    out_dir = tmp_path / "out"
    original_dir.mkdir()
    other_dir.mkdir()
    original = original_dir / "capture.mp4"
    original.write_bytes(b"original-bytes")
    decoy = other_dir / "newer.mkv"
    decoy.write_bytes(b"unrelated-newer")
    os.utime(decoy, (now + 30, now + 30))

    path, ext, identity = select_recording_media(
        reported_path=str(original),
        primary_dir=str(original_dir),
        start_ts=now,
        candidate_dirs=(original_dir, other_dir),
    )
    final = finalize_recording_media(
        path,
        ext,
        "Standup",
        now,
        out_dir,
        identity=identity,
        ffmpeg_path_fn=lambda: None,
    )

    assert final.read_bytes() == b"original-bytes"
    assert not original.exists()
    assert decoy.read_bytes() == b"unrelated-newer"


def test_partial_or_ambiguous_report_leaves_every_file_untouched(tmp_path: Path) -> None:
    now = time.time()
    folder = tmp_path / "obs"
    folder.mkdir()
    first = folder / "a.mp4"
    second = folder / "b.mkv"
    first.write_bytes(b"aaa")
    second.write_bytes(b"bbb")

    with pytest.raises(ProcessError, match="left every other file untouched"):
        select_recording_media(
            reported_path=str(folder / "missing.mp4"),
            primary_dir=str(folder),
            start_ts=now,
            candidate_dirs=(folder,),
        )
    with pytest.raises(ProcessError, match="left all of them untouched"):
        select_recording_media(
            reported_path=None,
            primary_dir=str(folder),
            start_ts=now,
            candidate_dirs=(folder,),
        )

    assert first.read_bytes() == b"aaa"
    assert second.read_bytes() == b"bbb"


def test_wrong_format_report_does_not_adopt_another_recording(tmp_path: Path) -> None:
    now = time.time()
    folder = tmp_path / "obs"
    folder.mkdir()
    notes = folder / "notes.txt"
    notes.write_text("not video", encoding="utf-8")
    capture = folder / "capture.mp4"
    capture.write_bytes(b"keep-me")

    with pytest.raises(ProcessError, match="not an MP4 or MKV"):
        select_recording_media(
            reported_path=str(notes),
            primary_dir=str(folder),
            start_ts=now,
            candidate_dirs=(folder,),
        )

    assert capture.read_bytes() == b"keep-me"
    assert notes.read_text(encoding="utf-8") == "not video"


def test_confirmed_file_wins_over_a_newer_unrelated_file(tmp_path: Path) -> None:
    now = time.time()
    folder = tmp_path / "obs"
    folder.mkdir()
    watched = folder / "watched.mkv"
    watched.write_bytes(b"watched")
    decoy = folder / "newer.mp4"
    decoy.write_bytes(b"decoy")
    os.utime(decoy, (now + 50, now + 50))

    path, ext, _identity = select_recording_media(
        reported_path="",
        confirmed_path=str(watched),
        primary_dir=str(folder),
        start_ts=now,
        candidate_dirs=(folder,),
    )

    assert (path, ext) == (str(watched), ".mkv")
    assert decoy.read_bytes() == b"decoy"


def test_changed_bytes_block_move_remux_and_deletion(tmp_path: Path) -> None:
    now = time.time()
    folder = tmp_path / "obs"
    out_dir = tmp_path / "out"
    folder.mkdir()
    media = folder / "capture.mkv"
    media.write_bytes(b"original-mkv")
    _path, ext, identity = select_recording_media(
        reported_path=str(media),
        primary_dir=str(folder),
        start_ts=now,
        candidate_dirs=(folder,),
    )

    def swap_then_remux(_src: str, dst: str) -> bool:
        media.write_bytes(b"swapped-during-remux")
        Path(dst).write_bytes(b"should-not-remain")
        return True

    with pytest.raises(ProcessError, match="left untouched"):
        finalize_recording_media(
            media,
            ext,
            "Standup",
            now,
            out_dir,
            identity=identity,
            ffmpeg_path_fn=lambda: Path("ffmpeg"),
            remux_fn=swap_then_remux,
        )

    assert media.read_bytes() == b"swapped-during-remux"
    assert list(folder.glob("*.mp4")) == []
    assert not out_dir.exists()


@given(
    label=st.text(max_size=40),
    ext=st.sampled_from([".mp4", ".mkv"]),
)
def test_safe_recording_filename_never_contains_forbidden_path_chars(label: str, ext: str) -> None:
    name = safe_recording_filename(label, 1_700_000_000.0, ext)
    assert name.endswith(ext)
    assert not any(ch in name for ch in r'<>:"/\|?*')
    assert len(name) > len(ext)


def test_a_recording_split_by_obs_lists_every_part_in_order(tmp_path: Path) -> None:
    start = time.time()
    older = tmp_path / "yesterday.mkv"
    parts = [
        tmp_path / f"{name}.mkv"
        for name in ("2026-05-01 10-59-58", "2026-05-01 11-00-00 (2)", "2026-05-01 11-00-00")
    ]
    for index, part in enumerate([older, *parts]):
        part.write_bytes(b"media")
        os.utime(part, (start + index, start + index))
    exclude = {normalized_media_path(older)}
    (tmp_path / "game capture.mp4").write_bytes(b"another program")

    assert split_recording_parts(str(parts[-1]), str(parts[0]), tmp_path, start, exclude) == parts


def test_one_recording_is_not_reported_as_split(tmp_path: Path) -> None:
    start = time.time()
    original = tmp_path / "talk.mkv"
    converted = tmp_path / "talk.mp4"
    for path in (original, converted):
        path.write_bytes(b"media")

    assert split_recording_parts(str(converted), str(original), tmp_path, start, set()) == []
    assert split_recording_parts(str(original), str(original), tmp_path, start, set()) == []
    assert split_recording_parts(str(original), None, tmp_path, start, set()) == []


def test_another_programs_video_is_listed_and_does_not_fail_the_recording(tmp_path: Path) -> None:
    start = time.time()
    recording = tmp_path / "2026-05-01 10-59-58.mkv"
    other = tmp_path / "game capture.mp4"
    for path in (recording, other):
        path.write_bytes(b"media")

    assert split_recording_parts(str(recording), str(other), tmp_path, start, set()) == []
    assert other_new_media(str(recording), tmp_path, start, set()) == [other]
    assert other_new_media(str(recording), tmp_path, start, {normalized_media_path(other)}) == []
