"""Real Qt FFmpeg backend tests: measure playback, not just requested rate values."""

import os
import subprocess
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
from PySide6.QtTest import QTest

from video_highlight.video.playback_controller import PlaybackController


def wait_for(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(20)
    assert predicate(), "Qt media condition timed out"


def test_actual_four_playback_rates_and_paused_seek(qt_app, tmp_path, media_tools):
    video = tmp_path / "rates.mp4"
    subprocess.run(
        [
            media_tools["ffmpeg"],
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=96x64:r=30:d=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=30",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(video),
        ],
        check=True,
    )
    controller = PlaybackController()
    sink = QVideoSink()
    controller.player.setVideoSink(sink)
    frames = []
    sink.videoFrameChanged.connect(
        lambda frame: frames.append(frame.startTime()) if frame.isValid() else None
    )
    controller.open(video)
    wait_for(lambda: controller.duration > 29 and not controller.restore_pending)
    measurements = {}
    for speed in (0.5, 1, 2, 4):
        controller.player.pause()
        controller.seek(2)
        controller.set_rate(speed)
        assert controller.position == pytest.approx(2, abs=0.1)
        controller.player.play()
        wait_for(lambda: controller.position > 2.15)
        start_position, start_wall = controller.position, time.monotonic()
        frame_count = len(frames)
        QTest.qWait(1000)
        observed = (controller.position - start_position) / (time.monotonic() - start_wall)
        measurements[str(speed)] = observed
        assert observed == pytest.approx(speed, rel=0.22, abs=0.12)
        assert len(frames) > frame_count + 3
        controller.player.pause()
        controller.seek(15)
        wait_for(lambda: frames and abs(frames[-1] / 1e6 - 15) < 0.15)
        assert controller.player.playbackRate() == speed
        assert controller.player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    from pathlib import Path

    from video_highlight.storage.json_store import save_json

    save_json(Path("artifacts/playback-rates.json"), measurements)
    controller.close()


def test_three_hour_video_seek(qt_app, tmp_path, media_tools):
    video = tmp_path / "three-hours.mp4"
    subprocess.run(
        [
            media_tools["ffmpeg"],
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=32x32:r=1:d=10800",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "10",
            str(video),
        ],
        check=True,
    )
    controller = PlaybackController()
    sink = QVideoSink()
    controller.player.setVideoSink(sink)
    frames = []
    sink.videoFrameChanged.connect(
        lambda frame: frames.append(frame.startTime()) if frame.isValid() else None
    )
    controller.open(video)
    wait_for(lambda: controller.duration >= 10800 and not controller.restore_pending)
    controller.player.play()
    wait_for(lambda: bool(frames))
    controller.player.pause()
    controller.seek(10790)
    wait_for(lambda: frames[-1] >= 10789 * 1000000)
    assert controller.position == pytest.approx(10790, abs=1)
    controller.seek(-100)
    assert controller.position == 0
    controller.close()
