"""Bounded sequential OpenCV reader and timestamp-based FFmpeg access."""

import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .metadata import probe


class VideoReader:
    """Own and reliably release a local video decoder."""

    def __init__(self, path: Path, ffprobe: str = "ffprobe", ffmpeg: str = "ffmpeg"):
        self.metadata = probe(path, ffprobe)
        self.ffmpeg = ffmpeg
        self.capture = None

    def __enter__(self):
        self.capture = cv2.VideoCapture(str(self.metadata.path))
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"Cannot decode {self.metadata.path}")
        return self

    @classmethod
    def from_metadata(cls, metadata, ffmpeg: str = "ffmpeg"):
        """Use metadata validated at dataset preparation, without rehashing each sample."""
        reader = cls.__new__(cls)
        reader.metadata = metadata
        reader.ffmpeg = ffmpeg
        reader.capture = None
        return reader

    def __exit__(self, *_):
        if self.capture is not None:
            self.capture.release()

    def frames(self) -> Iterator[tuple[float, np.ndarray]]:
        """Yield decoded RGB frames and decoder timestamps (seconds)."""
        if self.capture is None:
            raise RuntimeError("Use VideoReader as a context manager")
        while True:
            ok, frame = self.capture.read()
            if not ok:
                break
            yield (
                self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000,
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )

    def frame_at(self, timestamp: float, size: int = 224) -> np.ndarray:
        """Accurate timestamp seek, also for VFR; letterbox to preserve aspect ratio."""
        if not 0 <= timestamp < self.metadata.duration:
            raise ValueError("Frame timestamp outside video")
        filters = (
            f"scale={size}:{size}:force_original_aspect_ratio=decrease,"
            f"pad={size}:{size}:(ow-iw)/2:(oh-ih)/2"
        )
        result = subprocess.run(
            [
                self.ffmpeg,
                "-v",
                "error",
                "-ss",
                str(timestamp),
                "-i",
                str(self.metadata.path),
                "-frames:v",
                "1",
                "-vf",
                filters,
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        if len(result.stdout) != size * size * 3:
            raise ValueError(f"No decodable frame at {timestamp:.3f}s")
        return np.frombuffer(result.stdout, np.uint8).reshape(size, size, 3).copy()
