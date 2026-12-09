"""Streaming min/max audio envelope with bounded RAM and content-addressed cache."""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path
from threading import Event

import numpy as np

from video_highlight.core.entities import VideoMetadata
from video_highlight.core.interfaces import check_cancel


def extract_waveform(
    metadata: VideoMetadata, cache_dir: Path, ffmpeg: str = "ffmpeg", cancel: Event | None = None
) -> dict:
    """Downsample actual decoded PCM into <=200000 min/max bins; never invent audio."""
    if not metadata.has_audio:
        return {"duration": metadata.duration, "min": [], "max": []}
    rate = 8000
    bucket = max(400, int(np.ceil(metadata.duration * rate / 200000)))
    key = hashlib.sha256(f"{metadata.video_id}:{rate}:{bucket}:minmax-v2".encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            return {
                "duration": metadata.duration,
                "bin_seconds": bucket / rate,
                "min": archive["low"],
                "max": archive["high"],
            }
    lows, highs = [], []
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(metadata.path),
                "-vn",
                "-t",
                str(metadata.duration),
                "-af",
                "aresample=async=1:first_pts=0",
                "-ac",
                "1",
                "-ar",
                str(rate),
                "-f",
                "f32le",
                "pipe:1",
            ],
            stdout=subprocess.PIPE,
            stderr=errors,
        )
        try:
            while True:
                check_cancel(cancel)
                chunk = process.stdout.read(bucket * 4)
                if not chunk:
                    break
                samples = np.frombuffer(chunk, dtype="<f4")
                lows.append(float(samples.min()))
                highs.append(float(samples.max()))
            if process.wait() != 0:
                errors.seek(0)
                raise RuntimeError(errors.read().decode(errors="replace"))
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()
            process.stdout.close()
    low, high = np.array(lows, dtype=np.float32), np.array(highs, dtype=np.float32)
    fd, temporary = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, low=low, high=high)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"duration": metadata.duration, "bin_seconds": bucket / rate, "min": low, "max": high}
