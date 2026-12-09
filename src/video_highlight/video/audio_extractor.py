import subprocess
from pathlib import Path

import numpy as np


class AudioExtractor:
    """Decode only the requested interval to mono float PCM."""

    def __init__(self, ffmpeg: str = "ffmpeg", sample_rate: int = 16000):
        self.ffmpeg, self.sample_rate = ffmpeg, sample_rate

    def extract(self, path: Path, start: float, end: float) -> np.ndarray:
        if start < 0 or end <= start:
            raise ValueError("Invalid audio interval")
        result = subprocess.run(
            [
                self.ffmpeg,
                "-v",
                "error",
                "-ss",
                str(start),
                "-i",
                str(path),
                "-t",
                str(end - start),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "-f",
                "f32le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return np.frombuffer(result.stdout, dtype="<f4").copy()
