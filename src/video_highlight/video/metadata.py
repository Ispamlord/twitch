"""FFprobe metadata and content-based video identity."""

import hashlib
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from video_highlight.core.entities import VideoMetadata


def content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path: Path, ffprobe: str = "ffprobe") -> VideoMetadata:
    """Read streams without loading media into RAM."""
    path = path.resolve(strict=True)
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True,
        check=True,
    )
    info = json.loads(result.stdout)
    video = next((s for s in info["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise ValueError(f"No video stream: {path}")
    audio = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    rate = video.get("avg_frame_rate", "0/1")
    if rate in ("0/0", "0/1"):
        rate = video["r_frame_rate"]
    return VideoMetadata(
        video_id=content_hash(path),
        path=path,
        duration=float(info["format"].get("duration", video.get("duration", 0))),
        width=video["width"],
        height=video["height"],
        fps=float(Fraction(rate)),
        codec=video["codec_name"],
        has_audio=audio is not None,
        sample_rate=int(audio["sample_rate"]) if audio else None,
    )
