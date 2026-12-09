import subprocess
from pathlib import Path


def export_clip(
    source: Path, destination: Path, start: float, end: float, ffmpeg: str = "ffmpeg"
) -> Path:
    """Re-encode for accurate boundaries; optional audio is preserved."""
    if start < 0 or end <= start:
        raise ValueError("Invalid export interval")
    if source.resolve() == destination.resolve():
        raise ValueError("Cannot overwrite source video")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-n",
            "-ss",
            str(start),
            "-i",
            str(source),
            "-t",
            str(end - start),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
        capture_output=True,
    )
    return destination
