import json
import subprocess
from pathlib import Path
from threading import Event

import pytest
import torch

from video_highlight.cli.commands import main
from video_highlight.core.config import AppConfig
from video_highlight.core.interfaces import CancelledError
from video_highlight.datasets.custom import CustomDataset, prepare_dataset
from video_highlight.evaluation.benchmark import benchmark
from video_highlight.inference.pipeline import InferencePipeline
from video_highlight.models.registry import default_registry
from video_highlight.storage.json_store import save_json
from video_highlight.training.checkpoint import load_model
from video_highlight.training.trainer import Trainer, seed_everything
from video_highlight.video.audio_extractor import AudioExtractor
from video_highlight.video.exporter import export_clip
from video_highlight.video.metadata import probe

pytestmark = pytest.mark.integration


def create_video(path, ffmpeg, color):
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=64x48:r=8:d=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )


def test_full_training_inference_export_resume(tmp_path, media_tools, monkeypatch):
    import os

    monkeypatch.setenv(
        "PATH", str(Path(media_tools["ffmpeg"]).parent) + os.pathsep + os.environ["PATH"]
    )
    config = AppConfig.model_validate(
        {
            "runtime": {**media_tools, "device": "cpu", "batch_size": 2},
            "video": {
                "segment_duration": 1,
                "stride": 1,
                "frames_per_segment": 2,
                "image_size": 32,
            },
            "model": {"pretrained": False, "hidden_size": 8, "num_layers": 1, "dropout": 0},
            "training": {"epochs": 1, "batch_size": 2},
            "highlights": {
                "score_threshold": 0,
                "min_duration": 0.5,
                "max_duration": 2,
                "padding_before": 0,
                "padding_after": 0,
            },
            "storage": {"cache_dir": str(tmp_path / "cache")},
        }
    )
    records = []
    for i, color in enumerate(("red", "green", "blue")):
        video = tmp_path / f"video{i}.mp4"
        create_video(video, media_tools["ffmpeg"], color)
        records.append(
            {
                "video_id": str(i),
                "video_path": str(video),
                "fully_annotated": True,
                "annotations": [{"start": 0, "end": 1, "importance": 4}],
            }
        )
    save_json(tmp_path / "manifest.json", {"records": records})
    prepared_path = tmp_path / "prepared.json"
    prepared = prepare_dataset(tmp_path / "manifest.json", prepared_path, config)
    provenance = {key: prepared[key] for key in ("dataset_hash", "split_id")}
    train, val = (
        CustomDataset(prepared, "train", config),
        CustomDataset(prepared, "validation", config),
    )
    seed_everything(42)
    model = default_registry().create(config.model.name, config.model)
    before = model.head[1].weight.detach().clone()
    history = Trainer(model, config).fit(train, val, tmp_path / "run", provenance=provenance)
    assert len(history) == 1 and not torch.equal(before, model.head[1].weight)
    loaded, saved, payload = load_model(tmp_path / "run/best.pt")
    assert payload["trained_for_highlights"]
    model.eval()
    loaded.eval()
    frames = train[0][0].unsqueeze(0)
    with torch.no_grad():
        assert torch.allclose(model(frames), loaded(frames))
    video = Path(records[0]["video_path"])
    audio = AudioExtractor(media_tools["ffmpeg"]).extract(video, 0, 1)
    assert 15900 <= len(audio) <= 16100
    output = tmp_path / "predictions.json"
    result = InferencePipeline(loaded, config, True).analyze(video, output)
    assert len(result["predictions"]) == 2
    repeated = InferencePipeline(loaded, config, True).analyze(video, output)
    assert repeated["predictions"] == result["predictions"]
    assert output.with_suffix(".csv").exists()
    clip = export_clip(video, tmp_path / "clip.mp4", 0.25, 1.25, media_tools["ffmpeg"])
    assert probe(clip, media_tools["ffprobe"]).duration == pytest.approx(1, abs=0.15)
    config.training.epochs = 2
    history = Trainer(loaded, config).fit(
        train, val, tmp_path / "run", resume=tmp_path / "run/last.pt", provenance=provenance
    )
    assert len(history) == 2
    rows = benchmark(
        [tmp_path / "run/best.pt", tmp_path / "run/last.pt"],
        prepared_path,
        tmp_path / "reports",
        "cpu",
    )
    assert len(rows) == 2
    assert json.loads((tmp_path / "reports/comparison.json").read_text())[0]["dataset_hash"]
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        InferencePipeline(loaded, config).analyze(video, tmp_path / "cancelled.json", cancel)
    assert not (tmp_path / "cancelled.json").exists()
    assert main(["analyze", "--video", str(video)]) == 1
    assert (
        main(
            [
                "analyze",
                "--video",
                str(video),
                "--checkpoint",
                str(tmp_path / "run/best.pt"),
                "--output",
                str(tmp_path / "cli.json"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "export",
                "--predictions",
                str(tmp_path / "cli.json"),
                "--output",
                str(tmp_path / "cli-clips"),
            ]
        )
        == 0
    )
    assert (tmp_path / "cli.png").exists()


def test_silent_video_and_bad_media(tmp_path, media_tools):
    from video_highlight.video.frame_sampler import FrameSampler
    from video_highlight.video.reader import VideoReader
    from video_highlight.video.segmenter import VideoSegmenter

    video = tmp_path / "silent.mp4"
    subprocess.run(
        [
            media_tools["ffmpeg"],
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=64x48:r=10:d=1",
            "-c:v",
            "libx264",
            str(video),
        ],
        check=True,
    )
    reader = VideoReader(video, media_tools["ffprobe"], media_tools["ffmpeg"])
    assert not reader.metadata.has_audio
    config = AppConfig()
    segment = next(VideoSegmenter(config.video).split(reader.metadata))
    frames = FrameSampler(2, 32).sample(reader, segment)
    assert frames.shape == (2, 3, 32, 32)
    with reader:
        assert len(list(reader.frames())) == 10
    assert not reader.capture.isOpened()
    broken = tmp_path / "bad.mp4"
    broken.write_bytes(b"not a video")
    with pytest.raises(subprocess.CalledProcessError):
        probe(broken, media_tools["ffprobe"])
