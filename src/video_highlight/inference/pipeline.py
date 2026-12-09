"""Bounded-batch inference independent of CLI and GUI."""

import logging
import time
from pathlib import Path
from threading import Event

import pandas as pd
import torch

from video_highlight.core.config import AppConfig
from video_highlight.core.device import resolve_device
from video_highlight.core.entities import SegmentPrediction
from video_highlight.core.interfaces import Progress, check_cancel
from video_highlight.features.cache import FeatureCache, weights_hash
from video_highlight.models.resnet_lstm import ResNetLSTM
from video_highlight.storage.json_store import save_json
from video_highlight.video.frame_sampler import FrameSampler
from video_highlight.video.reader import VideoReader
from video_highlight.video.segmenter import VideoSegmenter

from .highlight_selector import HighlightSelector
from .smoothing import smooth_scores


class InferencePipeline:
    """Run a neural model; untrained heads are explicitly marked in every result."""

    def __init__(self, model: ResNetLSTM, config: AppConfig, trained: bool = False):
        self.model, self.config, self.trained = model, config, trained

    def analyze(
        self,
        video: Path,
        output: Path,
        cancel: Event | None = None,
        progress: Progress | None = None,
    ) -> dict:
        cfg = self.config
        device = resolve_device(cfg.runtime.device)
        self.model.to(device).eval()
        if not self.trained:
            logging.getLogger(__name__).warning(
                "UNTRAINED highlight head: scores are not meaningful"
            )
        version = weights_hash(self.model)
        encoder_version = weights_hash(self.model.encoder)
        cache = FeatureCache(cfg.storage.cache_dir)
        reader = VideoReader(video, cfg.runtime.ffprobe, cfg.runtime.ffmpeg)
        segments = list(VideoSegmenter(cfg.video).split(reader.metadata))
        sampler = FrameSampler(cfg.video.frames_per_segment, cfg.video.image_size)
        predictions = []
        started = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(segments), cfg.runtime.batch_size):
                check_cancel(cancel)
                batch = segments[offset : offset + cfg.runtime.batch_size]
                features = []
                for segment in batch:
                    check_cancel(cancel)
                    key = cache.key(
                        video_id=reader.metadata.video_id,
                        start=segment.start,
                        end=segment.end,
                        architecture=cfg.model.name,
                        weights=encoder_version,
                        preprocessing={
                            "video": cfg.video.model_dump(),
                            "normalization": "imagenet-v1-letterbox",
                        },
                        shape=[cfg.video.frames_per_segment, 512],
                    )
                    feature = cache.get(key)
                    if feature is None:
                        frames = sampler.sample(reader, segment).unsqueeze(0).to(device)
                        feature = self.model.encode(frames)[0].cpu()
                        cache.put(key, feature)
                    cache.record_source(key, segment.video_id)
                    if feature.shape != (cfg.video.frames_per_segment, 512):
                        raise ValueError("Cached feature shape mismatch")
                    features.append(feature)
                scores = self.model.score_features(torch.stack(features).to(device)).sigmoid().cpu()
                for segment, score in zip(batch, scores, strict=True):
                    predictions.append(
                        SegmentPrediction(
                            segment_id=segment.segment_id,
                            start=segment.start,
                            end=segment.end,
                            score=float(score),
                            model_id=cfg.model.name,
                            model_version=version,
                        )
                    )
                if progress:
                    progress(len(predictions), len(segments))
        raw_scores = [p.score for p in predictions]
        for prediction, score in zip(
            predictions, smooth_scores(raw_scores, cfg.highlights.smoothing_window), strict=True
        ):
            prediction.score = score
        highlights = HighlightSelector(cfg.highlights).select(
            predictions, reader.metadata.video_id, reader.metadata.duration
        )
        result = {
            "schema_version": 1,
            "metadata": reader.metadata.model_dump(mode="json"),
            "trained_for_highlights": self.trained,
            "warning": None if self.trained else "UNTRAINED: not reliable highlight scores",
            "config": cfg.model_dump(mode="json"),
            "raw_scores": raw_scores,
            "predictions": [p.model_dump(mode="json") for p in predictions],
            "highlights": [h.model_dump(mode="json") for h in highlights],
            "analysis_seconds": time.perf_counter() - started,
        }
        check_cancel(cancel)
        save_json(output, result)
        pd.DataFrame(result["predictions"]).to_csv(output.with_suffix(".csv"), index=False)
        return result
