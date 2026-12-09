from pathlib import Path

import pytest
import torch
from pydantic import ValidationError

from video_highlight.core.config import AppConfig, HighlightConfig, ModelConfig, VideoConfig
from video_highlight.core.entities import SegmentPrediction, VideoMetadata
from video_highlight.datasets.annotations import VideoRecord, target_for_interval
from video_highlight.datasets.splitter import DatasetSplitter
from video_highlight.evaluation.metrics import classification_metrics
from video_highlight.evaluation.temporal_metrics import match_events, temporal_iou
from video_highlight.features.cache import FeatureCache
from video_highlight.inference.highlight_selector import HighlightSelector
from video_highlight.inference.smoothing import smooth_scores
from video_highlight.models.registry import default_registry
from video_highlight.video.segmenter import VideoSegmenter


def metadata(duration=5):
    return VideoMetadata(
        video_id="v",
        path=Path("v.mp4"),
        duration=duration,
        width=64,
        height=64,
        fps=25,
        codec="h264",
        has_audio=False,
    )


def test_segment_boundaries_and_tail():
    segments = list(VideoSegmenter(VideoConfig()).split(metadata(4.4)))
    assert [(s.start, s.end) for s in segments] == [(0, 2), (2, 4)]
    segments = list(VideoSegmenter(VideoConfig(stride=1)).split(metadata(2.5)))
    assert [(s.start, s.end) for s in segments] == [(0, 2), (1, 2.5), (2, 2.5)]


@pytest.mark.parametrize(
    "value",
    [
        {"video": {"stride": 0}},
        {"typo": 1},
        {"highlights": {"min_duration": 10, "max_duration": 1}},
        {"video": {"segment_duration": float("nan")}},
    ],
)
def test_invalid_config(value):
    with pytest.raises(ValidationError):
        AppConfig.model_validate(value)


def test_json_roundtrip():
    value = metadata()
    assert VideoMetadata.model_validate_json(value.model_dump_json()) == value


def test_smoothing():
    assert smooth_scores([0, 1, 0], 3) == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert len(smooth_scores([0.2], 10)) == 1
    with pytest.raises(ValueError):
        smooth_scores([float("nan")])


def test_selector_union_split_budget():
    predictions = [
        SegmentPrediction(
            segment_id=str(i), start=i, end=i + 2, score=0.9, model_id="test", model_version="1"
        )
        for i in range(8)
    ]
    selector = HighlightSelector(
        HighlightConfig(
            min_duration=1, max_duration=3, padding_before=1, padding_after=1, total_duration=7
        )
    )
    result = selector.select(predictions, "v", 10)
    assert all(0 <= h.start < h.end <= 10 and h.duration <= 3 for h in result)
    assert sum(h.duration for h in result) <= 7
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))


def test_annotations_do_not_invent_negatives():
    record = VideoRecord(
        video_id="v", video_path="v.mp4", annotations=[{"start": 0, "end": 1, "importance": 4}]
    )
    assert target_for_interval(record, 0, 1) == 1
    assert target_for_interval(record, 0, 2) is None
    record.fully_annotated = True
    assert target_for_interval(record, 0, 2) == 0.5


def test_long_event_not_discarded_for_short_remainder():
    prediction = SegmentPrediction(
        segment_id="a", start=0, end=6, score=1, model_id="test", model_version="1"
    )
    selector = HighlightSelector(
        HighlightConfig(min_duration=4, max_duration=5, padding_before=0, padding_after=0)
    )
    selected = selector.select([prediction], "v", 6)
    assert len(selected) == 1 and selected[0].duration == 5


def test_group_split_has_no_leakage():
    records = [
        VideoRecord(video_id=str(i), video_path=f"{i}.mp4", group_id=str(i // 2)) for i in range(20)
    ]
    splits = DatasetSplitter().split(records)
    assert splits == DatasetSplitter().split(records)
    memberships = [{r.group_id for r in records if r.video_id in ids} for ids in splits.values()]
    assert not memberships[0] & memberships[1]
    assert not memberships[0] & memberships[2]
    assert not memberships[1] & memberships[2]


def test_cache_invalidation(tmp_path):
    cache = FeatureCache(tmp_path)
    kwargs = dict(
        video_id="v",
        start=0,
        end=2,
        architecture="resnet",
        weights="a",
        preprocessing={"size": 224},
        shape=[2, 512],
    )
    key = cache.key(**kwargs)
    value = torch.ones(2, 512)
    cache.put(key, value)
    assert torch.equal(cache.get(key), value)
    for changed in (
        {"weights": "b"},
        {"end": 3},
        {"preprocessing": {"size": 32}},
        {"shape": [3, 512]},
        {"video_id": "other"},
    ):
        assert cache.get(cache.key(**(kwargs | changed))) is None


def test_registry_and_frozen_batchnorm():
    registry = default_registry()
    model = registry.create("resnet_lstm", ModelConfig(pretrained=False, hidden_size=8))
    model.train()
    assert not model.encoder.bn1.training
    values = model(torch.zeros(2, 2, 3, 32, 32))
    assert values.shape == (2,)
    values.sum().backward()
    assert model.head[1].weight.grad is not None
    assert model.encoder.conv1.weight.grad is None
    with pytest.raises(ValueError):
        registry.create("missing", ModelConfig())


def test_metrics_and_one_to_one_matching():
    metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9])
    assert metrics["f1"] == metrics["roc_auc"] == 1
    assert classification_metrics([1, 1], [0.4, 0.9])["roc_auc"] is None
    assert temporal_iou((0, 2), (1, 3)) == pytest.approx(1 / 3)
    assert match_events([(0, 2, 1), (0, 2, 0.9)], [(0, 2)])["true_positives"] == 1
