import math

from video_highlight.core.config import HighlightConfig
from video_highlight.core.entities import Highlight, SegmentPrediction


class HighlightSelector:
    """Threshold, pad, union, split, then apply count and duration budgets."""

    def __init__(self, config: HighlightConfig):
        self.config = config

    def select(
        self, predictions: list[SegmentPrediction], video_id: str, duration: float
    ) -> list[Highlight]:
        cfg = self.config
        selected = sorted(
            (p for p in predictions if p.score >= cfg.score_threshold), key=lambda p: p.start
        )
        merged: list[Highlight] = []
        for prediction in selected:
            start = max(0, prediction.start - cfg.padding_before)
            end = min(duration, prediction.end + cfg.padding_after)
            if end <= start:
                continue
            if merged and start <= merged[-1].end + cfg.merge_gap:
                merged[-1].end = max(end, merged[-1].end)
                merged[-1].score = max(merged[-1].score, prediction.score)
                merged[-1].segment_ids.append(prediction.segment_id)
            else:
                merged.append(
                    Highlight(
                        video_id=video_id,
                        start=start,
                        end=end,
                        score=prediction.score,
                        segment_ids=[prediction.segment_id],
                    )
                )
        chunks = []
        for interval in merged:
            count = math.ceil(interval.duration / cfg.max_duration)
            length = interval.duration / count
            if length < cfg.min_duration:
                # A remainder may be impossible to keep within both min and max.
                # Preserve legal full clips instead of discarding the whole event.
                count = math.floor(interval.duration / cfg.min_duration)
                if count == 0:
                    continue
                length = min(cfg.max_duration, interval.duration / count)
            for index in range(count):
                chunks.append(
                    interval.model_copy(
                        update={
                            "start": interval.start + index * length,
                            "end": interval.start + (index + 1) * length,
                        }
                    )
                )
        result = []
        remaining = cfg.total_duration if cfg.total_duration is not None else math.inf
        for interval in sorted(chunks, key=lambda h: (-h.score, h.start)):
            if cfg.top_n is not None and len(result) >= cfg.top_n:
                break
            length = min(interval.duration, remaining)
            if length < cfg.min_duration:
                continue
            result.append(interval.model_copy(update={"end": interval.start + length}))
            remaining -= length
        return sorted(result, key=lambda h: h.start)
