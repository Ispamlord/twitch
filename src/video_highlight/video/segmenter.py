from collections.abc import Iterator

from video_highlight.core.config import VideoConfig
from video_highlight.core.entities import VideoMetadata, VideoSegment


class VideoSegmenter:
    """Generate bounded sliding windows, including an eligible short tail."""

    def __init__(self, config: VideoConfig):
        self.config = config

    def split(self, metadata: VideoMetadata) -> Iterator[VideoSegment]:
        index = 0
        while index * self.config.stride < metadata.duration:
            start = index * self.config.stride
            end = min(start + self.config.segment_duration, metadata.duration)
            if end - start + 1e-9 < self.config.min_segment_duration:
                break
            yield VideoSegment(
                segment_id=f"{metadata.video_id}:{start:.9f}:{end:.9f}",
                video_id=metadata.video_id,
                start=start,
                end=end,
                source=metadata.path,
            )
            index += 1
