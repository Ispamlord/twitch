import numpy as np
import torch

from video_highlight.core.entities import VideoSegment

from .reader import VideoReader


class FrameSampler:
    """Sample timestamps at bin centres; return unnormalized RGB in [0, 1]."""

    def __init__(self, count: int = 16, size: int = 224):
        if count < 1 or size < 1:
            raise ValueError("count and size must be positive")
        self.count, self.size = count, size

    def sample(self, reader: VideoReader, segment: VideoSegment) -> torch.Tensor:
        times = segment.start + (np.arange(self.count) + 0.5) * segment.duration / self.count
        frames = np.stack([reader.frame_at(float(t), self.size) for t in times])
        return torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255)
