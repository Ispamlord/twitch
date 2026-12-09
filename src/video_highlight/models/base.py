"""Model contract shared by training and inference."""

from abc import ABC, abstractmethod

import torch
from torch import nn


class BaseHighlightModel(nn.Module, ABC):
    """forward returns one logit per segment, never a probability."""

    @abstractmethod
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """Convert B,T,C,H,W RGB tensors to temporal features."""

    @abstractmethod
    def score_features(self, features: torch.Tensor) -> torch.Tensor:
        """Return B logits from temporal features."""

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.score_features(self.encode(frames))
