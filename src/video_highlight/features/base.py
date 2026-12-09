from abc import ABC, abstractmethod

import torch


class BaseFeatureExtractor(ABC):
    """Batch feature extractor interface for additional modalities."""

    @abstractmethod
    def load(self) -> None:
        """Load parameters on the configured device."""

    @abstractmethod
    def extract(self, batch: torch.Tensor) -> torch.Tensor:
        """Extract a bounded batch of features."""

    @abstractmethod
    def get_feature_dim(self) -> int:
        """Return feature dimension."""

    @abstractmethod
    def get_model_id(self) -> str:
        """Return architecture and weights identity."""
