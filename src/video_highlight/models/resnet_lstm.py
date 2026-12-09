import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from video_highlight.core.config import ModelConfig

from .base import BaseHighlightModel


class ResNetLSTM(BaseHighlightModel):
    """ImageNet ResNet18 frame embeddings followed by a temporal LSTM."""

    def __init__(self, config: ModelConfig, load_pretrained: bool = True):
        super().__init__()
        self.config = config
        weights = ResNet18_Weights.IMAGENET1K_V1 if config.pretrained and load_pretrained else None
        self.encoder = resnet18(weights=weights)
        self.encoder.fc = nn.Identity()
        self.temporal = nn.LSTM(
            512,
            config.hidden_size,
            config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0,
        )
        self.head = nn.Sequential(
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size * (2 if config.bidirectional else 1), 1),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.freeze_encoder(config.freeze_encoder)

    def freeze_encoder(self, frozen: bool = True) -> None:
        """Freeze parameters and BatchNorm statistics together."""
        self.encoder.requires_grad_(not frozen)
        self.encoder.train(self.training and not frozen)

    def unfreeze_layers(self, prefixes: list[str]) -> None:
        """Selectively enable named encoder layers for fine tuning."""
        names = dict(self.encoder.named_parameters())
        for prefix in prefixes:
            matching = [p for name, p in names.items() if name.startswith(prefix)]
            if not matching:
                raise ValueError(f"Unknown encoder prefix: {prefix}")
            for parameter in matching:
                parameter.requires_grad_(True)

    @property
    def encoder_frozen(self) -> bool:
        return not any(p.requires_grad for p in self.encoder.parameters())

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen blocks' running statistics immutable during head training.
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d) and not any(
                p.requires_grad for p in module.parameters()
            ):
                module.eval()
        return self

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        batch, time, channels, height, width = frames.shape
        normalized = (frames.reshape(-1, channels, height, width) - self.mean) / self.std
        return self.encoder(normalized).reshape(batch, time, 512)

    def score_features(self, features: torch.Tensor) -> torch.Tensor:
        output, _ = self.temporal(features)
        return self.head(output.mean(dim=1)).squeeze(-1)
