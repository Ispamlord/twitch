from collections.abc import Callable

from video_highlight.core.config import ModelConfig

from .base import BaseHighlightModel
from .resnet_lstm import ResNetLSTM


class ModelRegistry:
    """Explicit registration; unfinished architectures are not advertised."""

    def __init__(self):
        self._factories: dict[str, Callable[..., BaseHighlightModel]] = {}

    def register(self, name: str, factory: Callable[..., BaseHighlightModel]) -> None:
        if name in self._factories:
            raise ValueError(f"Duplicate architecture: {name}")
        self._factories[name] = factory

    def create(self, name: str, config: ModelConfig, **kwargs) -> BaseHighlightModel:
        if name not in self._factories:
            raise ValueError(f"Unknown architecture {name!r}; available: {self.names()}")
        return self._factories[name](config, **kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)


def default_registry() -> ModelRegistry:
    registry = ModelRegistry()
    registry.register("resnet_lstm", ResNetLSTM)
    return registry
