import pytest
import torch
from torch.utils.data import TensorDataset

from video_highlight.core.config import AppConfig
from video_highlight.training.trainer import Trainer, seed_everything


class TinyTestModel(torch.nn.Module):
    """Test-only model for precise optimizer/resume checks, never a product predictor."""

    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(3, 8), torch.nn.Dropout(0.2), torch.nn.Linear(8, 1)
        )

    def forward(self, frames):
        return self.layers(frames).squeeze(-1)


def test_resume_matches_continuous_run(tmp_path):
    seed_everything(42)
    dataset = TensorDataset(torch.randn(7, 3), torch.rand(7))
    config = AppConfig.model_validate(
        {
            "runtime": {"device": "cpu"},
            "training": {"epochs": 2, "batch_size": 2, "gradient_accumulation_steps": 2},
        }
    )
    seed_everything(42)
    continuous = TinyTestModel()
    expected = Trainer(continuous, config).fit(dataset, dataset, tmp_path / "continuous")
    seed_everything(42)
    resumed = TinyTestModel()
    config.training.epochs = 1
    Trainer(resumed, config).fit(dataset, dataset, tmp_path / "resumed")
    config.training.epochs = 2
    actual = Trainer(resumed, config).fit(
        dataset, dataset, tmp_path / "resumed", resume=tmp_path / "resumed/last.pt"
    )
    assert actual == expected
    for a, b in zip(continuous.parameters(), resumed.parameters(), strict=True):
        assert torch.equal(a, b)


def test_accumulation_matches_large_batch(tmp_path):
    seed_everything(13)
    data = TensorDataset(torch.randn(7, 3), torch.rand(7))
    config = AppConfig.model_validate(
        {
            "runtime": {"device": "cpu"},
            "training": {"epochs": 1, "batch_size": 2, "gradient_accumulation_steps": 3},
        }
    )
    seed_everything(42)
    small = torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Flatten(0))
    large = torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Flatten(0))
    large.load_state_dict(small.state_dict())
    Trainer(small, config).fit(data, data, tmp_path / "small")
    config.training.batch_size = 6
    config.training.gradient_accumulation_steps = 1
    Trainer(large, config).fit(data, data, tmp_path / "large")
    for a, b in zip(small.parameters(), large.parameters(), strict=True):
        assert torch.allclose(a, b, atol=1e-7)


def test_unknown_device_fails():
    from video_highlight.core.device import resolve_device

    with pytest.raises(ValueError):
        resolve_device("cuda:9999")
