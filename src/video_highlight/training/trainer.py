"""Common trainer for segment-logit models, with reproducible epoch-boundary resume."""

import math
import random
import time
from pathlib import Path
from threading import Event

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from video_highlight.core.config import AppConfig
from video_highlight.core.device import resolve_device
from video_highlight.core.interfaces import Progress, check_cancel
from video_highlight.storage.json_store import save_json

from .checkpoint import load_checkpoint, save_checkpoint


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    """Train on raw frames, so fine-tuned encoders never consume stale feature caches."""

    def __init__(self, model: nn.Module, config: AppConfig):
        self.model, self.config = model, config

    def fit(
        self,
        train_dataset,
        validation_dataset,
        output: Path,
        resume: Path | None = None,
        provenance: dict | None = None,
        cancel: Event | None = None,
        progress: Progress | None = None,
    ) -> list[dict]:
        cfg = self.config.training
        device = resolve_device(self.config.runtime.device)
        seed_everything(self.config.runtime.seed)
        self.model.to(device)
        optimizer = torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
        amp = cfg.mixed_precision and device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        loss_fn = {"bce": nn.BCEWithLogitsLoss(), "mse": nn.MSELoss(), "huber": nn.HuberLoss()}[
            cfg.loss
        ]
        train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)
        validation_loader = DataLoader(validation_dataset, batch_size=cfg.batch_size)
        start_epoch, best, bad_epochs, history = 0, math.inf, 0, []
        if resume:
            checkpoint = load_checkpoint(resume)
            saved = AppConfig.model_validate(checkpoint["config"])
            if (
                saved.model != self.config.model
                or saved.video != self.config.video
                or saved.training.model_dump(exclude={"epochs"})
                != cfg.model_dump(exclude={"epochs"})
                or saved.runtime.seed != self.config.runtime.seed
                or checkpoint["provenance"] != (provenance or {})
            ):
                raise ValueError("Resume configuration or dataset/split differs from checkpoint")
            self.model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch, best = checkpoint["epoch"] + 1, checkpoint["best"]
            bad_epochs, history = checkpoint["bad_epochs"], checkpoint["history"]
            torch.set_rng_state(checkpoint["torch_rng"])
            random.setstate(checkpoint["python_rng"])
            state = checkpoint["numpy_rng"]
            np.random.set_state((state[0], np.array(state[1], dtype=np.uint32), *state[2:]))
            if device.type == "cuda" and checkpoint["cuda_rng"]:
                torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        output.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        for epoch in range(start_epoch, cfg.epochs):
            check_cancel(cancel)
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            train_sum = 0.0
            for index, (frames, targets) in enumerate(train_loader):
                check_cancel(cancel)
                frames, targets = frames.to(device), targets.to(device)
                with torch.autocast(device_type=device.type, enabled=amp):
                    logits = self.model(frames)
                    loss = loss_fn(logits if cfg.loss == "bce" else logits.sigmoid(), targets)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                # Weight by actual example count, including a short final microbatch.
                group_start = (
                    index // cfg.gradient_accumulation_steps
                ) * cfg.gradient_accumulation_steps
                group_end = min(group_start + cfg.gradient_accumulation_steps, len(train_loader))
                group_samples = (
                    min(group_end * cfg.batch_size, len(train_dataset))
                    - group_start * cfg.batch_size
                )
                scaler.scale(loss * len(targets) / group_samples).backward()
                if index + 1 == group_end:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), cfg.gradient_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                train_sum += loss.item() * len(targets)
            self.model.eval()
            val_sum = 0.0
            with torch.inference_mode():
                for frames, targets in validation_loader:
                    check_cancel(cancel)
                    targets = targets.to(device)
                    logits = self.model(frames.to(device))
                    loss = loss_fn(logits if cfg.loss == "bce" else logits.sigmoid(), targets)
                    val_sum += loss.item() * len(targets)
            val_loss = val_sum / len(validation_dataset)
            if not math.isfinite(val_loss):
                raise ValueError("Non-finite validation loss")
            scheduler.step(val_loss)
            improved = val_loss < best
            best, bad_epochs = (val_loss, 0) if improved else (best, bad_epochs + 1)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_sum / len(train_dataset),
                    "validation_loss": val_loss,
                }
            )
            numpy_state = np.random.get_state()
            payload = {
                "schema_version": 1,
                "model": self.model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "best": best,
                "bad_epochs": bad_epochs,
                "history": history,
                "config": self.config.model_dump(mode="json"),
                "architecture": self.config.model.name,
                "pretrained_weights": "IMAGENET1K_V1" if self.config.model.pretrained else None,
                "trained_for_highlights": True,
                "provenance": provenance or {},
                "torch_rng": torch.get_rng_state(),
                "python_rng": random.getstate(),
                "numpy_rng": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "training_seconds": time.perf_counter() - started,
            }
            save_checkpoint(output / "last.pt", payload)
            if improved:
                save_checkpoint(output / "best.pt", payload)
            save_json(output / "history.json", history)
            if progress:
                progress(epoch + 1, cfg.epochs)
            if bad_epochs >= cfg.early_stopping_patience:
                break
        return history
