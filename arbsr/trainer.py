# Copyright 2022 Dakewe Biotech Corporation. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import csv
import hashlib
import math
import random
import shutil
import time
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torch.nn import functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from torch.optim.swa_utils import AveragedModel
from torch.utils.data import DataLoader

from .checkpoint import atomic_path, capture_rng, load_model, read_checkpoint, restore_rng, save_checkpoint
from .config import Config
from .data import PairedDataset, TrainingDataset, sample_batch
from .evaluation import Scores, score_model
from .model import ArbSRRCAN
from .runtime import select_device


def _fingerprint(dataset: TrainingDataset, pairs: PairedDataset) -> str:
    """Identify ordered split contents and reject copies shared with validation."""
    digest = hashlib.sha256()
    validation = set()
    for split, paths in (("gt", pairs.gt), ("lr", pairs.lr), ("train", dataset.paths)):
        for path in paths:
            content = hashlib.sha256(path.read_bytes()).digest()
            if split == "train":
                if content in validation:
                    raise ValueError(f"Training image also occurs in evaluation: {path}")
            else:
                validation.add(content)
            digest.update(f"{split}/{path.name}\0".encode())
            digest.update(content)
    return digest.hexdigest()


def _settings(config: Config, device: torch.device, dataset: TrainingDataset, pairs: PairedDataset) -> dict[str, Any]:
    """Capture all trajectory settings except destination, logging and target epoch."""
    training = asdict(config.training)
    del training["epochs"], training["log_interval"]
    return {"training": training, "data": asdict(config.data), "device": str(device), "fingerprint": _fingerprint(dataset, pairs)}


def _check_progress(state: dict[str, Any], epochs: int, settings: dict[str, Any], parameters: dict[str, Any]) -> None:
    """Validate an epoch boundary before modifying the experiment directory."""
    required = {"epoch", "best_psnr", "best_ssim", "state_dict", "ema_state_dict", "optimizer", "scheduler"}
    if missing := required - state.keys():
        raise ValueError(f"Resume requires a training checkpoint. Missing {sorted(missing)}")
    epoch = state["epoch"]
    if type(epoch) is not int or not 0 < epoch < epochs:
        raise ValueError(f"Resume epoch {epoch} must be positive and below target {epochs}")
    for name in ("best_psnr", "best_ssim"):
        if type(state[name]) not in (int, float) or not math.isfinite(state[name]):
            raise ValueError(f"Invalid {name}")
    if state["scheduler"]["last_epoch"] != epoch:
        raise ValueError("Scheduler and checkpoint epochs differ")
    if "kind" not in state and not {"parameters", "settings", "rng", "history", "updates", "scaler"}.intersection(state):
        warnings.warn("Legacy resume lacks RNG, data identity, history and AMP state. Exact continuation is unavailable.", UserWarning, stacklevel=2)
        return
    if state.get("kind") != "arbsr.training.v1" or state.get("parameters") != parameters or state.get("settings") != settings:
        raise ValueError("Resume settings, model or data differ from the checkpoint")
    if type(state["updates"]) is not int or state["updates"] < 0 or state["updates"] != state["ema_state_dict"]["n_averaged"].item():
        raise ValueError("Invalid optimizer update count")
    history = state["history"]
    if not history or [row["epoch"] for row in history] != list(range(epoch - len(history) + 1, epoch + 1)):
        raise ValueError("Invalid training history")
    if not all(math.isfinite(row[name]) for row in history for name in ("loss", "psnr", "ssim", "learning_rate")):
        raise ValueError("Non-finite training history")
    if history[-1]["updates"] != state["updates"]:
        raise ValueError("Training history and update count differ")
    for name in ("psnr", "ssim"):
        best = max(0.0, *(row[name] for row in history))
        if state[f"best_{name}"] < best or (history[0]["epoch"] == 1 and state[f"best_{name}"] != best):
            raise ValueError(f"Inconsistent best_{name}")


def _save_epoch(output: Path, state: dict[str, Any], is_best: bool) -> None:
    """Publish the resumable snapshot before any derived files."""
    last = output / "last.pth.tar"
    save_checkpoint(last, state)
    destinations = [output / "epochs" / f"epoch_{state['epoch']}.pth.tar"]
    if is_best:
        destinations.append(output / "best.pth.tar")
    for path in destinations:
        with atomic_path(path) as temporary:
            shutil.copyfile(last, temporary)
    with atomic_path(output / "history.csv") as temporary, temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=state["history"][0].keys())
        writer.writeheader()
        writer.writerows(state["history"])


class Trainer:
    """Own one experiment's mutable components and epoch progress."""

    def __init__(self, config: Config, device: torch.device, initial_weights: Path | None, resume: Path | None):
        """Build and validate all components without creating output files."""
        self.config = config
        self.device = device
        self.output = Path(config.output)
        options = config.training
        self.pairs = PairedDataset(config.data.gt, config.data.lr)
        dataset = TrainingDataset(config.data.train, options.lr_size, options.scales)
        self.loader = DataLoader(
            dataset, batch_size=options.batch_size, shuffle=True, num_workers=options.workers, drop_last=True, pin_memory=device.type == "cuda"
        )
        if not len(self.loader):
            raise ValueError("Training requires at least one full batch")
        self.settings = _settings(config, device, dataset, self.pairs)
        self.parameters = asdict(config.model)
        self.model = (
            load_model(initial_weights, device, config.model, strict_config=True) if initial_weights else ArbSRRCAN(**self.parameters).to(device)
        )

        def average(previous: torch.Tensor, current: torch.Tensor, count: torch.Tensor | int) -> torch.Tensor:
            """Preserve the original recipe's coefficient on the current model."""
            return (1 - options.ema_decay) * previous + options.ema_decay * current

        self.ema = AveragedModel(self.model, avg_fn=average)
        self.optimizer = Adam(
            self.model.parameters(), lr=options.learning_rate, betas=options.betas, eps=options.eps, weight_decay=options.weight_decay
        )
        self.scheduler = StepLR(self.optimizer, options.step_size, options.gamma)
        self.scaler = torch.amp.GradScaler("cuda", enabled=options.amp and device.type == "cuda")
        self.history: list[dict[str, Any]] = []
        self.epoch = self.updates = 0
        self.best = Scores(0.0, 0.0)
        if resume:
            self._restore(read_checkpoint(resume))

    def _restore(self, state: dict[str, Any]) -> None:
        """Restore every available component and then the random streams."""
        _check_progress(state, self.config.training.epochs, self.settings, self.parameters)
        self.model.load_state_dict(state["state_dict"])
        self.ema.load_state_dict(state["ema_state_dict"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        options = self.config.training
        if self.scheduler.step_size != options.step_size or self.scheduler.gamma != options.gamma:
            raise ValueError("Incompatible StepLR settings")
        group = self.optimizer.param_groups[0]
        if (group["betas"], group["eps"], group["weight_decay"]) != (options.betas, options.eps, options.weight_decay):
            raise ValueError("Incompatible Adam settings")
        if self.scheduler.base_lrs != [options.learning_rate] or self.scheduler.get_last_lr() != [group["lr"]]:
            raise ValueError("Inconsistent learning rate")
        if "kind" in state:
            for parameter in self.model.parameters():
                moments = self.optimizer.state.get(parameter, {})
                if not state["updates"] and not moments:
                    continue
                if any(key not in moments or moments[key].shape != parameter.shape for key in ("exp_avg", "exp_avg_sq")):
                    raise ValueError("Invalid Adam moments")
                if moments["step"].item() != state["updates"]:
                    raise ValueError("Adam step and update count differ")
        self.epoch = state["epoch"]
        self.best = Scores(state["best_psnr"], state["best_ssim"])
        self.updates = int(self.ema.n_averaged.item())
        if "kind" in state:
            self.history = state["history"]
            self.scaler.load_state_dict(state["scaler"])
            restore_rng(state["rng"], self.device)

    def train_batch(self, gt: torch.Tensor) -> float:
        """Apply L1 loss and update the EMA only after a successful Adam step."""
        options = self.config.training
        lr, target, width, height = sample_batch(gt.to(self.device, non_blocking=True), options.lr_size, options.scales)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, enabled=self.scaler.is_enabled()):
            prediction = self.model(lr, width, height)
            loss = options.loss_weight * F.l1_loss(prediction, target)
        self.scaler.scale(loss).backward()
        before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() >= before:
            self.ema.update_parameters(self.model)
            self.updates += 1
        return loss.item()

    def train_epoch(self, writer: SummaryWriter) -> float:
        """Train one shuffled pass, keeping the original drop-last sampling."""
        self.model.train()
        total = 0.0
        for index, batch in enumerate(self.loader):
            loss = self.train_batch(batch["gt"])
            total += loss
            if index % self.config.training.log_interval == 0:
                writer.add_scalar("Train/Loss", loss, self.epoch * len(self.loader) + index + 1)
                print(f"Epoch {self.epoch + 1} [{index + 1}/{len(self.loader)}] L1 {loss:.6f}")
        return total / len(self.loader)

    def _snapshot(self) -> dict[str, Any]:
        """Collect the state at the end of a validated epoch."""
        return {
            "kind": "arbsr.training.v1",
            "architecture": "arbsr_rcan",
            "parameters": self.parameters,
            "settings": self.settings,
            "epoch": self.epoch,
            "updates": self.updates,
            "best_psnr": self.best.psnr,
            "best_ssim": self.best.ssim,
            "state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "rng": capture_rng(self.device),
            "history": self.history,
        }

    def fit(self) -> Path:
        """Select best only when both scores exceed their respective previous maxima."""
        # A rapid resume may otherwise reuse the same second-resolution event filename.
        with SummaryWriter(str(self.output / "logs"), filename_suffix=f".{time.time_ns()}") as writer:
            while self.epoch < self.config.training.epochs:
                learning_rate = self.optimizer.param_groups[0]["lr"]
                loss = self.train_epoch(writer)
                scores = score_model(self.model, self.pairs, self.config.data, self.device)
                self.scheduler.step()
                self.epoch += 1
                is_best = scores.psnr > self.best.psnr and scores.ssim > self.best.ssim
                self.best = Scores(max(scores.psnr, self.best.psnr), max(scores.ssim, self.best.ssim))
                self.history.append(
                    {
                        "epoch": self.epoch,
                        "updates": self.updates,
                        "learning_rate": learning_rate,
                        "loss": loss,
                        "psnr": scores.psnr,
                        "ssim": scores.ssim,
                    }
                )
                _save_epoch(self.output, self._snapshot(), is_best)
                writer.add_scalar("Test/PSNR", scores.psnr, self.epoch)
                writer.add_scalar("Test/SSIM", scores.ssim, self.epoch)
                print(f"Epoch {self.epoch} PSNR {scores.psnr:.4f} dB SSIM {scores.ssim:.6f}")
        save_checkpoint(
            self.output / "model.pth.tar",
            {
                "kind": "arbsr.model.v1",
                "architecture": "arbsr_rcan",
                "parameters": self.parameters,
                "state_dict": self.model.state_dict(),
            },
        )
        return self.output / "last.pth.tar"


def train(config: Config, *, device: str = "auto", initial_weights: Path | None = None, resume: Path | None = None) -> Path:
    """Start or resume training, returning the most recent complete checkpoint."""
    if initial_weights is not None and resume is not None:
        raise ValueError("initial_weights and resume are mutually exclusive")
    if resume is None and (Path(config.output) / "last.pth.tar").exists():
        raise FileExistsError("Training output already exists. Choose another output or resume the run.")
    target = select_device(device)
    seed = config.training.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return Trainer(config, target, initial_weights, resume).fit()
