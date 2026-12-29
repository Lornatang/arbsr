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
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

RECIPE = Path(__file__).parent / "configs" / "arbsr-rcan.yaml"
WEIGHTS = Path("results/pretrained_models/ArbSR_RCAN_x1_x4-DIV2K-8c206342.pth.tar")


def _integer(name: str, value: int, minimum: int = 1) -> None:
    """Reject booleans and out-of-range integer fields."""
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _number(name: str, value: float, minimum: float = 0) -> None:
    """Require a finite number at or above the lower bound."""
    if type(value) not in (float, int) or not isfinite(value) or value < minimum:
        raise ValueError(f"{name} must be a finite number >= {minimum}")


def _path(name: str, value: str) -> None:
    """Require a nonempty path string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty path")


@dataclass(frozen=True)
class ModelConfig:
    """Describe the architecture encoded by a set of weights."""

    in_channels: int
    out_channels: int
    channels: int
    num_rcab: int
    num_rg: int
    reduce_channels: int
    bias: bool
    num_experts: int
    official: bool = False

    def __post_init__(self) -> None:
        """Check the RGB pipeline and bottleneck dimensions."""
        for key in ("in_channels", "out_channels", "channels", "num_rcab", "num_rg", "reduce_channels", "num_experts"):
            _integer(f"model.{key}", getattr(self, key))
        if self.in_channels != 3 or self.out_channels != 3:
            raise ValueError("model.in_channels and out_channels must be 3 for RGB")
        if self.channels < max(8, self.reduce_channels):
            raise ValueError("model.channels must be >= 8 and >= model.reduce_channels")
        if type(self.official) is not bool:
            raise ValueError("model.official must be boolean")
        if type(self.bias) is not bool:
            raise ValueError("model.bias must be boolean")


@dataclass(frozen=True)
class DataConfig:
    """Define training images and the paired evaluation protocol."""

    train: str
    gt: str
    lr: str
    scale: int
    y_only: bool

    def __post_init__(self) -> None:
        """Validate paths and the integral evaluation border."""
        for key in ("train", "gt", "lr"):
            _path(f"data.{key}", getattr(self, key))
        _integer("data.scale", self.scale)
        if type(self.y_only) is not bool:
            raise ValueError("data.y_only must be boolean")


@dataclass(frozen=True)
class TrainingConfig:
    """Hold optimization, sampling and reproducibility settings."""

    scales: tuple[float, ...]
    lr_size: int
    batch_size: int
    workers: int
    epochs: int
    loss_weight: float
    learning_rate: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    ema_decay: float
    step_size: int
    gamma: float
    seed: int
    amp: bool
    log_interval: int

    def __post_init__(self) -> None:
        """Validate numeric ranges and normalize YAML sequences."""
        for name in ("batch_size", "epochs", "step_size", "log_interval"):
            _integer(f"training.{name}", getattr(self, name))
        _integer("training.lr_size", self.lr_size, 2)
        _integer("training.workers", self.workers, 0)
        _integer("training.seed", self.seed, 0)
        if self.seed >= 2**32:
            raise ValueError("training.seed must fit in uint32")
        if not isinstance(self.scales, (tuple, list)) or not self.scales:
            raise ValueError("training.scales must be a nonempty sequence")
        for scale in self.scales:
            _number("training.scales", scale, 1)
        if not isinstance(self.betas, (tuple, list)) or len(self.betas) != 2:
            raise ValueError("training.betas must contain two numbers")
        for beta in self.betas:
            _number("training.betas", beta)
            if beta >= 1:
                raise ValueError("training.betas must be below 1")
        object.__setattr__(self, "scales", tuple(self.scales))
        object.__setattr__(self, "betas", tuple(float(b) for b in self.betas))
        for name in ("loss_weight", "learning_rate", "eps", "gamma"):
            value = getattr(self, name)
            _number(f"training.{name}", value)
            if value == 0:
                raise ValueError(f"training.{name} must be positive")
        _number("training.weight_decay", self.weight_decay)
        _number("training.ema_decay", self.ema_decay)
        if self.ema_decay > 1:
            raise ValueError("training.ema_decay must be <= 1")
        if type(self.amp) is not bool:
            raise ValueError("training.amp must be boolean")


@dataclass(frozen=True)
class Config:
    """Group one experiment's validated sections."""

    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    output: str

    def __post_init__(self) -> None:
        """Reject a missing output path."""
        _path("output", self.output)


def load_config(path: str | Path | None = None) -> Config:
    """Load the packaged recipe and optionally override individual YAML fields."""
    values: dict[str, Any] = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    if path is not None:
        overrides = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(overrides, dict):
            raise ValueError("Expected a YAML mapping")
        for key, value in overrides.items():
            if key not in values:
                raise ValueError(f"Unknown configuration key: {key}")
            if key == "output":
                values[key] = value
                continue
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a mapping")
            for field, setting in value.items():
                if field not in values[key]:
                    raise ValueError(f"Unknown field: {key}.{field}")
                values[key][field] = setting
    return Config(ModelConfig(**values["model"]), DataConfig(**values["data"]), TrainingConfig(**values["training"]), values["output"])
