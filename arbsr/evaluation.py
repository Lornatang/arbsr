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
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .checkpoint import load_model
from .config import Config, DataConfig
from .data import PairedDataset
from .images import preprocess_one_image, save_image
from .metrics import PSNR, SSIM
from .runtime import select_device


class Scores(NamedTuple):
    """Store unrounded per-image means for model selection."""

    psnr: float
    ssim: float


@torch.inference_mode()
def score_model(model: nn.Module, pairs: PairedDataset, data: DataConfig, device: torch.device, output: Path | None = None) -> Scores:
    """Evaluate the base network in FP32 using the same protocol for training and testing."""
    model.eval()
    psnr = PSNR(data.scale, data.y_only).to(device)
    ssim = SSIM(data.scale, data.y_only).to(device)
    total_psnr = total_ssim = 0.0
    for index, path in enumerate(pairs.gt):
        pair = pairs[index]
        lr = pair["lr"].unsqueeze(0).to(device)
        gt = pair["gt"].unsqueeze(0).to(device)
        if tuple(s * data.scale for s in lr.shape[-2:]) != gt.shape[-2:]:
            raise ValueError(f"Scale mismatch for {path.name}: LR {lr.shape}, GT {gt.shape}, scale {data.scale}")
        sr = model(lr, data.scale, data.scale)
        total_psnr += psnr(sr, gt).item()
        total_ssim += ssim(sr, gt).item()
        if not math.isfinite(total_psnr + total_ssim):
            raise ValueError(f"Non-finite scores for {path.name}")
        if output is not None:
            save_image(output / path.name, sr)
    return Scores(total_psnr / len(pairs), total_ssim / len(pairs))


def evaluate(config: Config, weights: str | Path, *, device: str = "auto", output: Path | None = None) -> Scores:
    """Score paired images and optionally save SR files outside the input directories."""
    target = select_device(device)
    data = config.data
    if output is not None and output.resolve() in {Path(p).resolve() for p in (data.gt, data.lr, data.train)}:
        raise ValueError("Evaluation output cannot overwrite input images")
    pairs = PairedDataset(data.gt, data.lr)
    model = load_model(weights, target, config.model)
    return score_model(model, pairs, data, target, output)


@torch.inference_mode()
def predict(weights: str | Path, source: Path, output: Path, width: float = 4, height: float = 4, *, device: str = "cpu") -> Path:
    """Reconstruct one RGB image with independent horizontal and vertical scales."""
    if source.resolve() == output.resolve() or Path(weights).resolve() == output.resolve():
        raise ValueError("Prediction output cannot overwrite an input")
    target = select_device(device)
    model = load_model(weights, target)
    image = preprocess_one_image(source, target)
    save_image(output, model(image, width, height))
    return output
