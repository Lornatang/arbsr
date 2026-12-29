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
import random
from collections.abc import Sequence
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from arbsr.utils.image import augment, bgr_to_tensor, image_paths, random_crop_batch, read_image


class TrainingDataset(Dataset[dict[str, torch.Tensor]]):
    """Sample square GT patches large enough for all configured scales."""

    def __init__(self, image_dir: str | Path, lr_size: int, scales: Sequence[float]) -> None:
        """Determine the largest patch required for any configured scale."""
        self.paths = image_paths(image_dir)
        self.size = round(lr_size * max(scales))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Return a normalized RGB patch before per-batch scale selection."""
        path = self.paths[index]
        image = read_image(path)
        if min(image.shape[:2]) < self.size:
            raise ValueError(f"{path} is smaller than the required {self.size}x{self.size} crop")
        return {"gt": bgr_to_tensor(augment(image, self.size))}

    def __len__(self) -> int:
        """Count source images."""
        return len(self.paths)


class PairedDataset(Dataset[dict[str, torch.Tensor]]):
    """Pair GT and LR images by exact filename."""

    def __init__(self, gt_dir: str | Path, lr_dir: str | Path) -> None:
        """Validate a one-to-one mapping before evaluating any image."""
        self.gt = image_paths(gt_dir)
        self.lr = image_paths(lr_dir)
        missing = {p.name for p in self.gt} ^ {p.name for p in self.lr}
        if missing:
            raise ValueError(f"Unpaired GT/LR filenames: {sorted(missing)[:5]}")

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """Read the matching full-resolution RGB tensors."""
        return {"gt": bgr_to_tensor(self.gt[index]), "lr": bgr_to_tensor(self.lr[index])}

    def __len__(self) -> int:
        """Count pairs."""
        return len(self.gt)


def sample_batch(gt: torch.Tensor, size: int, scales: Sequence[float]) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """Crop one shared rectangle and quantize bicubic LR inputs to 8-bit levels."""
    width, height = random.choice(scales), random.choice(scales)
    gt = random_crop_batch(gt, round(size * width), round(size * height))
    lr = F.interpolate(gt, size=(size, size), mode="bicubic", align_corners=False)
    return (lr * 255).round().clamp(0, 255) / 255, gt, width, height
