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
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .images import rgb_to_ycbcr_torch


def _prepare(sr: torch.Tensor, gt: torch.Tensor, border: int, y_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the original border crop and RGB-to-Y conversion before float64 scoring."""
    if sr.shape != gt.shape or sr.ndim != 4:
        raise ValueError(f"Expected matching NCHW tensors, got {sr.shape} and {gt.shape}")
    if border < 0 or min(sr.shape[-2:]) <= 2 * border:
        raise ValueError(f"Invalid crop border {border} for {sr.shape}")
    if border:
        sr = sr[:, :, border:-border, border:-border]
        gt = gt[:, :, border:-border, border:-border]
    if y_only:
        sr = rgb_to_ycbcr_torch(sr, True)
        gt = rgb_to_ycbcr_torch(gt, True)
    return sr.double() * 255.0, gt.double() * 255.0


class PSNR(nn.Module):
    """Compute per-image PSNR in dB without quantizing predictions."""

    def __init__(self, crop_border: int, only_test_y_channel: bool) -> None:
        """Configure the evaluation color space and border."""
        super().__init__()
        self.crop_border = crop_border
        self.only_test_y_channel = only_test_y_channel

    def forward(self, raw_tensor: torch.Tensor, dst_tensor: torch.Tensor) -> torch.Tensor:
        """Return one score per NCHW image pair in [0, 1]."""
        sr, gt = _prepare(raw_tensor, dst_tensor, self.crop_border, self.only_test_y_channel)
        mse = ((sr - gt).square() + 1e-8).mean((1, 2, 3))
        return 10 * torch.log10(255.0**2 / mse)


class SSIM(nn.Module):
    """Compute valid-window SSIM with the original Gaussian kernel."""

    window: torch.Tensor

    def __init__(self, crop_border: int, only_only_test_y_channel: bool, window_size: int = 11, gaussian_sigma: float = 1.5) -> None:
        """Keep the historical second keyword for existing callers."""
        super().__init__()
        self.crop_border = crop_border
        self.only_test_y_channel = only_only_test_y_channel
        self.window_size = window_size
        kernel = cv2.getGaussianKernel(window_size, gaussian_sigma)
        self.register_buffer("window", torch.from_numpy(np.outer(kernel, kernel.T)), persistent=False)

    def forward(self, raw_tensor: torch.Tensor, dst_tensor: torch.Tensor) -> torch.Tensor:
        """Return one float32 score per pair of normalized RGB images."""
        sr, gt = _prepare(raw_tensor, dst_tensor, self.crop_border, self.only_test_y_channel)
        if min(sr.shape[-2:]) < self.window_size:
            raise ValueError(f"SSIM requires at least {self.window_size} pixels per side after cropping")
        channels = sr.size(1)
        kernel = self.window.to(sr).expand(channels, 1, -1, -1)

        def smooth(x: torch.Tensor) -> torch.Tensor:
            """Apply a depthwise Gaussian filter without padding."""
            return F.conv2d(x, kernel, groups=channels)

        a, b = smooth(sr), smooth(gt)
        var_a, var_b = smooth(sr * sr) - a.square(), smooth(gt * gt) - b.square()
        covariance = smooth(sr * gt) - a * b
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        score = ((2 * a * b + c1) * (2 * covariance + c2)) / ((a.square() + b.square() + c1) * (var_a + var_b + c2))
        return score.mean((1, 2, 3)).float()
