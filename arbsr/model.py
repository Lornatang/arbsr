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
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "ArbSRRCAN",
    "arbsr_rcan",
]


class ArbSRRCAN(nn.Module):
    """Reconstruct RGB images with independently scaled spatial dimensions."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        channels: int = 64,
        num_rcab: int = 20,
        num_rg: int = 10,
        reduce_channels: int = 16,
        bias: bool = False,
        num_experts: int = 4,
        official: bool = False,
    ) -> None:
        """Initialize the layers in checkpoint order."""
        super().__init__()
        self.num_rg = num_rg
        self.official = official
        if official:
            # The published epoch-150 affine transforms differ from fixed DIV2K means.
            self.sub_mean = nn.Conv2d(3, 3, 1)
            self.add_mean = nn.Conv2d(3, 3, 1)
            with torch.no_grad():
                for layer, sign in ((self.sub_mean, -1), (self.add_mean, 1)):
                    layer.weight.copy_(torch.eye(3).view(3, 3, 1, 1))
                    assert layer.bias is not None
                    layer.bias.copy_(sign * 255 * torch.tensor([0.4488, 0.4371, 0.4040]))

        # First layer
        self.conv1 = nn.Conv2d(in_channels, channels, (3, 3), (1, 1), (1, 1))

        self.trunk = nn.Sequential(*(_ResidualGroup(channels, reduce_channels, num_rcab) for _ in range(num_rg)))
        self.scale_aware_adaption = nn.Sequential(*(_ScaleAwareFeatureAdaption(channels) for _ in range(num_rg)))

        # Second layer
        self.conv2 = nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1))

        # Scale-aware upsampling layer
        self.scale_aware_upsample = _ScaleAwareUpsampling(channels, bias, num_experts)

        # Final output layer
        self.conv3 = nn.Conv2d(channels, out_channels, (3, 3), (1, 1), (1, 1))

    def forward(self, x: torch.Tensor, w_scale: float, h_scale: float | None = None) -> torch.Tensor:
        """Return NCHW values in [0, 1]. Omit h_scale for isotropic scaling."""
        if x.ndim != 4 or min(x.shape[-2:]) < 2:
            raise ValueError("Expected NCHW input with height and width of at least 2")
        if h_scale is None:
            h_scale = w_scale
        if not all(math.isfinite(scale) and scale > 0 for scale in (w_scale, h_scale)):
            raise ValueError("Expected positive finite scale factors")
        w_scale, h_scale = float(w_scale), float(h_scale)
        if round(x.size(-1) * w_scale) < 1 or round(x.size(-2) * h_scale) < 1:
            raise ValueError("Scale factors produce an empty image")
        # SYSU-SAIL feeds inverse scales in (height, width) order to its adaptation blocks.
        routing = (1 / h_scale, 1 / w_scale) if self.official else (w_scale, h_scale)
        out1 = self.conv1(self.sub_mean(x * 255.0) if self.official else x)

        out = out1
        for i in range(self.num_rg):
            out = self.trunk[i](out)
            out = self.scale_aware_adaption[i](out, *routing)

        out = self.conv2(out)
        out = torch.add(out, out1)
        out = self.scale_aware_upsample(out, w_scale, h_scale)
        out = self.conv3(out)

        if self.official:
            out = self.add_mean(out) / 255.0
        out = torch.clamp_(out, 0.0, 1.0)

        return out


# Copy from `https://github.com/The-Learning-And-Vision-Atelier-LAVA/ArbSR/blob/master/model/arbrcan.py`
def _grid_sample(x: torch.Tensor, offset: torch.Tensor, w_scale: float, h_scale: float) -> torch.Tensor:
    """Sample LR features at offset HR pixel centers using align_corners coordinates."""
    b, _, h, w = x.size()
    rows, cols = torch.meshgrid(
        torch.arange(offset.size(2), device=x.device, dtype=torch.float32),
        torch.arange(offset.size(3), device=x.device, dtype=torch.float32),
        indexing="ij",
    )
    grid = torch.stack((cols, rows), dim=-1)

    # project into LR space
    grid[:, :, 0] = (grid[:, :, 0] + 0.5) / w_scale - 0.5
    grid[:, :, 1] = (grid[:, :, 1] + 0.5) / h_scale - 0.5

    # normalize to [-1, 1]
    grid[:, :, 0] = grid[:, :, 0] * 2 / (w - 1) - 1
    grid[:, :, 1] = grid[:, :, 1] * 2 / (h - 1) - 1
    grid = grid.permute(2, 0, 1).unsqueeze(0)
    grid = grid.expand([b, -1, -1, -1])

    # add offsets
    offset_0 = torch.unsqueeze(offset[:, 0, :, :] * 2 / (w - 1), dim=1)
    offset_1 = torch.unsqueeze(offset[:, 1, :, :] * 2 / (h - 1), dim=1)
    grid = grid + torch.cat((offset_0, offset_1), 1)
    grid = grid.permute(0, 2, 3, 1)

    # sampling
    output = F.grid_sample(x, grid, padding_mode="zeros", align_corners=True)

    return output


def _experts(count: int, outputs: int, inputs: int, kernel: int) -> nn.Parameter:
    """Initialize each expert independently to preserve per-filter fan-in."""
    weights = torch.empty(count, outputs, inputs, kernel, kernel)
    for weight in weights:
        nn.init.kaiming_uniform_(weight, math.sqrt(5))
    return nn.Parameter(weights)


class _ScaleAwareConv(nn.Module):
    """Mix the four adaptation kernels used by the published architecture."""

    def __init__(self, channels: int) -> None:
        """Build a routing network and its bank of 3x3 kernels."""
        super().__init__()
        self.routing = nn.Sequential(nn.Linear(2, 64), nn.ReLU(True), nn.Linear(64, 4), nn.Softmax(1))
        self.weight_pool = _experts(4, channels, channels, 3)

    def forward(self, x: torch.Tensor, w_scale: float, h_scale: float) -> torch.Tensor:
        """Route using the two conditioning values in checkpoint order."""
        scales = torch.tensor([[w_scale, h_scale]], device=x.device, dtype=x.dtype)
        weights = self.routing(scales).view(4, 1, 1, 1, 1)
        return F.conv2d(x, (self.weight_pool * weights).sum(0), padding=1)


class _ScaleAwareFeatureAdaption(nn.Module):
    """Gate scale-dependent features with a learned spatial mask."""

    def __init__(self, channels: int) -> None:
        """Initialize the layers in checkpoint order."""
        super().__init__()
        self.mask = nn.Sequential(
            nn.Conv2d(channels, 16, (3, 3), (1, 1), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 16, (3, 3), (1, 1), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 16, (3, 3), (1, 1), (1, 1)),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 1, (3, 3), (1, 1), (1, 1)),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.adaption = _ScaleAwareConv(channels)

    def forward(self, x: torch.Tensor, w_scale: float, h_scale: float) -> torch.Tensor:
        """Gate scale-dependent features with a learned spatial mask."""
        identity = x

        # Pool even dimensions, then trim the upsampled mask back to the input.
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate") if height % 2 or width % 2 else x
        mask = self.mask(padded)[:, :, :height, :width]
        adaption = self.adaption(x, w_scale, h_scale)

        out = torch.mul(adaption, mask)
        out = torch.add(out, identity)

        return out


class _ScaleAwareUpsampling(nn.Module):
    """Predict spatially varying offsets and projection filters."""

    def __init__(
        self,
        channels: int,
        bias: bool = False,
        num_experts: int = 4,
    ) -> None:
        """Initialize the layers in checkpoint order."""
        super().__init__()
        self.channels = channels
        self.bias = bias
        self.num_experts = num_experts

        self.weight_compress = _experts(num_experts, channels // 8, channels, 1)
        self.weight_expand = _experts(num_experts, channels, channels // 8, 1)

        # Feature layer
        self.features = nn.Sequential(
            nn.Conv2d(4, 64, (1, 1), (1, 1), (0, 0)),
            nn.ReLU(True),
            nn.Conv2d(64, 64, (1, 1), (1, 1), (0, 0)),
            nn.ReLU(True),
        )

        # Offset layer
        self.offset = nn.Conv2d(64, 2, (1, 1), (1, 1), (0, 0))

        # Routing layer
        self.routing = nn.Sequential(nn.Conv2d(64, num_experts, (1, 1), (1, 1), (0, 0)), nn.Sigmoid())

    def forward(self, x: torch.Tensor, w_scale: float, h_scale: float) -> torch.Tensor:
        """Predict spatially varying offsets and projection filters."""
        device = x.device
        batch_size, channels, height, width = x.size()

        out_h, out_w = round(height * h_scale), round(width * w_scale)
        rows = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / h_scale
        cols = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / w_scale
        dy = rows - torch.floor(rows + 1e-3) - 0.5
        dx = cols - torch.floor(cols + 1e-3) - 0.5
        ones = torch.ones_like(dy)[:, None].expand(out_h, out_w)
        coords = torch.stack((ones / w_scale, ones / h_scale, dy[:, None].expand_as(ones), dx.expand_as(ones)))
        embedding = self.features(coords.unsqueeze(0))
        routing = self.routing(embedding).view(self.num_experts, -1).T
        weight_compress = (routing @ self.weight_compress.flatten(1)).view(1, out_h, out_w, channels // 8, channels)
        weight_expand = (routing @ self.weight_expand.flatten(1)).view(1, out_h, out_w, channels, channels // 8)

        # Prediction offsets
        offset = self.offset(embedding)

        # A k×k neighborhood centered at (L(x) + δx, L(y) + δy) is
        # sampled using bilinear interpolation and convolved with the
        # predicted filters to produce the output features at (x, y).
        # Grid sample
        feature_grid = _grid_sample(x, offset, w_scale, h_scale)
        feature = feature_grid.unsqueeze(-1).permute(0, 2, 3, 1, 4)

        # Spatially-varying filtering
        out = torch.matmul(weight_compress.expand([batch_size, -1, -1, -1, -1]), feature)
        out = torch.matmul(weight_expand.expand([batch_size, -1, -1, -1, -1]), out)
        out = out.squeeze(-1)  # B*H*W*C*1 convert B*H*W*C

        out = out.permute(0, 3, 1, 2)
        out = torch.add(out, feature_grid)

        return out


class _ChannelAttentionLayer(nn.Module):
    """Reweight channels using global feature statistics."""

    def __init__(self, channel: int, reduction: int):
        """Initialize the layers in checkpoint order."""
        super().__init__()
        self.channel_attention_layer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channel, channel // reduction, (1, 1), (1, 1), (0, 0)),
            nn.ReLU(True),
            nn.Conv2d(channel // reduction, channel, (1, 1), (1, 1), (0, 0)),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reweight channels using global feature statistics."""
        identity = x

        out = self.channel_attention_layer(x)

        out = torch.mul(out, identity)

        return out


class _ResidualChannelAttentionBlock(nn.Module):
    """Apply two convolutions and channel attention with a skip connection."""

    def __init__(self, channel: int, reduction: int):
        """Initialize the layers in checkpoint order."""
        super().__init__()
        self.residual_channel_attention_block = nn.Sequential(
            nn.Conv2d(channel, channel, (3, 3), (1, 1), (1, 1)),
            nn.ReLU(True),
            nn.Conv2d(channel, channel, (3, 3), (1, 1), (1, 1)),
            _ChannelAttentionLayer(channel, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two convolutions and channel attention with a skip connection."""
        identity = x

        out = self.residual_channel_attention_block(x)

        out = torch.add(out, identity)

        return out


class _ResidualGroup(nn.Module):
    """Combine residual attention blocks with a group skip connection."""

    def __init__(self, channel: int, reduction: int, num_rcab: int):
        """Initialize the layers in checkpoint order."""
        super().__init__()
        residual_group: list[nn.Module] = []

        for _ in range(num_rcab):
            residual_group.append(_ResidualChannelAttentionBlock(channel, reduction))
        residual_group.append(nn.Conv2d(channel, channel, (3, 3), (1, 1), (1, 1)))

        self.residual_group = nn.Sequential(*residual_group)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine residual attention blocks with a group skip connection."""
        identity = x

        out = self.residual_group(x)

        out = torch.add(out, identity)

        return out


def arbsr_rcan(**kwargs: Any) -> ArbSRRCAN:
    """Build an ArbSR RCAN with optional architecture overrides."""
    return ArbSRRCAN(**kwargs)
