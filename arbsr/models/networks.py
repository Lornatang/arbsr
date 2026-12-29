# Copyright Larry. All Rights Reserved.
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

import torch
from torch import nn
from torch.nn import functional as F


class ArbRCAN(nn.Module):
    """Reconstruct RGB images at independent horizontal and vertical scales.

    Attributes:
        architecture (dict[str, int]): Network dimensions required to reconstruct an exported model.
    """

    def __init__(
        self,
        channels: int = 64,
        num_rcab: int = 20,
        num_rg: int = 10,
        reduce_channels: int = 16,
        num_experts: int = 4,
    ) -> None:
        """Register layers in the order and namespaces of the published weights.

        Args:
            channels (int, optional): Width of the LR feature maps.
            num_rcab (int, optional): Residual channel attention blocks per group.
            num_rg (int, optional): Number of residual groups and feature adaptation blocks.
            reduce_channels (int, optional): Channel reduction ratio in each attention block.
            num_experts (int, optional): Number of learned projection pairs mixed per output position.
        """
        super().__init__()
        self.architecture = dict(channels=channels, num_rcab=num_rcab, num_rg=num_rg, reduce_channels=reduce_channels, num_experts=num_experts)
        self.sub_mean = nn.Conv2d(3, 3, 1)
        self.add_mean = nn.Conv2d(3, 3, 1)
        with torch.no_grad():
            for layer, sign in ((self.sub_mean, -1), (self.add_mean, 1)):
                layer.weight.copy_(torch.eye(3).view(3, 3, 1, 1))
                assert layer.bias is not None
                layer.bias.copy_(sign * 255 * torch.tensor([0.4488, 0.4371, 0.4040]))

        self.head = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1))
        self.body = nn.Sequential(
            *(_ResidualGroup(channels, reduce_channels, num_rcab) for _ in range(num_rg)),
            nn.Conv2d(channels, channels, 3, padding=1),
        )
        self.sa_adapt = nn.ModuleList(_ScaleAwareFeatureAdaptation(channels) for _ in range(num_rg))
        self.sa_upsample = _ScaleAwareUpsampling(channels, num_experts)
        # The upstream RGB convolution is stored under tail.1.
        self.tail = nn.Sequential(nn.Identity(), nn.Conv2d(channels, 3, 3, padding=1))

    def forward(
        self, x: torch.Tensor, w_scale: float, h_scale: float | None = None, *, origin: tuple[int, int] = (0, 0), clamp: bool = True
    ) -> torch.Tensor:
        """Return NCHW images. Omit h_scale for isotropic scaling or disable clipping for pixel loss.

        Args:
            x (torch.Tensor): NCHW RGB batch in [0, 1] with both spatial dimensions at least two.
            w_scale (float): Horizontal magnification factor.
            h_scale (float | None, optional): Vertical factor. Defaults to the horizontal factor.
            origin (tuple[int, int], optional): Left and top coordinates of the input tile in the full LR image.
            clamp (bool, optional): Clip to [0, 1] for inference. Disable for the pixel loss.

        Returns:
            torch.Tensor: NCHW RGB predictions with each scaled spatial dimension rounded to the nearest integer.

        Raises:
            ValueError: If the input shape or scale factors cannot produce a valid image.
        """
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
        routing = x.new_tensor([[1 / h_scale, 1 / w_scale]])
        skip = self.head(self.sub_mean(x * 255.0))
        out = skip
        for i, adapt in enumerate(self.sa_adapt):
            out = adapt(self.body[i](out), routing)
        out = self.sa_upsample(self.body[-1](out) + skip, w_scale, h_scale, origin)
        result = self.add_mean(self.tail(out)) / 255.0
        return result.clamp_(0, 1) if clamp else result


# Adapted from https://github.com/SYSU-SAIL/ArbSR/blob/master/model/arbrcan.py
def _grid_sample(x: torch.Tensor, offset: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
    """Sample LR features at offset HR pixel centers using align_corners coordinates.

    Args:
        x (torch.Tensor): NCHW features from the preceding layer.
        offset (torch.Tensor): Horizontal and vertical offsets at each HR position.
        rows (torch.Tensor): LR row coordinates of the output pixel centers.
        cols (torch.Tensor): LR column coordinates of the output pixel centers.

    Returns:
        torch.Tensor: NCHW features interpolated on the HR grid.
    """
    b, _, h, w = x.size()
    row_grid, col_grid = torch.meshgrid(rows, cols, indexing="ij")
    grid = torch.stack((col_grid, row_grid), dim=-1) - 0.5

    # Convert LR pixel centers to the normalized coordinates used by grid_sample.
    grid[:, :, 0] = grid[:, :, 0] * 2 / (w - 1) - 1
    grid[:, :, 1] = grid[:, :, 1] * 2 / (h - 1) - 1
    grid = grid.permute(2, 0, 1).unsqueeze(0)
    grid = grid.expand([b, -1, -1, -1])

    offset_0 = torch.unsqueeze(offset[:, 0, :, :] * 2 / (w - 1), dim=1)
    offset_1 = torch.unsqueeze(offset[:, 1, :, :] * 2 / (h - 1), dim=1)
    grid = grid + torch.cat((offset_0, offset_1), 1)
    grid = grid.permute(0, 2, 3, 1)

    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=True)


def _experts(count: int, outputs: int, inputs: int, kernel: int) -> nn.Parameter:
    """Initialize each expert independently to preserve per-filter fan-in.

    Args:
        count (int): Number of kernels in the expert bank.
        outputs (int): Output channels per expert.
        inputs (int): Input channels per expert.
        kernel (int): Side length of each square convolution kernel.

    Returns:
        nn.Parameter: Independently initialized filters stacked along the expert axis.
    """
    weights = torch.empty(count, outputs, inputs, kernel, kernel)
    for weight in weights:
        nn.init.kaiming_uniform_(weight, math.sqrt(5))
    return nn.Parameter(weights)


class _ScaleAwareConv(nn.Module):
    """Mix the four adaptation kernels used by the published architecture."""

    def __init__(self, channels: int) -> None:
        """Build a routing network and its bank of 3x3 kernels.

        Args:
            channels (int): Width of the LR feature maps.
        """
        super().__init__()
        self.routing = nn.Sequential(nn.Linear(2, 64), nn.ReLU(True), nn.Linear(64, 4), nn.Softmax(1))
        self.weight_pool = _experts(4, channels, channels, 3)

    def forward(self, x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Route using the two conditioning values in checkpoint order.

        Args:
            x (torch.Tensor): NCHW features from the preceding layer.
            scales (torch.Tensor): Reciprocal height and width factors in checkpoint order.

        Returns:
            torch.Tensor: Features filtered by the weighted combination of expert kernels.
        """
        weights = self.routing(scales).view(4, 1, 1, 1, 1)
        return F.conv2d(x, (self.weight_pool * weights).sum(0), padding=1)


class _ScaleAwareFeatureAdaptation(nn.Module):
    """Gate scale-dependent features with a learned spatial mask."""

    def __init__(self, channels: int) -> None:
        """Build a spatial gate and a scale-conditioned residual branch.

        Args:
            channels (int): Width of the LR feature maps.
        """
        super().__init__()
        self.mask = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.adapt = _ScaleAwareConv(channels)

    def forward(self, x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
        """Gate scale-dependent features with a learned spatial mask.

        Args:
            x (torch.Tensor): NCHW features from the preceding layer.
            scales (torch.Tensor): Reciprocal height and width factors in checkpoint order.

        Returns:
            torch.Tensor: Input features plus a spatially gated correction.
        """
        # Pool even dimensions, then trim the upsampled mask back to the input.
        height, width = x.shape[-2:]
        padded = F.pad(x, (0, width % 2, 0, height % 2), mode="replicate") if height % 2 or width % 2 else x
        mask = self.mask(padded)[:, :, :height, :width]
        return self.adapt(x, scales) * mask + x


class _ScaleAwareUpsampling(nn.Module):
    """Predict spatially varying offsets and projection filters."""

    def __init__(
        self,
        channels: int,
        num_experts: int = 4,
    ) -> None:
        """Build offset prediction and the two banks of low-rank projection filters.

        Args:
            channels (int): Width of the LR feature maps.
            num_experts (int, optional): Number of learned projection pairs mixed per output position.
        """
        super().__init__()
        self.num_experts = num_experts

        self.weight_compress = _experts(num_experts, channels // 8, channels, 1)
        self.weight_expand = _experts(num_experts, channels, channels // 8, 1)

        self.body = nn.Sequential(
            nn.Conv2d(4, 64, 1),
            nn.ReLU(True),
            nn.Conv2d(64, 64, 1),
            nn.ReLU(True),
        )

        self.offset = nn.Conv2d(64, 2, 1)

        self.routing = nn.Sequential(nn.Conv2d(64, num_experts, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, w_scale: float, h_scale: float, origin: tuple[int, int]) -> torch.Tensor:
        """Use global pixel centers so adjacent fractional tiles share one sampling grid.

        Args:
            x (torch.Tensor): NCHW features from the preceding layer.
            w_scale (float): Horizontal magnification factor.
            h_scale (float): Vertical magnification factor.
            origin (tuple[int, int]): Left and top coordinates of the input tile in the full LR image.

        Returns:
            torch.Tensor: Projected HR features plus the resampled residual.
        """
        batch_size, channels, height, width = x.size()

        def centers(start: int, length: int, scale: float) -> torch.Tensor:
            """Map output centers in a global half-open interval into tile-local coordinates.

            Args:
                start (int): Global origin of this tile along the LR axis.
                length (int): Extent of the current tile in LR pixels.
                scale (float): Magnification factor for this axis.

            Returns:
                torch.Tensor: Coordinates in the local LR frame, including the tile phase.
            """
            begin, end = round(start * scale), round((start + length) * scale)
            coordinates = torch.arange(end - begin, device=x.device, dtype=torch.float32)
            return (coordinates + 0.5 + (begin - start * scale)) / scale

        left, top = origin
        rows, cols = centers(top, height, h_scale), centers(left, width, w_scale)
        out_h, out_w = rows.numel(), cols.numel()
        dy = rows - torch.floor(rows + 1e-3) - 0.5
        dx = cols - torch.floor(cols + 1e-3) - 0.5
        ones = torch.ones_like(dy)[:, None].expand(out_h, out_w)
        coords = torch.stack((ones / w_scale, ones / h_scale, dy[:, None].expand_as(ones), dx.expand_as(ones)))
        embedding = self.body(coords.unsqueeze(0))
        routing = self.routing(embedding).view(self.num_experts, -1).T
        feature_grid = _grid_sample(x, self.offset(embedding), rows, cols)
        feature = feature_grid.flatten(2).transpose(1, 2).unsqueeze(-1)

        # Materializing two 64x8 filters per output pixel takes 4 GiB per megapixel.
        # Partition only the projection matrices, keeping global attention and coordinates intact.
        pieces = []
        chunk_size = 262144 if x.is_cuda else 65536
        for start in range(0, routing.size(0), chunk_size):
            route = routing[start : start + chunk_size]
            compress = (route @ self.weight_compress.flatten(1)).view(-1, channels // 8, channels)
            expand = (route @ self.weight_expand.flatten(1)).view(-1, channels, channels // 8)
            values = feature[:, start : start + chunk_size]
            pieces.append((expand @ (compress @ values)).squeeze(-1))
        projected = torch.cat(pieces, dim=1).view(batch_size, out_h, out_w, channels)
        return projected.permute(0, 3, 1, 2) + feature_grid


class _ChannelAttentionLayer(nn.Module):
    """Reweight channels using global feature statistics."""

    def __init__(self, channel: int, reduction: int) -> None:
        """Reduce the pooled features and predict per-channel gains.

        Args:
            channel (int): Number of channels carried by the residual path.
            reduction (int): Channel reduction ratio in the attention bottleneck.
        """
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1),
            nn.ReLU(True),
            nn.Conv2d(channel // reduction, channel, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reweight channels using global feature statistics.

        Args:
            x (torch.Tensor): NCHW features from the preceding layer.

        Returns:
            torch.Tensor: Input features scaled by one learned coefficient per channel.
        """
        return self.conv_du(self.avg_pool(x)) * x


class _ResidualChannelAttentionBlock(nn.Module):
    """Apply two convolutions and channel attention with a skip connection."""

    def __init__(self, channel: int, reduction: int) -> None:
        """Build a residual branch with two convolutions and channel attention.

        Args:
            channel (int): Number of channels carried by the residual path.
            reduction (int): Channel reduction ratio in the attention bottleneck.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channel, channel, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(channel, channel, 3, padding=1),
            _ChannelAttentionLayer(channel, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply two convolutions and channel attention with a skip connection.

        Args:
            x (torch.Tensor): NCHW features from the preceding layer.

        Returns:
            torch.Tensor: Attention-weighted features added to the original input.
        """
        return self.body(x) + x


class _ResidualGroup(nn.Module):
    """Combine residual attention blocks with a group skip connection."""

    def __init__(self, channel: int, reduction: int, num_rcab: int) -> None:
        """Stack residual attention blocks before the group projection.

        Args:
            channel (int): Number of channels carried by the residual path.
            reduction (int): Channel reduction ratio in the attention bottleneck.
            num_rcab (int): Residual channel attention blocks per group.
        """
        super().__init__()
        self.body = nn.Sequential(
            *(_ResidualChannelAttentionBlock(channel, reduction) for _ in range(num_rcab)),
            nn.Conv2d(channel, channel, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine residual attention blocks with a group skip connection.

        Args:
            x (torch.Tensor): NCHW features from the preceding layer.

        Returns:
            torch.Tensor: Group output with the input shape and channel count.
        """
        return self.body(x) + x


# Parts adapted from SYSU-SAIL/ArbSR under the following terms.
# MIT License
#
# Copyright (c) 2022 The Learning and Vision Atelier (LAVA)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
