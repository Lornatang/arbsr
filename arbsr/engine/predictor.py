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
from itertools import batched
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from arbsr.config import validate_scale
from arbsr.utils.checkpoint import load_model
from arbsr.utils.files import WEIGHTS
from arbsr.utils.image import bgr_to_tensor, save_image, tensor_to_bgr

from .runtime import select_device

IMAGE_SUFFIXES = {".bmp", ".png", ".jpeg", ".jpg", ".tiff", ".tif", ".webp", ".ppm", ".pgm", ".jp2"}


class Predictor:
    """Reuse a model for OpenCV arrays, single files and image folders.

    Attributes:
        model (nn.Module): Fused model in evaluation mode.
        device (torch.device): Device used for inference.
        width (float): Horizontal scale.
        height (float): Vertical scale.
        batch_size (int): Maximum number of folder images considered for one batch.
        tile_size (int | None): Tile side length in input pixels, or None for full images.
        tile_overlap (int): Number of context pixels included on each tile edge.
    """

    def __init__(
        self,
        weights: str | Path = WEIGHTS,
        device: str = "auto",
        *,
        width: float = 4,
        height: float | None = None,
        batch_size: int = 1,
        tile_size: int | None = None,
        tile_overlap: int | None = None,
    ) -> None:
        """Load the network once for files, folders and OpenCV arrays.

        Args:
            weights (str | Path): Published weights or a standalone trained model.
            device (str): CPU, CUDA or automatic selection.
            width (float): Horizontal scale factor.
            height (float | None): Vertical factor, defaulting to the horizontal factor.
            batch_size (int): Maximum number of folder images per batch.
            tile_size (int | None): Size of each tile's central LR region.
            tile_overlap (int | None): Context on each side in LR pixels.
        """
        self.width, self.height = width, height if height is not None else width
        validate_scale(self.width, self.height)
        self.weights = Path(weights)
        if type(batch_size) is not int or batch_size < 1 or (tile_size is not None and (type(tile_size) is not int or tile_size < 1)):
            raise ValueError("batch_size and tile_size must be positive integers")
        if tile_overlap is not None and (tile_size is None or type(tile_overlap) is not int or tile_overlap < 0):
            raise ValueError("tile_overlap requires tile_size and a non-negative integer")
        self.batch_size = batch_size
        self.tile_size = tile_size
        self.device = select_device(device)
        self.model = load_model(self.weights, self.device)
        self.tile_overlap = tile_overlap if tile_overlap is not None else 32
        # Fuse from right to left so deleting a normalization layer preserves earlier indices.
        for block in self.model.modules():
            if not isinstance(block, nn.Sequential):
                continue
            for index in range(len(block) - 1, 0, -1):
                conv, norm = block[index - 1], block[index]
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    block[index - 1] = fuse_conv_bn_eval(conv, norm)
                    del block[index]
        if self.device.type == "cuda":
            nn.utils.convert_conv2d_weight_memory_format(self.model, torch.channels_last)

    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale a uint8 BGR image, stitching tiles on the global HR grid.

        Args:
            image (np.ndarray | Path): One 8-bit HWC BGR image or a path to decode.

        Returns:
            np.ndarray: Upscaled BGR image on the requested output grid.
        """
        tensor = bgr_to_tensor(image)
        h, w = tensor.shape[-2:]
        size, margin = self.tile_size, self.tile_overlap
        if size is None or max(h, w) <= size:
            return self._predict_batch([tensor])[0]
        if min(h, w) < 2:
            raise ValueError("Expected an image at least 2 pixels on each side")
        result = np.empty((round(h * self.height), round(w * self.width), 3), dtype=np.uint8)
        for y in range(0, h, size):
            for x in range(0, w, size):
                # Even origins preserve the adaptation mask's 2x pooling phase.
                top = max(0, min(h - 2, y - margin)) // 2 * 2
                left = max(0, min(w - 2, x - margin)) // 2 * 2
                bottom, right = min(h, y + size), min(w, x + size)
                patch = tensor[:, top : max(top + 2, bottom + margin), left : max(left + 2, right + margin)]
                tile = self._predict_batch([patch], (left, top))[0]
                x0, x1 = round(x * self.width), round(right * self.width)
                y0, y1 = round(y * self.height), round(bottom * self.height)
                u, v = x0 - round(left * self.width), y0 - round(top * self.height)
                result[y0:y1, x0:x1] = tile[v : v + y1 - y0, u : u + x1 - x0]
        return result

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale one file or a folder of images.

        Args:
            source (str | Path): Input file or directory.
            output (str | Path): Output file or corresponding directory.

        Raises:
            ValueError: If the source and output resolve to the same path, the input
                folder contains no supported files or an image cannot be read.
            OSError: If the output cannot be written.
        """
        source, output = Path(source), Path(output)
        if output.resolve() in {source.resolve(), self.weights.resolve()}:
            raise ValueError("Output cannot overwrite an input")
        if not source.is_dir():
            save_image(output, self(source))
            return

        paths = sorted(path for path in source.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        if not paths:
            raise ValueError(f"Image directory is empty: {source}")
        if self.tile_size is not None or self.batch_size == 1:
            for path in paths:
                save_image(Path(output, path.name), self(path))
            return

        for batch in batched(paths, self.batch_size, strict=False):
            groups: dict[torch.Size, list[tuple[Path, torch.Tensor]]] = {}
            for path in batch:
                tensor = bgr_to_tensor(path)
                groups.setdefault(tensor.shape, []).append((path, tensor))
            for group in groups.values():
                outputs = self._predict_batch([tensor for _, tensor in group])
                for (path, _), result in zip(group, outputs, strict=True):
                    save_image(Path(output, path.name), result)

    @torch.inference_mode()
    def _predict_batch(self, images: list[torch.Tensor], origin: tuple[int, int] = (0, 0)) -> list[np.ndarray]:
        """Run matching shapes together, keeping pixel coordinates in FP32 under autocast.

        Args:
            images (list[torch.Tensor]): Equal-size CHW RGB inputs in [0, 1].
            origin (tuple[int, int]): Left and top coordinates of the input tile in the full LR image.

        Returns:
            list[np.ndarray]: Upscaled BGR images in input order.
        """
        batch = torch.stack(images).to(self.device)
        if self.device.type == "cuda":
            batch = batch.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            output = self.model(batch, self.width, self.height, origin=origin)
        return [tensor_to_bgr(image.float()) for image in output]
