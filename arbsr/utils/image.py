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
from pathlib import Path

import cv2
import numpy as np
import torch


def read_image(path: Path) -> np.ndarray:
    """Decode an 8-bit BGR image or report its path."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return image


def bgr_to_tensor(image: np.ndarray | Path) -> torch.Tensor:
    """Convert an OpenCV array or file to a CHW RGB tensor in [0, 1]."""
    if isinstance(image, Path):
        image = read_image(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 HWC image with three BGR channels")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)


def tensor_to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert one CHW RGB prediction to a uint8 BGR array."""
    rgb = image.detach().permute(1, 2, 0).mul(255).clamp(0, 255).byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_image(path: Path, image: np.ndarray) -> None:
    """Write one BGR image and surface encoder failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def rgb_to_y(tensor: torch.Tensor) -> torch.Tensor:
    """Compute normalized BT.601 luminance for NCHW RGB images."""
    weights = tensor.new_tensor([[65.481], [128.553], [24.966]])
    y = torch.matmul(tensor.permute(0, 2, 3, 1), weights).permute(0, 3, 1, 2)
    return (y + 16.0) / 255.0


def augment(image: np.ndarray, size: int) -> np.ndarray:
    """Crop, rotate and flip a square training patch without interpolation."""
    top = random.randint(0, image.shape[0] - size)
    left = random.randint(0, image.shape[1] - size)
    patch = np.rot90(image[top : top + size, left : left + size], random.choice((1, 2, 3)))
    if random.random() < 0.5:
        patch = np.fliplr(patch)
    if random.random() < 0.5:
        patch = np.flipud(patch)
    return patch


def random_crop_batch(gt: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Use a shared rectangle for every sample in an NCHW batch."""
    top = random.randint(0, gt.size(-2) - height)
    left = random.randint(0, gt.size(-1) - width)
    return gt[:, :, top : top + height, left : left + width].contiguous()


def image_paths(directory: str | Path) -> list[Path]:
    """List image files in stable order, ignoring sidecar files."""
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    paths = sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() in extensions)
    if not paths:
        raise ValueError(f"No images in {directory}")
    return paths
