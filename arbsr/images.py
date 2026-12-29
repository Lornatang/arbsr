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
    """Decode an RGB float32 image in [0, 1] or report its path."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def image_to_tensor(image: np.ndarray, range_norm: bool = False, half: bool = False) -> torch.Tensor:
    """Convert a normalized HWC array to CHW with optional [-1, 1] scaling."""
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
    if range_norm:
        tensor = tensor.mul(2.0).sub(1.0)
    return tensor.half() if half else tensor


def tensor_to_image(tensor: torch.Tensor, range_norm: bool = False, half: bool = False) -> np.ndarray:
    """Convert one CHW or NCHW prediction to uint8 RGB, preserving truncation."""
    if range_norm:
        tensor = tensor.add(1.0).div(2.0)
    if half:
        tensor = tensor.half()
    return tensor.detach().squeeze(0).permute(1, 2, 0).mul(255).clamp(0, 255).cpu().numpy().astype("uint8")


def preprocess_one_image(image_path: str | Path, device: torch.device) -> torch.Tensor:
    """Load one image as a normalized 1x3xHxW tensor."""
    return image_to_tensor(read_image(Path(image_path))).unsqueeze(0).to(device, memory_format=torch.channels_last)


def save_image(path: Path, tensor: torch.Tensor) -> None:
    """Write a single RGB prediction and surface encoder failures."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(tensor_to_image(tensor), cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write image: {path}")


def rgb_to_ycbcr_torch(tensor: torch.Tensor, only_use_y_channel: bool) -> torch.Tensor:
    """Implementation of rgb2ycbcr function in Matlab under PyTorch.

    References from：`https://en.wikipedia.org/wiki/YCbCr#ITU-R_BT.601_conversion`

    Args:
        tensor (torch.Tensor): Image data in PyTorch format
        only_use_y_channel (bool): Extract only Y channel

    Returns:
        tensor (torch.Tensor): YCbCr image data in PyTorch format

    """
    if only_use_y_channel:
        weight = torch.Tensor([[65.481], [128.553], [24.966]]).to(tensor)
        tensor = torch.matmul(tensor.permute(0, 2, 3, 1), weight).permute(0, 3, 1, 2) + 16.0
    else:
        weight = torch.Tensor([[65.481, -37.797, 112.0], [128.553, -74.203, -93.786], [24.966, 112.0, -18.214]]).to(tensor)
        bias = torch.Tensor([16, 128, 128]).view(1, 3, 1, 1).to(tensor)
        tensor = torch.matmul(tensor.permute(0, 2, 3, 1), weight).permute(0, 3, 1, 2) + bias

    tensor /= 255.0

    return tensor


def center_crop(image: np.ndarray, image_size: list[int]) -> np.ndarray:
    """Crop small image patches from one image center area.

    Args:
        image (np.ndarray): The input image for `OpenCV.imread`.
        image_size (list[int]): The size of the captured image area.

    Returns:
        patch_image (np.ndarray): Small patch image

    """
    image_height, image_width = image.shape[:2]

    # Just need to find the top and left coordinates of the image
    top = (image_height - image_size[1]) // 2
    left = (image_width - image_size[0]) // 2

    # Crop image patch
    patch_image = image[top : top + image_size[1], left : left + image_size[0], ...]

    return patch_image


def random_crop(image: np.ndarray, image_size: list[int]) -> np.ndarray:
    """Crop small image patches from one image.

    Args:
        image (np.ndarray): The input image for `OpenCV.imread`.
        image_size (list[int]): The size of the captured image area.

    Returns:
        patch_image (np.ndarray): Small patch image

    """
    image_height, image_width = image.shape[:2]

    # Just need to find the top and left coordinates of the image
    top = random.randint(0, image_height - image_size[1])
    left = random.randint(0, image_width - image_size[0])

    # Crop image patch
    patch_image = image[top : top + image_size[1], left : left + image_size[0], ...]

    return patch_image


def random_rotate(image, angles: list, center: tuple[int, int] | None = None, scale_factor: float = 1.0) -> np.ndarray:
    """Rotate an image by a random angle.

    Args:
        image (np.ndarray): Image read with OpenCV
        angles (list): Rotation angle range
        center (optional, tuple[int, int]): High resolution image selection center point. Default: ``None``
        scale_factor (optional, float): scaling factor. Default: 1.0

    Returns:
        rotated_image (np.ndarray): image after rotation

    """
    image_height, image_width = image.shape[:2]

    if center is None:
        center = (image_width // 2, image_height // 2)

    # Random select specific angle
    angle = random.choice(angles)
    matrix = cv2.getRotationMatrix2D(center, angle, scale_factor)
    rotated_image = cv2.warpAffine(image, matrix, (image_width, image_height))

    return rotated_image


def random_horizontally_flip(image: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Flip an image horizontally at random.

    Args:
        image (np.ndarray): Image read with OpenCV
        p (optional, float): Horizontally flip probability. Default: 0.5

    Returns:
        horizontally_flip_image (np.ndarray): image after horizontally flip

    """
    if random.random() < p:
        horizontally_flip_image = cv2.flip(image, 1)
    else:
        horizontally_flip_image = image

    return horizontally_flip_image


def random_vertically_flip(image: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Flip an image vertically at random.

    Args:
        image (np.ndarray): Image read with OpenCV
        p (optional, float): Vertically flip probability. Default: 0.5

    Returns:
        vertically_flip_image (np.ndarray): image after vertically flip

    """
    if random.random() < p:
        vertically_flip_image = cv2.flip(image, 0)
    else:
        vertically_flip_image = image

    return vertically_flip_image


def random_crop_torch(gt_images: torch.Tensor, patch_gt_image_size: list[int]) -> torch.Tensor:
    """Crop small image patches from one image.

    Args:
        gt_images (torch.Tensor): High resolution images
        patch_gt_image_size (list[int]): The size of the captured high-resolution image area. (width, height)

    Returns:
        patch_gt_images (torch.Tensor): Small gt patch images

    """
    gt_image_height, gt_image_width = gt_images[0].size()[1:]

    patch_gt_image_width, patch_gt_image_height = patch_gt_image_size

    # Just need to find the top and left coordinates of the image
    gt_top = random.randint(0, gt_image_height - patch_gt_image_height)
    gt_left = random.randint(0, gt_image_width - patch_gt_image_width)

    return gt_images[:, :, gt_top : gt_top + patch_gt_image_height, gt_left : gt_left + patch_gt_image_width].contiguous()
