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
import pytest
import torch

from arbsr.utils.image import bgr_to_tensor, random_crop_batch, save_image, tensor_to_bgr


def test_bgr_file_and_array_round_trip(tmp_path):
    """Keep RGB model inputs and OpenCV BGR outputs consistent."""
    image = np.arange(12 * 8 * 3, dtype=np.uint8).reshape(12, 8, 3)
    path = tmp_path / "nested" / "image.png"
    save_image(path, image)
    tensor = bgr_to_tensor(path)
    assert tensor.shape == (3, 12, 8)
    torch.testing.assert_close(tensor, bgr_to_tensor(image), rtol=0, atol=0)
    np.testing.assert_array_equal(tensor_to_bgr(tensor), cv2.imread(str(path)))


@pytest.mark.parametrize("image", [np.zeros((5, 7), np.uint8), np.zeros((5, 7, 3), np.float32)])
def test_reject_invalid_bgr_arrays(image):
    """Reject grayscale and floating point inputs before inference."""
    with pytest.raises(ValueError, match="BGR"):
        bgr_to_tensor(image)


def test_batch_crop_uses_width_then_height(monkeypatch):
    """Apply a single offset to both images, including the final valid coordinate."""
    images = torch.arange(2 * 3 * 7 * 11).reshape(2, 3, 7, 11)
    monkeypatch.setattr("random.randint", lambda low, high: high)
    assert random_crop_batch(images, 6, 3).equal(images[:, :, -3:, -6:])
