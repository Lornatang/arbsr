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

import pytest
import torch

from arbsr.metrics.quality import PSNR, SSIM


@pytest.mark.parametrize("y_only", [True, False])
def test_metrics_crop_and_color(y_only):
    """Check border exclusion and the original BT.601 coefficients."""
    gt = torch.zeros(2, 3, 15, 17)
    sr = gt.clone()
    sr[0, :, :2] = 1
    sr[1, 0] = 1
    psnr = PSNR(2, y_only)(sr, gt)
    mse = 65.481**2 if y_only else 255**2 / 3
    assert psnr.tolist() == pytest.approx([10 * math.log10(255**2 / (1e-8 + value)) for value in (0, mse)])
    ssim = SSIM(2, y_only)(sr, gt)
    assert ssim[0] == 1 and ssim[1] < 1


def test_metrics_validate_window():
    """Reject images smaller than the SSIM window after shaving."""
    image = torch.zeros(1, 3, 14, 15)
    with pytest.raises(ValueError, match="SSIM"):
        SSIM(2, True)(image, image)
