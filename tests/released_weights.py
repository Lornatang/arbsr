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
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from arbsr.checkpoint import load_model
from arbsr.config import WEIGHTS
from arbsr.images import preprocess_one_image, tensor_to_image


def test_released_weights_match_example():
    """Explicit offline regression against the published file and tracked example."""
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    assert digest == "1820cd9cf47b4abeb78cc26cbeeb17f99de1cbbfc5d7558a8a080ec866e47a41"
    device = torch.device("cpu")
    model = load_model(WEIGHTS, device)
    assert len(model.state_dict()) == 1966
    source = preprocess_one_image(Path("figure/119082_lr.png"), device)
    with torch.inference_mode():
        actual = tensor_to_image(model(source, 4, 4))
    expected = cv2.cvtColor(cv2.imread("figure/119082_sr.png"), cv2.COLOR_BGR2RGB)
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)


def test_official_conversion_matches_upstream(tmp_path):
    """Compare probes from SYSU-SAIL e4f3000, PyTorch 1.1 grid alignment, FP32 CPU."""
    from arbsr.official import convert_official

    output = convert_official(WEIGHTS.with_name("model_150.pt"), tmp_path / "converted.pth.tar")
    model = load_model(output, torch.device("cpu"))
    assert len(model.state_dict()) == 1970
    x = torch.arange(3 * 16 * 18).view(1, 3, 16, 18).float().remainder(251) / 255
    with torch.inference_mode():
        y = model(x, 3.5, 1.5)
    assert y.shape == (1, 3, 24, 63)
    torch.testing.assert_close(y[0, :, 7, 11], torch.tensor([0.32658058, 0.47223204, 0.61789054]), atol=1e-5, rtol=0)
    torch.testing.assert_close(y[0, :, 15, 40], torch.tensor([0.68903273, 0.76597226, 0.03557748]), atol=1e-5, rtol=0)
    assert abs(y.mean().item() - 0.45371759) < 1e-6
