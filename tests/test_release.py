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
import os
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pytest
import torch

from arbsr import Predictor
from arbsr.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("ARBSR_RELEASE_TESTS") != "1", reason="Set ARBSR_RELEASE_TESTS=1 to fetch pretrained weights")


def test_release_manifest_matches_package():
    """Check that manual downloads and the installed CLI use identical checksums."""
    with urlopen(f"{RELEASE_URL}/SHA256SUMS", timeout=30) as response:
        assert response.read() == files("arbsr").joinpath("SHA256SUMS").read_bytes()


@pytest.mark.parametrize("width, height, name", [(4, 4, "sr_119082.png"), (2.5, 3, "sr_119082_w2.5_h3.png")])
def test_arbrcan_examples(width, height, name):
    """Reproduce each README output with pretrained weights on CPU."""
    predictor = Predictor(download_weights("arbrcan"), device="cpu", width=width, height=height)
    actual = predictor(Path("assets/119082.png"))
    expected = cv2.imread(f"assets/{name}")
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)


def test_arbrcan_matches_upstream():
    """Compare probes from SYSU-SAIL e4f3000 with PyTorch 1.1 grid alignment."""
    model = Predictor(download_weights("arbrcan"), device="cpu").model
    assert len(model.state_dict()) == 1970
    x = torch.arange(3 * 16 * 18).view(1, 3, 16, 18).float().remainder(251) / 255
    with torch.inference_mode():
        y = model(x, 3.5, 1.5)
    assert y.shape == (1, 3, 24, 63)
    torch.testing.assert_close(y[0, :, 7, 11], torch.tensor([0.32658058, 0.47223204, 0.61789054]), atol=1e-5, rtol=0)
    torch.testing.assert_close(y[0, :, 15, 40], torch.tensor([0.68903273, 0.76597226, 0.03557748]), atol=1e-5, rtol=0)
    assert abs(y.mean().item() - 0.45371759) < 1e-6
