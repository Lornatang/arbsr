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
import os
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
import pytest
import torch

from arbsr import Predictor, evaluate, load_config
from arbsr.utils.checkpoint import initialize_model, load_model
from arbsr.utils.files import RELEASE_URL, download_weights

pytestmark = pytest.mark.skipif(os.getenv("ARBSR_RELEASE_TESTS") != "1", reason="Set ARBSR_RELEASE_TESTS=1 to fetch pretrained weights")


def test_release_manifest_matches_package() -> None:
    """Check that manual downloads and the installed CLI use identical checksums."""
    with urlopen(f"{RELEASE_URL}/SHA256SUMS", timeout=30) as response:
        assert response.read() == files("arbsr").joinpath("SHA256SUMS").read_bytes()


@pytest.mark.parametrize("width, height, name", [(4, 4, "sr_119082.png"), (2.5, 3, "sr_119082_w2.5_h3.png")])
def test_arbrcan_examples(width: float, height: float, name: str) -> None:
    """Reproduce each README output with pretrained weights on CPU.

    Args:
        width (float): Horizontal scale factor.
        height (float): Vertical scale factor.
        name (str): Filename of the corresponding README prediction.
    """
    predictor = Predictor(download_weights("arbrcan"), device="cpu", width=width, height=height)
    actual = predictor(Path("assets/119082.png"))
    expected = cv2.imread(f"assets/{name}")
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)


def test_arbrcan_matches_upstream() -> None:
    """Compare probes from SYSU-SAIL e4f3000 with PyTorch 1.1 grid alignment."""
    model = load_model(download_weights("arbrcan"), torch.device("cpu"))
    assert len(model.state_dict()) == 1970
    x = torch.arange(3 * 16 * 18).view(1, 3, 16, 18).float().remainder(251) / 255
    with torch.inference_mode():
        y = model(x, 3.5, 1.5)
    assert y.shape == (1, 3, 24, 63)
    torch.testing.assert_close(y[0, :, 7, 11], torch.tensor([0.32658058, 0.47223204, 0.61789054]), atol=1e-5, rtol=0)
    torch.testing.assert_close(y[0, :, 15, 40], torch.tensor([0.68903273, 0.76597226, 0.03557748]), atol=1e-5, rtol=0)
    assert abs(y.mean().item() - 0.45371759) < 1e-6


def test_backbone_initialization() -> None:
    """Load the shared layers of RCAN x4 and keep the arbitrary-scale head trainable."""
    path = download_weights("rcan-x4")
    assert path.is_file()
    model = initialize_model(load_config().model, None)
    assert model.training and model.sa_upsample.weight_compress.requires_grad
    with torch.no_grad():
        output = model(torch.rand(1, 3, 10, 10), 1.6, 2.5, clamp=False)
    assert output.shape == (1, 3, 25, 16) and torch.isfinite(output).all()


@pytest.mark.parametrize(
    "width,height,expected",
    [
        (2, 2, [(38.28, 0.9616), (34.09, 0.9218), (32.39, 0.9023), (33.09, 0.9372)]),
        (3, 3, [(34.79, 0.9305), (30.63, 0.8480), (29.32, 0.8111), (28.99, 0.8693)]),
        (4, 4, [(32.52, 0.8985), (28.85, 0.7884), (27.75, 0.7433), (26.63, 0.8040)]),
        (1.6, 1.6, [(40.71, 0.9758), (36.72, 0.9535), (34.96, 0.9447), (35.99, 0.9637)]),
        (2.5, 3, [(35.51, 0.9380), (31.27, 0.8633), (29.84, 0.8304), (29.75, 0.8859)]),
    ],
    ids=["x2", "x3", "x4", "fractional", "asymmetric"],
)
def test_benchmarks(width: float, height: float, expected: list[tuple[float, float]]) -> None:
    """Check counts and rounded README scores against the pinned Hub snapshots.

    Args:
        width (float): Horizontal scale factor.
        height (float): Vertical scale factor.
        expected (list[tuple[float, float]]): PSNR and SSIM pairs in the order of the configured benchmarks.
    """
    benchmarks = load_config().evaluation.benchmarks
    names = os.environ.get("ARBSR_RELEASE_DATASETS", "").split() or [b.name for b in benchmarks]
    scores = evaluate("arbrcan", download_weights("arbrcan"), width=width, height=height, datasets=names)
    assert list(scores["datasets"]) == names
    reference = {b.name: (b.expected_count, *values) for b, values in zip(benchmarks, expected, strict=True)}
    for name, actual in scores["datasets"].items():
        count, psnr, ssim = reference[name]
        assert actual["num_images"] == count
        assert actual["psnr"] == pytest.approx(psnr, abs=0.006)
        assert actual["ssim"] == pytest.approx(ssim, abs=0.00006)
