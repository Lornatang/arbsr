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
import pytest
import torch

from arbsr.models.networks import ArbRCAN


@pytest.mark.parametrize(
    "shape, scales, expected",
    [
        ((10, 12), (2.0, 1.5), (15, 24)),
        ((9, 11), (2.0, 2.0), (18, 22)),
        ((10, 12), (1.5,), (15, 18)),
        ((10, 12), (2.0, 2.0), (20, 24)),
    ],
)
def test_model_scales_and_gradients(shape: tuple[int, int], scales: tuple[float, ...], expected: tuple[int, int]) -> None:
    """Scale width and height independently with finite gradients.

    Args:
        shape (tuple[int, int]): LR height and width.
        scales (tuple[float, ...]): Horizontal and optional vertical scale factors.
        expected (tuple[int, int]): Expected output height and width.
    """
    torch.manual_seed(1729)
    model = ArbRCAN(channels=8, reduce_channels=2, num_rcab=1, num_rg=1)
    x = torch.rand(2, 3, *shape, requires_grad=True)
    y = model(x, *scales)
    assert y.shape == (2, 3, *expected)
    assert 0 <= y.min() <= y.max() <= 1
    y.mean().backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters())


def test_arbrcan_uses_reciprocal_height_first() -> None:
    """Preserve the original checkpoint's scale convention and RGB affine transforms."""
    model = ArbRCAN(channels=8, reduce_channels=2, num_rcab=1, num_rg=1).eval()
    seen = []
    model.sa_adapt[0].adapt.routing.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    x = torch.rand(1, 3, 8, 10)
    with torch.inference_mode():
        result = model(x, 4, 2)
    assert result.shape == (1, 3, 16, 40)
    torch.testing.assert_close(seen[0], torch.tensor([[0.5, 0.25]]))
    assert "sub_mean.weight" in model.state_dict() and "add_mean.bias" in model.state_dict()


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf"), 0.001])
def test_invalid_scale_rejected(scale: float) -> None:
    """Reject nonpositive, nonfinite and empty output dimensions before upsampling.

    Args:
        scale (float): Invalid factor passed to the upsampler.
    """
    model = ArbRCAN(channels=8, reduce_channels=2, num_rcab=1, num_rg=1)
    with pytest.raises(ValueError, match="[Ss]cale"):
        model(torch.rand(1, 3, 9, 11), 2, scale)
