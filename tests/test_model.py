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
import pytest
import torch

from model import arbsr_rcan


@pytest.mark.parametrize(
    "shape, scales, expected",
    [
        ((10, 12), (2.0, 1.5), (15, 24)),
        ((9, 11), (2.0, 2.0), (18, 22)),
        ((10, 12), (1.5,), (15, 18)),
        ((10, 12), (2.0, 2.0), (20, 24)),
    ],
)
def test_model_scales_and_gradients(shape, scales, expected):
    """Scale width and height independently with finite gradients."""
    torch.manual_seed(1729)
    model = arbsr_rcan(channels=8, reduce_channels=2, num_rcab=1, num_rg=1)
    x = torch.rand(2, 3, *shape, requires_grad=True)
    y = model(x, *scales)
    assert y.shape == (2, 3, *expected)
    assert 0 <= y.min() <= y.max() <= 1
    y.mean().backward()
    assert x.grad.isfinite().all()
    assert all(p.grad.isfinite().all() for p in model.parameters())
