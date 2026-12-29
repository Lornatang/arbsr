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
from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from arbsr.config import Config, DataConfig, load_config


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    """Keep small CPU regressions deterministic and inexpensive."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def experiment(tmp_path):
    """Build a small deterministic experiment with separate training and evaluation images."""
    rng = np.random.default_rng(53)
    for name, size, count in (("train", 22, 4), ("lr", 9, 2), ("gt", 18, 2)):
        directory = tmp_path / name
        directory.mkdir()
        for i in range(count):
            image = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
            assert cv2.imwrite(str(directory / f"{i}.png"), image)
    default = load_config()
    return Config(
        replace(default.model, channels=8, reduce_channels=2, num_rg=1, num_rcab=1),
        DataConfig(str(tmp_path / "train"), str(tmp_path / "gt"), str(tmp_path / "lr"), 2, True),
        replace(default.training, scales=(1.5, 2.0), lr_size=8, batch_size=2, workers=0, epochs=1, step_size=1),
        str(tmp_path / "run"),
    )
