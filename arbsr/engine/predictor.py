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
from pathlib import Path

import numpy as np
import torch

from arbsr.engine.runtime import select_device
from arbsr.utils.checkpoint import load_model
from arbsr.utils.files import WEIGHTS
from arbsr.utils.image import bgr_to_tensor, image_paths, save_image, tensor_to_bgr


class Predictor:
    """Reuse one ArbRCAN model for files, folders and OpenCV arrays."""

    def __init__(self, weights: str | Path = WEIGHTS, device: str = "auto", *, width: float = 4, height: float | None = None) -> None:
        """Load one model for repeated prediction.

        Args:
            weights: Pretrained weights or model export.
            device: Automatic selection, CPU or a CUDA device.
            width: Horizontal scale factor.
            height: Vertical scale factor. Defaults to the horizontal factor.
        """
        self.weights = Path(weights)
        self.device = select_device(device)
        self.model = load_model(self.weights, self.device)
        self.width = width
        self.height = height

    @torch.inference_mode()
    def __call__(self, image: np.ndarray | Path) -> np.ndarray:
        """Upscale a file or a uint8 BGR array and return a uint8 BGR array."""
        tensor = bgr_to_tensor(image).unsqueeze(0).to(self.device, memory_format=torch.channels_last)
        return tensor_to_bgr(self.model(tensor, self.width, self.height)[0])

    def predict(self, source: str | Path, output: str | Path) -> None:
        """Upscale a file or every image in a directory without overwriting inputs."""
        source, output = Path(source), Path(output)
        directory = source.is_dir()
        paths = image_paths(source) if directory else [source]
        inputs = {path.resolve() for path in paths} | {self.weights.resolve()}
        for path in paths:
            target = output / path.name if directory else output
            if target.resolve() in inputs:
                raise ValueError("Prediction output cannot overwrite an input")
            save_image(target, self(path))
