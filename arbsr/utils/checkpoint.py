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
import csv
import io
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from arbsr.config import ModelConfig, load_config
from arbsr.models.networks import ArbRCAN
from arbsr.utils.files import WEIGHTS, stage_output_file, verify_weights

TRAINING_KIND = "arbsr.training.v2"
MODEL_KIND = "arbsr.model.v2"


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Persist one complete snapshot without truncating an earlier one."""
    with stage_output_file(path) as temporary:
        torch.save(state, temporary)


def save_epoch(output: Path, state: dict[str, Any], is_best: bool) -> None:
    """Publish the resumable snapshot before any derived files."""
    save_checkpoint(output / "last.pt", state)
    export = {
        "kind": MODEL_KIND,
        "architecture": state["architecture"],
        "parameters": state["parameters"],
        "state_dict": state["state_dict"],
    }
    save_checkpoint(output / "model.pt", export)
    if is_best:
        save_checkpoint(output / "best.pt", export)
    with stage_output_file(output / "history.csv") as temporary, temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=state["history"][0].keys())
        writer.writeheader()
        writer.writerows(state["history"])


def read_checkpoint(path: str | Path, kind: str = TRAINING_KIND) -> dict[str, Any]:
    """Validate a project model export or complete training snapshot."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("kind") != kind or state.get("architecture") != "arbrcan":
        raise ValueError(f"Expected {kind} checkpoint: {path}")
    if not {"parameters", "state_dict"} <= state.keys():
        raise ValueError(f"Incomplete checkpoint: {path}")
    return state


def load_model(path: str | Path, device: torch.device, expected: ModelConfig | None = None) -> ArbRCAN:
    """Load the pretrained state dict directly or reconstruct a trained model export."""
    path = Path(path)
    if path.name == WEIGHTS.name:
        payload = path.read_bytes()
        verify_weights(payload)
        # The upstream PyTorch 1.1 archive needs pickle. Only load the exact bytes verified above.
        state = torch.load(io.BytesIO(payload), weights_only=False, map_location="cpu")
        config = load_config().model
    else:
        export = read_checkpoint(path, MODEL_KIND)
        config = ModelConfig(**export["parameters"])
        state = export["state_dict"]
    if expected is not None and expected != config:
        raise ValueError("Model configuration does not match checkpoint parameters")
    model = ArbRCAN(**asdict(config))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def capture_rng(device: torch.device) -> dict[str, Any]:
    """Encode RNGs using only primitives and tensors supported by weights_only."""
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), pos, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state: dict[str, Any], device: torch.device) -> None:
    """Restore streams after construction and before creating the next epoch iterator."""
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
