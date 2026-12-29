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
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
import torch

from .config import ModelConfig, load_config
from .model import ArbSRRCAN


@contextmanager
def atomic_path(path: Path) -> Iterator[Path]:
    """Replace a destination only after its temporary sibling is closed successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Persist one complete snapshot without truncating an earlier one."""
    with atomic_path(path) as temporary:
        torch.save(state, temporary)


def read_checkpoint(path: str | Path) -> dict[str, Any]:
    """Read a tensor-only state dict, legacy archive or versioned snapshot on CPU."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid ArbSR weights: {path}")
    if "state_dict" not in state:
        if not all(isinstance(v, torch.Tensor) for v in state.values()):
            raise ValueError(f"Missing state_dict: {path}")
        return {"state_dict": state}
    if state.get("architecture", "arbsr_rcan") != "arbsr_rcan":
        raise ValueError("Incompatible model architecture")
    return state


def load_model(path: str | Path, device: torch.device, config: ModelConfig | None = None, *, strict_config: bool = False) -> ArbSRRCAN:
    """Strictly reconstruct an evaluation model, using the default recipe for legacy weights."""
    state = read_checkpoint(path)
    if "parameters" in state:
        if strict_config and config is not None and asdict(config) != state["parameters"]:
            raise ValueError("Model configuration does not match checkpoint parameters")
        config = ModelConfig(**state["parameters"])
    model = ArbSRRCAN(**asdict(config or load_config().model))
    model.load_state_dict(state["state_dict"], strict=True)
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
