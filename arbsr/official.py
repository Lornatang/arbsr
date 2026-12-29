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
import io
import re
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .checkpoint import save_checkpoint
from .config import load_config
from .model import ArbSRRCAN

# SYSU-SAIL/ArbSR at e4f3000d839274c4267a53cf24120d61dae8104d, experiment/ArbRCAN/model/model_150.pt
SHA256 = "5236200af42ba91049306b028ebd968fc2862a9e58669389f5cd8b5167776bff"


def _rename(key: str) -> str:
    """Map upstream modules, including the extra pooling layer in local attention blocks."""
    if key.startswith("body.10."):
        return key.replace("body.10.", "conv2.", 1)
    if key.startswith("body."):
        key = re.sub(r"^body\.(\d+)\.body\.", r"trunk.\1.residual_group.", key)
        key = key.replace(".body.", ".residual_channel_attention_block.")
        return key.replace(".conv_du.0.", ".channel_attention_layer.1.").replace(".conv_du.2.", ".channel_attention_layer.3.")
    if key.startswith("sa_adapt."):
        return key.replace("sa_adapt.", "scale_aware_adaption.").replace(".adapt.", ".adaption.")
    if key.startswith("sa_upsample."):
        return key.replace("sa_upsample.", "scale_aware_upsample.").replace(".body.", ".features.")
    return key.replace("head.0.", "conv1.").replace("tail.1.", "conv3.")


def convert_official(source: Path, output: Path) -> Path:
    """Validate the exact upstream archive and export all 1,970 tensors for weights-only loading."""
    if source.resolve() == output.resolve():
        raise ValueError("Conversion requires a separate output file")
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Expected the official ArbRCAN model_150.pt SHA-256")
    # PyTorch 1.1 predates the zip format. Deserialize only the exact bytes verified above.
    original = torch.load(io.BytesIO(payload), weights_only=False, map_location="cpu")
    state = {_rename(key): tensor for key, tensor in original.items()}
    parameters = asdict(replace(load_config().model, official=True))
    model = ArbSRRCAN(**parameters)
    model.load_state_dict(state, strict=True)
    if len(state) != len(original) or state.keys() != model.state_dict().keys():
        raise ValueError("Incomplete or ambiguous upstream mapping")
    save_checkpoint(output, {"kind": "arbsr.model.v1", "architecture": "arbsr_rcan", "parameters": parameters, "state_dict": state})
    return output
