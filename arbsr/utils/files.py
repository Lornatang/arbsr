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
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from arbsr.config import PRETRAINED_DIR

MODEL_URL = "https://raw.githubusercontent.com/SYSU-SAIL/ArbSR/e4f3000d839274c4267a53cf24120d61dae8104d/experiment/ArbRCAN/model/model_150.pt"
SHA256, FILENAME = files("arbsr").joinpath("SHA256SUMS").read_text(encoding="utf-8").split()
WEIGHTS = PRETRAINED_DIR / FILENAME


@contextmanager
def stage_output_file(path: Path) -> Iterator[Path]:
    """Replace a destination only after its temporary sibling is closed successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_weights(payload: bytes) -> None:
    """Reject any bytes other than the pinned ArbRCAN checkpoint."""
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for {WEIGHTS.name}")


def download_weights(model: str) -> Path:
    """Fetch pretrained weights or reuse a verified local copy."""
    if model != WEIGHTS.stem:
        raise ValueError(f"Unknown model: {model}")
    if WEIGHTS.is_file():
        verify_weights(WEIGHTS.read_bytes())
        return WEIGHTS
    with urlopen(MODEL_URL, timeout=90) as response:
        payload = response.read()
    verify_weights(payload)
    with stage_output_file(WEIGHTS) as temporary:
        temporary.write_bytes(payload)
    return WEIGHTS
