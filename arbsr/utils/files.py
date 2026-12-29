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
import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from arbsr.config import PRETRAINED_DIR

RELEASE_URL = "https://github.com/Lornatang/arbsr/releases/download/v1.0.0"
SHA256, FILENAME = files("arbsr").joinpath("SHA256SUMS").read_text(encoding="utf-8").split()
WEIGHTS = PRETRAINED_DIR / FILENAME
BACKBONE = PRETRAINED_DIR / "rcan-x4.pt"
BACKBONE_URL = "https://raw.githubusercontent.com/SYSU-SAIL/ArbSR/e4f3000d839274c4267a53cf24120d61dae8104d/model/RCAN_BIX4.pt"
BACKBONE_SHA256 = "a9a7a8eea1dec8095188bea299a4dc590974d7dbc2fce89bfad5a1dc9b843c18"


@contextmanager
def stage_output_file(path: Path) -> Iterator[Path]:
    """Replace a destination only after its temporary sibling is closed successfully.

    Args:
        path (Path): Destination path for the completed file.

    Yields:
        Path: Sibling temporary file, published atomically when the context exits successfully.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_weights(payload: bytes, *, backbone: bool = False) -> None:
    """Authenticate the exact bytes before loading either pinned PyTorch archive.

    Args:
        payload (bytes): Exact bytes to verify before deserialization.
        backbone (bool, optional): Select the pinned RCAN initializer digest instead of the ArbRCAN digest.

    Raises:
        ValueError: If the payload does not match the pinned SHA-256 digest.
    """
    if hashlib.sha256(payload).hexdigest() != (BACKBONE_SHA256 if backbone else SHA256):
        raise ValueError(f"SHA-256 mismatch for {(BACKBONE if backbone else WEIGHTS).name}")


def download_weights(model: str) -> Path:
    """Cache a verified inference model or the initialization used for training.

    Args:
        model (str): Model name accepted by the download command.

    Returns:
        Path: Path to the verified local model file.

    Raises:
        ValueError: If the name is unknown or a checksum fails.
    """
    if model not in (WEIGHTS.stem, BACKBONE.stem):
        raise ValueError(f"Unknown model: {model}")
    backbone = model == BACKBONE.stem
    target = BACKBONE if backbone else WEIGHTS
    if target.is_file():
        verify_weights(target.read_bytes(), backbone=backbone)
        return target
    url = BACKBONE_URL if backbone else f"{RELEASE_URL}/{WEIGHTS.name}"
    with urlopen(url, timeout=90) as response:
        payload = response.read()
    verify_weights(payload, backbone=backbone)
    with stage_output_file(target) as temporary:
        temporary.write_bytes(payload)
    return target
