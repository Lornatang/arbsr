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
import argparse

import cv2
import numpy as np
import pytest

from dataset import TestImageDataset as PairedDataset
from scripts.prepare_dataset import main


def test_pairs_reject_different_names(tmp_path):
    """Reject equal-sized directories with different image names."""
    for name in ("gt", "lr"):
        directory = tmp_path / name
        directory.mkdir()
        cv2.imwrite(str(directory / f"{name}.png"), np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(ValueError, match="paired"):
        PairedDataset(tmp_path / "gt", tmp_path / "lr")


def test_prepare_preserves_existing_files(tmp_path):
    """A failed preparation must leave unrelated data untouched."""
    output = tmp_path / "output"
    output.mkdir()
    marker = output / "marker"
    marker.write_bytes(b"keep")
    with pytest.raises((FileExistsError, FileNotFoundError, ValueError)):
        main(argparse.Namespace(output_dir=output, images_dir=tmp_path / "missing"))
    assert marker.read_bytes() == b"keep"
