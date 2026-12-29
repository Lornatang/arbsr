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
        main(argparse.Namespace(output_dir=output, images_dir=tmp_path / "missing", image_size=8, step=4, num_workers=1))
    assert marker.read_bytes() == b"keep"


def test_pairs_match_rgb_and_ignore_sidecars(tmp_path):
    """Read corresponding normalized pixels regardless of creation order."""
    for name, order in (("gt", [1, 2]), ("lr", [2, 1])):
        directory = tmp_path / name
        directory.mkdir()
        for i in order:
            image = np.full((12, 14, 3), (i, 0, 255), np.uint8)
            cv2.imwrite(str(directory / f"{i}.png"), image)
    (directory / "notes.txt").touch()
    data = PairedDataset(tmp_path / "gt", tmp_path / "lr")
    assert len(data) == 2
    assert data[0]["gt"][:, 0, 0].tolist() == pytest.approx([1, 0, 1 / 255])
    assert data[1]["gt"].equal(data[1]["lr"])


def test_sample_batch_shared_crop_and_quantization(monkeypatch):
    """Check width-first scales, common crop offsets and 8-bit rounding."""
    import torch

    from arbsr.data import sample_batch

    choices = iter([1.5, 2.0])
    monkeypatch.setattr("random.choice", lambda _: next(choices))
    torch.manual_seed(12)
    batch = torch.rand(1, 3, 16, 16).expand(2, -1, -1, -1)
    lr, gt, width, height = sample_batch(batch, 8, [1.5, 2.0])
    assert (width, height) == (1.5, 2.0)
    assert gt.shape == (2, 3, 16, 12) and gt[0].equal(gt[1])
    assert lr.shape == (2, 3, 8, 8)
    assert 0 <= lr.min() <= lr.max() <= 1
    assert (lr * 255).round().equal(lr * 255)


def test_prepare_publishes_only_complete_directories(tmp_path):
    """Propagate worker errors, preserve dotted stems and avoid partial datasets."""
    from scripts.prepare_dataset import prepare

    raw = tmp_path / "raw"
    raw.mkdir()
    cv2.imwrite(str(raw / "a.b.png"), np.zeros((12, 12, 3), np.uint8))
    output = tmp_path / "patches"
    corrupt = raw / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="corrupt"):
        prepare(raw, output, 8, 4, 2)
    assert not output.exists()
    corrupt.unlink()
    assert prepare(raw, output, 8, 4, 2) == 4
    assert sorted(p.name for p in output.iterdir()) == [f"a.b_{i:04d}.png" for i in range(1, 5)]
