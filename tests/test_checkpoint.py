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
from pathlib import Path

import pytest
import torch

from arbsr.utils import files
from arbsr.utils.checkpoint import load_model, read_checkpoint, save_checkpoint


def test_interrupted_checkpoint_preserves_last(tmp_path, monkeypatch):
    """Simulate a partial write without losing the previous readable checkpoint."""
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"kind": "arbsr.training.v2", "architecture": "arbrcan", "parameters": {}, "state_dict": {"x": torch.ones(1)}})
    before = path.read_bytes()

    def interrupt(state, target):
        """Fail after a partial write."""
        target.write_bytes(b"incomplete")
        raise OSError("interrupted")

    monkeypatch.setattr(torch, "save", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        save_checkpoint(path, {})
    assert list(tmp_path.iterdir()) == [path] and path.read_bytes() == before
    assert read_checkpoint(path)["state_dict"]["x"].item() == 1


def test_unverified_weights_are_never_loaded(tmp_path, monkeypatch):
    """Check the exact bytes before allowing pickle deserialization."""
    path = tmp_path / "arbrcan.pt"
    path.write_bytes(b"invalid")
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("unexpected load"))
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(path, torch.device("cpu"))


def test_download_rejects_corruption(tmp_path, monkeypatch):
    """Keep existing files and never publish an incomplete download."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(files, "urlopen", lambda *args, **kwargs: io.BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256"):
        files.download_weights("arbrcan")
    assert not files.WEIGHTS.exists()
    files.WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    files.WEIGHTS.write_bytes(b"existing")
    with pytest.raises(ValueError, match="SHA-256"):
        files.download_weights("arbrcan")
    assert files.WEIGHTS.read_bytes() == b"existing"


@pytest.mark.parametrize("payload", [{"weight": torch.zeros(1)}, {"state_dict": {}}, {"kind": "unknown", "state_dict": {}}])
def test_rejects_incompatible_archives(tmp_path, payload):
    """Only explicitly versioned exports and training snapshots are accepted."""
    path = tmp_path / "unrecognized.pt"
    save_checkpoint(path, payload)
    with pytest.raises(ValueError, match="Expected"):
        load_model(path, torch.device("cpu"))
    with pytest.raises(ValueError, match="Expected"):
        read_checkpoint(path)


def test_download_model_name_and_reuse(tmp_path, monkeypatch, capsys):
    """Use the recipe name for the CLI, verified cache and prediction default."""
    from arbsr.cli import main

    monkeypatch.chdir(tmp_path)
    payload = b"model"
    monkeypatch.setattr(files, "SHA256", hashlib.sha256(payload).hexdigest())

    def fetch(url, *, timeout):
        """Require the model asset from this project's versioned release."""
        assert url == "https://github.com/Lornatang/arbsr/releases/download/v1.0.0/arbrcan.pt"
        return io.BytesIO(payload)

    monkeypatch.setattr(files, "urlopen", fetch)
    main(["download", "arbrcan"])
    expected = Path("results", "pretrained_models", "arbrcan.pt")
    assert Path(capsys.readouterr().out.strip()) == expected
    assert expected.read_bytes() == payload
    monkeypatch.setattr(files, "urlopen", lambda *args, **kwargs: pytest.fail("unexpected download"))
    assert files.download_weights("arbrcan") == expected
    with pytest.raises(ValueError, match="Unknown model"):
        files.download_weights("unknown")
