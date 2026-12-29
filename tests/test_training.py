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
from pathlib import Path

import pytest
import torch

from arbsr.checkpoint import read_checkpoint, save_checkpoint
from arbsr.evaluation import evaluate, predict
from arbsr.trainer import train


def test_resume_reproduces_continuous_training(experiment, tmp_path):
    """Compare every training component, history, and random stream exactly."""
    full = replace(experiment, training=replace(experiment.training, epochs=2))
    expected = read_checkpoint(train(replace(full, output=str(tmp_path / "full")), device="cpu"))
    first = train(experiment, device="cpu")
    resumed = train(full, device="cpu", resume=first)
    actual = read_checkpoint(resumed)
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if key in {"state_dict", "ema_state_dict", "rng", "optimizer"}:
            _assert_identical(actual[key], value)
        else:
            assert actual[key] == value
    assert actual["updates"] == 4
    assert len(list((resumed.parent / "logs").glob("events.out.tfevents.*"))) == 2
    assert len((resumed.parent / "history.csv").read_text().splitlines()) == 3
    scores = evaluate(full, resumed, device="cpu", output=tmp_path / "images")
    assert scores == (actual["history"][-1]["psnr"], actual["history"][-1]["ssim"])
    export = resumed.parent / "model.pth.tar"
    assert set(read_checkpoint(export)) == {"kind", "architecture", "parameters", "state_dict"}
    prediction = predict(export, Path(full.data.lr) / "0.png", tmp_path / "prediction.png", 2, 2)
    assert prediction.read_bytes() == (tmp_path / "images" / "0.png").read_bytes()


def test_bad_resume_preserves_output(experiment):
    """Reject finished tasks and changed settings or data without writing any file."""
    last = train(experiment, device="cpu")
    (last.parent / "history.csv").unlink()
    (last.parent / "marker").write_bytes(b"untouched")

    def contents():
        """Compare directory entries and exact bytes."""
        return {p: p.read_bytes() if p.is_file() else None for p in last.parent.rglob("*")}

    before = contents()
    with pytest.raises(ValueError, match="target"):
        train(experiment, device="cpu", resume=last)
    with pytest.raises(ValueError, match="mutually exclusive"):
        train(experiment, device="cpu", initial_weights=last, resume=last)
    changed = replace(experiment.training, epochs=2, seed=1)
    with pytest.raises(ValueError, match="settings"):
        train(replace(experiment, training=changed), device="cpu", resume=last)
    (Path(experiment.data.train) / "0.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="data"):
        train(replace(experiment, training=replace(changed, seed=0)), device="cpu", resume=last)
    assert contents() == before


def test_interrupted_checkpoint_preserves_last(tmp_path, monkeypatch):
    """Simulate a partial write without losing the previous readable checkpoint."""
    path = tmp_path / "last.pth.tar"
    save_checkpoint(path, {"state_dict": {"x": torch.ones(1)}})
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_amp_training(experiment):
    """Exercise AMP, scaler persistence, and evaluation on a CUDA device."""
    last = train(experiment, device="cuda")
    state = read_checkpoint(last)
    assert state["scaler"]["scale"] > 0
    assert state["updates"] > 0
    assert state["rng"]["cuda"] is not None
    assert evaluate(experiment, last, device="cuda").psnr == pytest.approx(state["history"][-1]["psnr"], abs=1e-5)


def _assert_identical(actual, expected):
    """Compare nested tensors with zero tolerance and metadata by value."""
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_identical(actual[key], expected[key])
    elif isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        assert actual == expected


def test_best_requires_two_strict_records(experiment, monkeypatch):
    """A higher individual maximum or a tie must not replace the best file."""
    from arbsr.evaluation import Scores

    scores = iter([Scores(20, 0.6), Scores(21, 0.5), Scores(21, 0.7), Scores(20, 0.8)])
    monkeypatch.setattr("arbsr.trainer.score_model", lambda *args: next(scores))
    last = train(replace(experiment, training=replace(experiment.training, epochs=4)), device="cpu")
    assert read_checkpoint(last.parent / "best.pth.tar")["epoch"] == 1
    state = read_checkpoint(last)
    assert (state["best_psnr"], state["best_ssim"]) == (21, 0.8)


def test_initial_weights_and_legacy_resume(experiment, tmp_path):
    """Legacy weights start fresh, legacy full archives preserve existing optimizer progress."""
    last = train(experiment, device="cpu")
    state = read_checkpoint(last)
    legacy = tmp_path / "legacy.pth.tar"
    keys = ("epoch", "best_psnr", "best_ssim", "state_dict", "ema_state_dict", "optimizer", "scheduler")
    save_checkpoint(legacy, {key: state[key] for key in keys})
    with pytest.warns(UserWarning, match="Legacy"):
        resumed = train(replace(experiment, training=replace(experiment.training, epochs=2)), device="cpu", resume=legacy)
    assert read_checkpoint(resumed)["updates"] == 4
    fresh = train(replace(experiment, output=str(tmp_path / "fresh")), device="cpu", initial_weights=legacy)
    assert read_checkpoint(fresh)["updates"] == 2
    del state["state_dict"]["conv1.weight"]
    save_checkpoint(legacy, {"state_dict": state["state_dict"]})
    with pytest.raises(RuntimeError, match="conv1.weight"):
        train(replace(experiment, output=str(tmp_path / "bad")), device="cpu", initial_weights=legacy)
    assert not (tmp_path / "bad").exists()


def test_training_rejects_split_overlap(experiment):
    """Catch a renamed exact copy of a validation target in training."""
    duplicate = Path(experiment.data.train) / "renamed.png"
    duplicate.write_bytes((Path(experiment.data.gt) / "0.png").read_bytes())
    with pytest.raises(ValueError, match="also occurs"):
        train(experiment, device="cpu")
    assert not Path(experiment.output).exists()


def test_bad_optimizer_rejected_before_logging(experiment, tmp_path):
    """Reject damaged Adam moments even when tensor shapes of the model are valid."""
    state = read_checkpoint(train(experiment, device="cpu"))
    state["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
    bad = tmp_path / "broken.pth.tar"
    save_checkpoint(bad, state)
    new = replace(experiment, training=replace(experiment.training, epochs=2), output=str(tmp_path / "new"))
    with pytest.raises(ValueError, match="Adam moments"):
        train(new, device="cpu", resume=bad)
    assert not Path(new.output).exists()


def test_training_overfits_fixed_patch(experiment):
    """Confirm the optimizer can reduce L1 on one fixed batch."""
    from arbsr.trainer import Trainer

    torch.manual_seed(43)
    options = replace(experiment.training, scales=(2.0,), learning_rate=0.001)
    trainer = Trainer(replace(experiment, training=options), torch.device("cpu"), None, None)
    gt = torch.full((2, 3, 16, 16), 0.6)
    first = trainer.train_batch(gt)
    for _ in range(12):
        last = trainer.train_batch(gt)
    assert last < first
    assert trainer.updates == 13
