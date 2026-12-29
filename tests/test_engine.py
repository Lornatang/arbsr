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

import cv2
import numpy as np
import pytest
import torch

from arbsr.engine.evaluator import evaluate
from arbsr.engine.predictor import Predictor
from arbsr.engine.trainer import train
from arbsr.utils.checkpoint import read_checkpoint, save_checkpoint


def test_resume_reproduces_continuous_training(experiment, tmp_path):
    """Compare every training component, history, and random stream exactly."""
    full = replace(experiment, training=replace(experiment.training, epochs=2))
    expected = read_checkpoint(train(replace(full, output=str(tmp_path / "full")), device="cpu") / "last.pt")
    first = train(experiment, device="cpu")
    resumed = train(full, device="cpu", resume=first / "last.pt")
    actual = read_checkpoint(resumed / "last.pt")
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if key in {"state_dict", "ema_state_dict", "rng", "optimizer"}:
            _assert_identical(actual[key], value)
        else:
            assert actual[key] == value
    assert actual["updates"] == 4
    assert len(list((resumed / "logs").glob("events.out.tfevents.*"))) == 2
    assert len((resumed / "history.csv").read_text().splitlines()) == 3
    scores = evaluate(full, weights=resumed / "model.pt", device="cpu", output=tmp_path / "images")
    assert scores == (actual["history"][-1]["psnr"], actual["history"][-1]["ssim"])
    export = resumed / "model.pt"
    assert set(read_checkpoint(export, "arbsr.model.v2")) == {"kind", "architecture", "parameters", "state_dict"}
    prediction = tmp_path / "prediction.png"
    Predictor(export, "cpu", width=2).predict(Path(full.data.lr) / "0.png", prediction)
    assert prediction.read_bytes() == (tmp_path / "images" / "0.png").read_bytes()


def test_bad_resume_preserves_output(experiment):
    """Reject finished tasks and changed settings or data without writing any file."""
    last = train(experiment, device="cpu") / "last.pt"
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_amp_training(experiment):
    """Exercise AMP, scaler persistence, and evaluation on a CUDA device."""
    last = train(experiment, device="cuda") / "last.pt"
    state = read_checkpoint(last)
    assert state["scaler"]["scale"] > 0
    assert state["updates"] > 0
    assert state["rng"]["cuda"] is not None
    assert evaluate(experiment, weights=last.parent / "model.pt", device="cuda").psnr == pytest.approx(state["history"][-1]["psnr"], abs=1e-5)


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
    from arbsr.engine.evaluator import Scores

    scores = iter([Scores(20, 0.6), Scores(21, 0.5), Scores(21, 0.7), Scores(20, 0.8)])
    monkeypatch.setattr("arbsr.engine.trainer.score_model", lambda *args: next(scores))
    first = train(experiment, device="cpu")
    best = (first / "best.pt").read_bytes()
    config = replace(experiment, training=replace(experiment.training, epochs=4))
    run = train(config, device="cpu", resume=first / "last.pt")
    assert (run / "best.pt").read_bytes() == best
    state = read_checkpoint(run / "last.pt")
    assert (state["best_psnr"], state["best_ssim"]) == (21, 0.8)


def test_initial_weights_start_new_run(experiment):
    """Keep the model weights while resetting progress for fine-tuning."""
    first = train(experiment, device="cpu")
    fresh = train(experiment, device="cpu", initial_weights=first / "model.pt")
    assert first != fresh
    assert read_checkpoint(fresh / "last.pt")["updates"] == 2
    with pytest.raises(ValueError, match="training"):
        train(experiment, device="cpu", resume=first / "model.pt")


def test_training_rejects_split_overlap(experiment):
    """Catch a renamed exact copy of a validation target in training."""
    duplicate = Path(experiment.data.train) / "renamed.png"
    duplicate.write_bytes((Path(experiment.data.gt) / "0.png").read_bytes())
    with pytest.raises(ValueError, match="also occurs"):
        train(experiment, device="cpu")
    assert not Path(experiment.output).exists()


def test_bad_optimizer_rejected_before_logging(experiment, tmp_path):
    """Reject damaged Adam moments even when tensor shapes of the model are valid."""
    state = read_checkpoint(train(experiment, device="cpu") / "last.pt")
    state["optimizer"]["state"][0]["exp_avg"] = torch.zeros(1)
    bad = tmp_path / "broken.pt"
    save_checkpoint(bad, state)
    new = replace(experiment, training=replace(experiment.training, epochs=2), output=str(tmp_path / "new"))
    with pytest.raises(ValueError, match="Adam moments"):
        train(new, device="cpu", resume=bad)
    assert not Path(new.output).exists()


def test_training_overfits_fixed_patch(experiment):
    """Confirm the optimizer can reduce L1 on one fixed batch."""
    from arbsr.engine.trainer import Trainer

    torch.manual_seed(43)
    options = replace(experiment.training, scales=(2.0,), learning_rate=0.001)
    trainer = Trainer(replace(experiment, training=options), torch.device("cpu"), None, None)
    gt = torch.full((2, 3, 16, 16), 0.6)
    first = trainer.train_batch(gt)
    for _ in range(12):
        last = trainer.train_batch(gt)
    assert last < first
    assert trainer.updates == 13


def test_predictor_folder_and_array(experiment, tmp_path):
    """Use one model for folder, file and array inference without modifying inputs."""
    run = train(experiment, device="cpu")
    predictor = Predictor(run / "model.pt", "cpu", width=2, height=3)
    source = Path(experiment.data.lr)
    destination = tmp_path / "upscaled"
    predictor.predict(source, destination)
    assert sorted(path.name for path in destination.iterdir()) == ["0.png", "1.png"]
    result = predictor(cv2.imread(str(source / "0.png")))
    assert result.shape == (27, 18, 3)
    np.testing.assert_array_equal(result, cv2.imread(str(destination / "0.png")))
    with pytest.raises(ValueError, match="overwrite"):
        predictor.predict(source, source)
    with pytest.raises(ValueError, match="overwrite"):
        evaluate(experiment, weights=run / "model.pt", output=source)
