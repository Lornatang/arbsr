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
import subprocess
import sys

import pytest

from arbsr import load_config


def test_recipe_overrides_are_local(tmp_path):
    """Preserve the original defaults unless a field is explicitly changed."""
    path = tmp_path / "recipe.yaml"
    path.write_text("training: {epochs: 2, workers: 0}")
    modified = load_config(path)
    default = load_config()
    assert default.model.channels == 64 and default.model.num_rg == 10 and default.model.num_rcab == 20
    assert default.training.epochs == 1000 and default.training.workers == 4
    assert default.training.scales == tuple(i / 10 for i in range(11, 41))
    assert modified.training.epochs == 2 and modified.training.workers == 0
    assert modified.training.step_size == default.training.step_size == 200
    assert modified.data.scale == 4 and modified.data.y_only


@pytest.mark.parametrize(
    "setting, field",
    [
        ("training: {batch_size: true}", "batch_size"),
        ("training: {scales: []}", "scales"),
        ("training: {betas: [0.5, 1]}", "betas"),
        ("training: {gamma: .nan}", "gamma"),
        ("training: {learning_rate: .inf}", "learning_rate"),
        ("model: {channels: 4}", "channels"),
        ("data: {y_only: 1}", "y_only"),
        ("data: {scale: false}", "scale"),
        ("data: {typo: 4}", "typo"),
        ("output: ''", "output"),
    ],
)
def test_recipe_rejects_invalid_values(setting, field, tmp_path):
    """Identify the invalid field before accessing datasets or creating log files."""
    path = tmp_path / "recipe.yaml"
    path.write_text(setting)
    with pytest.raises(ValueError, match=field):
        load_config(path)


@pytest.mark.parametrize("entry", [[], ["download"], ["prepare"], ["train"], ["evaluate"], ["predict"]])
def test_cli_help(entry):
    """Keep every subcommand discoverable through the package entry point."""
    result = subprocess.run([sys.executable, "-m", "arbsr", *entry, "--help"], capture_output=True, text=True, check=True)
    assert "usage: arbsr" in result.stdout
