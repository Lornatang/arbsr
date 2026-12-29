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
import shutil
from enum import Enum
from pathlib import Path

from arbsr.checkpoint import atomic_path, read_checkpoint
from arbsr.checkpoint import save_checkpoint as save_snapshot

__all__ = ["load_state_dict", "make_directory", "save_checkpoint", "Summary", "AverageMeter", "ProgressMeter"]


def load_state_dict(model, model_weights_path, ema_model=None, optimizer=None, scheduler=None, load_mode=None):
    """Load weights strictly while retaining the historical return tuple for direct callers."""
    checkpoint = read_checkpoint(model_weights_path)
    model.load_state_dict(checkpoint["state_dict"])
    if load_mode != "resume":
        return model
    if optimizer is None:
        raise ValueError("An optimizer is required for resume")
    optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if ema_model is not None:
        ema_model.load_state_dict(checkpoint["ema_state_dict"])
    return model, ema_model, checkpoint["epoch"], checkpoint["best_psnr"], checkpoint["best_ssim"], optimizer, scheduler


def make_directory(dir_path: str) -> None:
    """Create the directory and missing parents."""
    Path(dir_path).mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    state_dict: dict,
    file_name: str,
    samples_dir: str,
    results_dir: str,
    best_file_name: str,
    last_file_name: str,
    is_best: bool = False,
    is_last: bool = False,
) -> None:
    """Atomically publish legacy epoch archives and optional named copies."""
    checkpoint_path = Path(samples_dir, file_name)
    save_snapshot(checkpoint_path, state_dict)
    for enabled, name in ((is_last, last_file_name), (is_best, best_file_name)):
        if enabled:
            with atomic_path(Path(results_dir, name)) as temporary:
                shutil.copyfile(checkpoint_path, temporary)


class Summary(Enum):
    """Select the reduction displayed for a meter."""

    NONE = 0
    AVERAGE = 1
    SUM = 2
    COUNT = 3


class AverageMeter(object):
    """Accumulate a sample-weighted average."""

    def __init__(self, name, fmt=":f", summary_type=Summary.AVERAGE):
        """Initialize the component with the supplied settings."""
        self.name = name
        self.fmt = fmt
        self.summary_type = summary_type
        self.reset()

    def reset(self):
        """Start a fresh pass."""
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        """Record a value with sample weight n."""
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        """Format the latest and average values."""
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)

    def summary(self):
        """Format the requested summary reduction."""
        if self.summary_type is Summary.NONE:
            fmtstr = ""
        elif self.summary_type is Summary.AVERAGE:
            fmtstr = "{name} {avg:.2f}"
        elif self.summary_type is Summary.SUM:
            fmtstr = "{name} {sum:.2f}"
        elif self.summary_type is Summary.COUNT:
            fmtstr = "{name} {count:.2f}"
        else:
            raise ValueError(f"Invalid summary type {self.summary_type}")

        return fmtstr.format(**self.__dict__)


class ProgressMeter(object):
    """Render named measurements alongside batch progress."""

    def __init__(self, num_batches, meters, prefix=""):
        """Initialize the component with the supplied settings."""
        self.batch_fmtstr = self._get_batch_fmtstr(num_batches)
        self.meters = meters
        self.prefix = prefix

    def display(self, batch):
        """Print progress for one batch."""
        entries = [self.prefix + self.batch_fmtstr.format(batch)]
        entries += [str(meter) for meter in self.meters]
        print("\t".join(entries))

    def display_summary(self):
        """Print all final reductions."""
        entries = [" *"]
        entries += [meter.summary() for meter in self.meters]
        print(" ".join(entries))

    def _get_batch_fmtstr(self, num_batches):
        """Align batch numbers to the width of the total."""
        num_digits = len(str(num_batches // 1))
        fmt = "{:" + str(num_digits) + "d}"
        return "[" + fmt + "/" + fmt.format(num_batches) + "]"
