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
import queue
import threading

import torch
from torch.utils.data import DataLoader

from arbsr.data import PairedDataset as TestImageDataset
from arbsr.data import TrainingDataset as TrainValidImageDataset

__all__ = [
    "TrainValidImageDataset",
    "TestImageDataset",
    "PrefetchGenerator",
    "PrefetchDataLoader",
    "CPUPrefetcher",
    "CUDAPrefetcher",
]


class PrefetchGenerator(threading.Thread):
    """A fast data prefetch generator.

    Args:
        generator: Data generator.
        num_data_prefetch_queue (int): How many early data load queues.
    """

    def __init__(self, generator, num_data_prefetch_queue: int) -> None:
        """Initialize the component with the supplied settings."""
        threading.Thread.__init__(self)
        self.queue = queue.Queue(num_data_prefetch_queue)
        self.generator = generator
        self.daemon = True
        self.start()

    def run(self) -> None:
        """Produce batches until the input is exhausted."""
        for item in self.generator:
            self.queue.put(item)
        self.queue.put(None)

    def __next__(self):
        """Read the next queued batch or signal exhaustion."""
        next_item = self.queue.get()
        if next_item is None:
            raise StopIteration
        return next_item

    def __iter__(self):
        """Return the iterator over prefetched batches."""
        return self


class PrefetchDataLoader(DataLoader):
    """A fast data prefetch dataloader.

    Args:
        num_data_prefetch_queue (int): How many early data load queues.
        kwargs (dict): Other extended parameters.
    """

    def __init__(self, num_data_prefetch_queue: int, **kwargs) -> None:
        """Initialize the component with the supplied settings."""
        self.num_data_prefetch_queue = num_data_prefetch_queue
        super(PrefetchDataLoader, self).__init__(**kwargs)

    def __iter__(self):
        """Return the iterator over prefetched batches."""
        return PrefetchGenerator(super().__iter__(), self.num_data_prefetch_queue)


class CPUPrefetcher:
    """Use the CPU side to accelerate data reading.

    Args:
        dataloader (DataLoader): Data loader. Combines a dataset and a sampler, and provides an iterable over the given dataset.
    """

    def __init__(self, dataloader: DataLoader) -> None:
        """Initialize the component with the supplied settings."""
        self.original_dataloader = dataloader
        self.data = iter(dataloader)

    def next(self):
        """Return the next batch or None at the end of a pass."""
        try:
            return next(self.data)
        except StopIteration:
            return None

    def reset(self):
        """Start a fresh pass."""
        self.data = iter(self.original_dataloader)

    def __len__(self) -> int:
        """Count batches in the underlying loader."""
        return len(self.original_dataloader)


class CUDAPrefetcher:
    """Use the CUDA side to accelerate data reading.

    Args:
        dataloader (DataLoader): Data loader. Combines a dataset and a sampler, and provides an iterable over the given dataset.
        device (torch.device): Specify running device.
    """

    def __init__(self, dataloader: DataLoader, device: torch.device):
        """Initialize the component with the supplied settings."""
        self.batch_data = None
        self.original_dataloader = dataloader
        self.device = device

        self.data = iter(dataloader)
        self.stream = torch.cuda.Stream()
        self.preload()

    def preload(self):
        """Transfer the next batch on a background CUDA stream."""
        try:
            self.batch_data = next(self.data)
        except StopIteration:
            self.batch_data = None
            return None

        with torch.cuda.stream(self.stream):
            for k, v in self.batch_data.items():
                if torch.is_tensor(v):
                    self.batch_data[k] = self.batch_data[k].to(self.device, non_blocking=True)

    def next(self):
        """Return the next batch or None at the end of a pass."""
        torch.cuda.current_stream().wait_stream(self.stream)
        batch_data = self.batch_data
        self.preload()
        return batch_data

    def reset(self):
        """Start a fresh pass."""
        self.data = iter(self.original_dataloader)
        self.preload()

    def __len__(self) -> int:
        """Count batches in the underlying loader."""
        return len(self.original_dataloader)
