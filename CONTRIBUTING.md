# Development

Use **Python 3.13** and pip 25.1 or newer to bootstrap the version of uv declared in
[pyproject.toml](pyproject.toml). Run the following commands from the checkout root.
The project environment lives in `.venv/`. CI covers Python 3.12 and 3.13.

```shell
python -m pip install --group uv
uv sync --locked --python 3.13 --extra train --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy arbsr
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

For CUDA 13.2, use `--extra cu132` in place of `--extra cpu`. These mutually exclusive choices select
the PyTorch index in uv. Keep `--no-sync` on subsequent commands to reuse the selected environment.
Declare dependencies in `pyproject.toml` and regenerate `uv.lock` with `uv lock` when they change.

CI installs only the tool groups required by each job. The `dev` group includes those groups plus
pre-commit and pytest-cov. Ruff, mypy and the package build run in separate Ubuntu jobs on Python 3.13.
In parallel, pytest runs on Ubuntu and Windows with Python 3.12 and 3.13.

The default suite uses synthetic RGB images and small networks. It runs offline.
The CUDA AMP test runs when a GPU is available. Optional Git hooks are available through `pre-commit install`.

## Code organization

The [CLI](arbsr/cli.py) parses arguments and calls the same Python API used by library callers.

1. [`train()`](arbsr/engine/trainer.py) loads a [recipe](arbsr/configs/). Each [configuration section](arbsr/config.py)
   validates its fields before the trainer opens a dataset.
2. [`select_device()`](arbsr/engine/runtime.py) resolves the target device. `Trainer.fit()` runs the epoch loop.
   `train_batch()` samples scale factors, computes L1 loss and updates the model.
3. Training validation and standalone evaluation share [`score_model()`](arbsr/engine/evaluator.py).
   Change metric calculations in [quality.py](arbsr/metrics/quality.py) to keep both paths consistent.
4. [checkpoint.py](arbsr/utils/checkpoint.py) handles model loading, RNG state and atomic checkpoints.
   The [engine tests](tests/test_engine.py) compare resumed training with an uninterrupted run.

| Module | Responsibility |
| --- | --- |
| `arbsr/cli.py` | Command arguments and calls to the Python API |
| `arbsr/config.py` | Recipe loading, typed fields and validation |
| `arbsr/configs/` | Packaged training and evaluation settings |
| `arbsr/data/dataset.py` | Image pairs, training patches and arbitrary-scale batch sampling |
| `arbsr/data/prepare.py` | Offline extraction of full-size HR patches |
| `arbsr/models/networks.py` | ArbRCAN, residual attention groups and scale-aware layers |
| `arbsr/metrics/quality.py` | PSNR and SSIM |
| `arbsr/engine/` | Training, evaluation, prediction, device selection and experiment records |
| `arbsr/utils/checkpoint.py` | Pretrained weights, model exports and resumable training state |
| `arbsr/utils/files.py` | Atomic file writes, downloads and checksum verification |
| `arbsr/utils/image.py` | OpenCV conversion, augmentation, cropping and image writes |

Import internal symbols directly from their defining modules. The root `arbsr/__init__.py` exposes the public API
lazily so downloading weights does not import PyTorch. Setuptools discovers subdirectories as implicit namespace packages.

## Naming

- Use `PascalCase` nouns for classes and `snake_case` verbs for functions and methods.
- Prefix private helpers with a single underscore. Keep PyTorch hooks such as `forward` unchanged.
- Name tests `test_<subject>_<behavior>` and place them in the module covering the relevant responsibility.

## Code style

Use `torch.Tensor` in type hints and Google-style docstrings for classes, functions and methods.
Document tensor shapes, value ranges and side effects where they matter. Preserve existing copyright and license notices.
Limit Python lines to 150 characters. Add behavioral tests alongside changes.

## Model releases

The [release workflow](.github/workflows/release-tests.yml) checks the pretrained model on CPU.
It verifies that [Release v1.0.0](https://github.com/Lornatang/arbsr/releases/tag/v1.0.0) ships the same
`SHA256SUMS` as the Python package.
It compares two README images within one 8-bit level and checks selected FP32 values from a reference run.
To run it locally, set `ARBSR_RELEASE_TESTS=1` and execute `uv run --no-sync python -m pytest -q tests/test_release.py`.
The first run downloads the weights if needed.
