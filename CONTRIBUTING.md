# Development

Use **Python 3.13** and pip 25.1 or newer to bootstrap the version of uv declared in
[pyproject.toml](pyproject.toml). Run the following commands from the checkout root.
The project environment lives in `.venv/`. The lockfile covers Python 3.12 and 3.13.

```shell
python -m pip install --group uv
uv sync --locked --python 3.13 --extra train --extra cpu
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy arbsr
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

For CUDA 13.2, use `--extra cu132` in place of `--extra cpu`. These mutually exclusive choices
select the PyTorch index in uv. Keep `--no-sync` on subsequent commands to reuse the selected environment.
For other CUDA builds, use the matching wheel index with pip. Keep torch and torchvision versions
together in `pyproject.toml` and regenerate `uv.lock` with `uv lock` when updating dependencies.

CI installs only the tool groups required by each job. The `dev` group includes those same groups plus pre-commit and pytest-cov.
Ruff, mypy and the package build run in separate Ubuntu jobs on Python 3.13. In parallel, pytest runs
on Ubuntu and Windows with Python 3.12 and 3.13. A new push cancels older runs for the same branch or pull request.

The default suite uses synthetic Parquet snapshots and small networks.
It uses no public weights or external services. On systems with Gloo, it also launches a local two-process CPU run.
The fused Adam overflow test runs only when CUDA is available.
The opt-in `tests/test_release.py` suite needs the release weights and benchmark snapshots. Set
`ARBSR_RELEASE_TESTS=1` only on a machine provisioned for full-image inference and run it serially.
Optional Git hooks are available through `pre-commit install`.

## Code organization

The [CLI](arbsr/cli.py) parses arguments and calls the same Python API used by library callers.
Follow a training run through these modules to see where each decision belongs.

1. [`train()`](arbsr/engine/trainer.py) loads a [recipe](arbsr/configs/). Each [configuration section](arbsr/config.py)
   validates its own fields.
2. [`training_context()`](arbsr/engine/runtime.py) resolves the device, rank and process count once.
   `Trainer.fit()` runs the epoch loop. Each `train_epoch()` prepares inputs with `bicubic_downsample()`
   and calls `train_batch()` to update ArbRCAN.
3. Training validation and standalone evaluation share [`evaluate_batches()`](arbsr/engine/evaluator.py).
   Change metric calculations in [quality.py](arbsr/metrics/quality.py) so both paths report consistent scores.
4. [checkpoint.py](arbsr/utils/checkpoint.py) handles model weights and resumable training state.
   `TrainingRecords.save_artifacts()` writes best weights and CSV rows after the checkpoint is committed.
   The [engine tests](tests/test_engine.py) compare resumed training with an uninterrupted run.

Keep data loading and partitioning tests in [test_data.py](tests/test_data.py), image transformations in
[test_image.py](tests/test_image.py) and quality metrics in [test_metrics.py](tests/test_metrics.py).
Use [test_checkpoint.py](tests/test_checkpoint.py) for serialization and recovery checks.

| Module | Responsibility |
| --- | --- |
| `arbsr/cli.py` | Command arguments and calls to the Python API |
| `arbsr/config.py` | Recipe loading, typed fields and validation |
| `arbsr/configs/` | Packaged recipes with pinned data sources and benchmark checks |
| `arbsr/data/dataset.py` | Parquet schema checks, partitions, patch sampling and validation batches |
| `arbsr/models/networks.py` | Residual groups, scale-aware feature adaptation and upsampling |
| `arbsr/metrics/quality.py` | PSNR, SSIM, LPIPS and the evaluation result structure |
| `arbsr/engine/` | Training, evaluation, prediction, device selection and experiment records |
| `arbsr/utils/checkpoint.py` | Portable weights, training state and asynchronous checkpoint writes |
| `arbsr/utils/files.py` | Atomic file writes, release downloads and checksum verification |
| `arbsr/utils/image.py` | Image conversion, cropping, bicubic downsampling and image writes |

Keep implementations in named modules. Import internal symbols directly from their defining modules.
The root `arbsr/__init__.py` exposes the public API lazily so downloading weights does not import PyTorch.
Setuptools discovers the subdirectories as implicit namespace packages.

Group related code by responsibility within these packages. Reuse common operations and avoid single-use forwarding functions.

## Naming

- Use `PascalCase` nouns for classes. Name configuration sections `*Config` and datasets `*Dataset`.
  Give state and result types a specific subject, such as `TrainingProgress` and `EvaluationResult`.
- Use `snake_case` verbs for functions and methods. Use `build_*` for construction, `compute_*` for metrics and paired
  `load_*` and `save_*` names for persisted data. Name conversions by direction, as in `bgr_to_tensor` and `tensor_to_bgr`.
- Prefix private helpers with a single underscore. Keep Python special methods and PyTorch hooks such as `forward` unchanged.
- Name tests `test_<subject>_<behavior>`. Use nouns for fixtures and `make_*` for test data factories.

Ruff checks class and function naming with [N801](https://docs.astral.sh/ruff/rules/non-camel-case-class-name/)
and [N802](https://docs.astral.sh/ruff/rules/non-lowercase-function-name/).

## Code style

Use `import torch` and write `torch.Tensor` in type hints and docstrings. Import `nn` with `from torch import nn` when needed.
Build filesystem paths with `Path(root, directory, filename)`. Pass each component as a separate argument.
Use Google-style docstrings for classes, functions and methods, including test helpers.
Start with a one-line summary. Add `Args:`, `Returns:` or `Yields:`, `Raises:` and `Attributes:` sections when applicable.
Describe tensor shapes, value ranges and side effects where they matter. Explain algorithm choices in nearby comments.
Begin every Python file with the Larry Apache 2.0 header. Put the first line of code directly below the header.
Omit module and package docstrings. Limit each Python line to 150 characters, including indentation, comments and docstrings.
Declare dependencies in `pyproject.toml`. Add behavioral tests alongside changes.

## Model releases

The [release workflow](.github/workflows/release-tests.yml) runs on manual dispatch, a published release
and the first day of each month at 04:17 UTC. Separate CPU runners check the weight files and each scale.
Manual and release runs use Set5 and Set14. The monthly run also covers BSD100 and Urban100.
The tolerances allow 0.006 dB for PSNR and 0.00006 for SSIM against the rounded README table.

For a local run, enable `ARBSR_RELEASE_TESTS=1` and execute `python -m pytest -q tests/test_release.py`.
The evaluator uses CUDA when available. All four datasets run by default.
Use `-k x4` for one scale, or set `ARBSR_RELEASE_DATASETS` to a space-separated list of configured names.
The weights and pinned snapshots download on first use.

The [v1.0.0 release](https://github.com/Lornatang/arbsr/releases/tag/v1.0.0) contains the ArbRCAN model.
Verify tensor shapes, forward outputs and evaluation scores before publishing a new set.
Update the pinned URL and packaged `arbsr/SHA256SUMS` together. Keep experiment checkpoints, datasets
and local model files out of Git.
