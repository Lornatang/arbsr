# Development

The CLI and public Python API share the same functions. Use snake_case verbs for functions, PascalCase for classes
and explicit names for learning rates, inputs and weights. Keep serialized layer paths stable.

- `arbsr/config.py` validates immutable YAML sections. `runtime.py` resolves the device.
- `data.py` and `images.py` handle pairing, sampling, normalization and image I/O.
- `model.py` implements the network. `official.py` maps the pinned upstream archive.
- `trainer.py` owns optimizer steps and epoch progress. `checkpoint.py` handles serialization and random streams.
- `evaluation.py` shares scoring across training and testing. `metrics.py` implements PSNR and SSIM.
- Root-level modules retain checkout imports for existing model, dataset and scientific helper users.

Run the offline suite and packaging checks from the root.

```bash
uv sync --locked --python 3.13 --extra train --extra cpu --extra legacy
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync mypy arbsr
uv run --no-sync python -m pytest -q
uv run --no-sync python -m build
```

Use the cu132 extra instead of cpu to exercise CUDA AMP. To run the separate real-weight regressions, place both
source files from [experiments](experiments.md) in `results/pretrained_models` and run
`uv run --no-sync python -m pytest -q tests/released_weights.py`.
The tests compare the archived example within one 8-bit level and asymmetric upstream probes at absolute tolerance 1e-5.
