# Changelog

## Unreleased

- Require Python 3.13.x and PyTorch 2.16.0 or later.
- Read pinned DIV2K training originals and four full-image benchmarks directly from Hugging Face Parquet snapshots.
- Train with RCAN initialization, integer warm-up and 60 scale pairs. Evaluate equal and unequal factors using aligned bicubic pairs.
- Add mixed-size folder batches, fractional tiling, multi-process training, EMA selection, LPIPS and recoverable epoch records.
- Replace patch preparation and ad hoc image directories with the packaged recipe. Training exports and snapshots now use version 3.

- Download `arbrcan.pt` from [ArbSR model release v1.0.0](https://github.com/Lornatang/arbsr/releases/tag/v1.0.0).
- Load the ArbRCAN checkpoint directly and verify its SHA-256 before use.
- Use a single packaged CLI and Python API for training, evaluation and prediction.
- Remove the previous checkpoint format, conversion command, root launchers and compatibility imports.
- Store each training run separately. Export inference weights and resumable state in separate files.
- Add CPU regressions for the pretrained model, including fractional and asymmetric prediction.
- Document full-image benchmark results for Set5, Set14 and BSD100 at 2×, 3× and 4×.
