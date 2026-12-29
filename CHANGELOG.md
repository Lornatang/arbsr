# Changelog

## Unreleased

- Download `arbrcan.pt` from [ArbSR model release v1.0.0](https://github.com/Lornatang/arbsr/releases/tag/v1.0.0).
- Load the ArbRCAN checkpoint directly and verify its SHA-256 before use.
- Use a single packaged CLI and Python API for training, evaluation and prediction.
- Remove the previous checkpoint format, conversion command, root launchers and compatibility imports.
- Store each training run separately. Export inference weights and resumable state in separate files.
- Add CPU regressions for the pretrained model, including fractional and asymmetric prediction.
- Document full-image benchmark results for Set5, Set14 and BSDS100 at 2×, 3× and 4×.
