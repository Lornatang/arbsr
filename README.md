# ArbSR

Train ArbRCAN and upscale RGB images at fractional or unequal horizontal and vertical scales in PyTorch.
One network handles all scale pairs. The [recipe](arbsr/configs/arbrcan.yaml) follows the integer warm-up and
arbitrary-scale training schedule from [Wang et al.][paper]. The implementation uses RGB images in [0, 1].

[Pretrained models][release] · [Datasets](#datasets) · [Experiment guide](docs/experiments.md) · [Development](CONTRIBUTING.md)
· [Code organization](CONTRIBUTING.md#code-organization)

## Quick start

We recommend **Python 3.13**. The project supports Python 3.12 and 3.13 only.
The project pins PyTorch 2.16.0 and TorchVision 0.29.2.
See [installation with uv](CONTRIBUTING.md) for locked CPU and CUDA environments.
If you already have a checkout, start at the installation step in the project root.
The installation includes the `arbsr` command. You can also use `python -m arbsr`.

```shell
git clone https://github.com/Lornatang/arbsr.git
cd arbsr
python -m pip install -e .
arbsr download arbrcan
arbsr predict --input assets/119082.png --output results/119082-x4.png
arbsr predict --input assets/119082.png --output results/119082-w2.5-h3.png --width 2.5 --height 3
```

| Input | ArbRCAN 4× | ArbRCAN 2.5× wide, 3× high |
| :---: | :---: | :---: |
| <img src="assets/119082.png" width="180" alt="Input image"> | <img src="assets/sr_119082.png" width="180" alt="ArbRCAN at 4×"> | <img src="assets/sr_119082_w2.5_h3.png" width="180" alt="ArbRCAN at horizontal 2.5× and vertical 3×"> |

Prediction selects CUDA when available. Use `--device cpu` for the CPU or `--device cuda:1` to select a GPU.
Prediction uses mixed FP16 precision on CUDA and FP32 on CPU. Benchmark evaluation stays in FP32.
The default scale is 4×. Pass `--width` alone to scale both axes or add `--height` for a different vertical factor.
A folder processes one image at a time by default. Use `--batch-size` to batch matching sizes,
or `--tile-size` to process a large image in smaller regions.

```shell
arbsr predict --input images --output results/upscaled --width 1.6 --batch-size 2
arbsr predict --input large.png --output results/large-x4.png --tile-size 128
```

Tiles include 32 input pixels of context on each edge by default. A smaller `--tile-overlap` saves memory but
may introduce seams. Channel attention uses tile statistics, so tiled results can differ from full images.
The final image must still fit in host memory.

## Model weights

[Release v1.0.0][release] distributes [arbrcan.pt][weights] and a [SHA-256 manifest][checksums].
The downloader verifies each file before use and reuses verified local copies.

| Network | Download name | Use |
| --- | --- | --- |
| ArbRCAN | `arbrcan` | Prediction, evaluation and fine-tuning at arbitrary scales |
| [RCAN 4×][backbone] | `rcan-x4` | Initialize shared layers for training |

Use `arbsr download all` to fetch both files into `results/pretrained_models/`.
Only `arbrcan` is needed for prediction and evaluation.

## Datasets

Training and evaluation read embedded images from Hugging Face Parquet snapshots. The recipe pins each revision
and split. The first run downloads the required shards and builds a memory-mapped Arrow cache.
Use a [local Parquet snapshot](docs/experiments.md#local-snapshots) to supply your own data.

| Source | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/DIV2K](https://huggingface.co/datasets/ChangyuLiu/DIV2K) | `train` | 800 training originals under `DIV2K_train_HR/` |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |
| [ChangyuLiu/Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100) | `test` | 100 stored bicubic pairs per scale |

Training validates on all four benchmarks after each epoch. Standalone evaluation loads only the selected benchmarks.
The reader resolves numbered shards inside each snapshot's `data/` directory. The paper also evaluates on Manga109.
Supply a local snapshot of that dataset to include it.

## Evaluate

Use the built-in recipe name `arbrcan` or pass the path to a custom YAML file.
The [recipe](arbsr/configs/) ships with the Python package. The CLI and Python API use the same loader.

```shell
python -m pip install -e ".[data]"
arbsr download arbrcan
arbsr evaluate --config arbrcan
arbsr evaluate --config arbrcan --width 1.6
arbsr evaluate --config arbrcan --width 2.5 --height 3 --datasets Set5 Set14 --output results/evaluation
arbsr evaluate --config arbrcan --width 4 --paper
```

Each result includes the image count, PSNR and SSIM. The reported mean weights each benchmark equally.
Install `.[train]` and pass `--lpips` to also measure full-image RGB LPIPS using SqueezeNet. Lower LPIPS is better.

### Benchmark results

We evaluated [ArbRCAN v1.0.0][release] on full images in FP32 without self-ensemble.
Each score averages the image scores in one dataset. We crop the ceiling of the horizontal factor from each
vertical edge and the ceiling of the vertical factor from each horizontal edge before computing Y-channel PSNR and SSIM.

At 2×, 3× and 4× the default uses stored bicubic pairs and floating-point predictions.
Other scales use regenerated pairs and 8-bit predictions. Use `--paper` for this protocol at integer scales too.
The pinned benchmarks provide cropped GT images. We use the 2× references for regeneration, so their borders can
differ from the uncropped originals used in the paper.

| Model | Width × height | Set5 PSNR (dB) | Set5 SSIM | Set14 PSNR (dB) | Set14 SSIM | BSD100 PSNR (dB) | BSD100 SSIM | Urban100 PSNR (dB) | Urban100 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArbRCAN | 2 × 2 | 38.28 | 0.9616 | 34.09 | 0.9218 | 32.39 | 0.9023 | 33.09 | 0.9372 |
| ArbRCAN | 3 × 3 | 34.79 | 0.9305 | 30.63 | 0.8480 | 29.32 | 0.8111 | 28.99 | 0.8693 |
| ArbRCAN | 4 × 4 | 32.52 | 0.8985 | 28.85 | 0.7884 | 27.75 | 0.7433 | 26.63 | 0.8040 |
| ArbRCAN | 1.6 × 1.6 | 40.71 | 0.9758 | 36.72 | 0.9535 | 34.96 | 0.9447 | 35.99 | 0.9637 |
| ArbRCAN | 2.5 × 3 | 35.51 | 0.9380 | 31.27 | 0.8633 | 29.84 | 0.8304 | 29.75 | 0.8859 |

See the [evaluation protocol](docs/experiments.md#evaluation-protocol) for revision pins, metric definitions and reproduction steps.

## Train

Each global batch contains 16 random crops with a shared scale pair. The training device generates
50 × 50 LR patches with antialiased bicubic filtering. The model starts from the shared layers of RCAN 4×.
The [training schedule](docs/experiments.md#arbitrary-scale-training) uses Adam, pixel L1 and 1,000 batches per epoch.

| Stage | Epochs | Learning rate | Scale sampling |
| --- | ---: | --- | --- |
| Warm-up | 1 | 5e-5 | Equal factors of 2, 3 or 4 |
| Arbitrary scales | 2–150 | 1e-4, halved after epochs 30, 60, 90 and 120 | 30 equal and 30 unequal ordered pairs |

```shell
python -m pip install -e ".[train]"
arbsr download rcan-x4
arbsr train --config arbrcan
```

CUDA training uses mixed precision by default, channels-last convolutions, cuDNN tuning and fused Adam.
With Triton on supported CUDA systems, PyTorch compiles the fixed-size residual groups on first use.
Adjust the [loader and batch settings](docs/experiments.md#training-performance) to fit your hardware.

For two GPUs, launch one process per GPU. The default global batch of 16 gives each GPU eight patches.

```shell
torchrun --standalone --nproc-per-node=2 --module arbsr train --config arbrcan --device cuda
```

To fine-tune the released ArbRCAN model in a new run, override the initial weights.

```shell
arbsr download arbrcan
arbsr train --config arbrcan --initial-weights results/pretrained_models/arbrcan.pt
```

Each epoch scores the EMA model (decay 0.999) at 4× on Set5, Set14, BSD100 and Urban100.
The four dataset means have equal weight. The default recipe selects the highest mean PSNR.
Report these scores as validation results because they determine checkpoint selection.

Use `best.pt` for the selected model, `model.pt` for the final EMA model and
[`last.pt` for resuming training](docs/experiments.md#resume).

## Python API

Public classes and helpers are available from the top-level `arbsr` package.

### Prediction

`Predictor` loads a standalone model once and reuses it for files, folders and arrays.

```python
import cv2
from arbsr import Predictor

predictor = Predictor("results/pretrained_models/arbrcan.pt", device="auto", width=2.5, height=3)
predictor.predict("assets/119082.png", "results/119082-w2.5-h3.png")
predictor.predict("images", "results/upscaled")

image = cv2.imread("assets/119082.png")
result = predictor(image)
```

- `weights` is a standalone ArbRCAN file from `arbsr download` or `train`.
- `device` accepts `"auto"`, `"cpu"` or a CUDA device such as `"cuda:0"`.
- `width` sets both factors unless you also pass `height`.
- `predict()` accepts a file or directory. A directory writes one output image per input file.
- `batch_size`, `tile_size` and `tile_overlap` accept the same settings as the corresponding CLI options.
- `predictor(image)` accepts and returns OpenCV-style NumPy arrays (`uint8`, HWC, BGR).

### Evaluation

`evaluate()` scores a model on the configured benchmarks.

```python
from arbsr import evaluate

scores = evaluate("arbrcan", datasets=["Set5", "Set14"], device="auto", width=2.5, height=3)
print(scores["datasets"]["Set5"]["psnr"])
print(scores["datasets"]["Set5"]["ssim"])
print(scores["mean"]["psnr"])
```

The default weight path is `results/pretrained_models/arbrcan.pt`. Pass `weights` to score a training export,
`lpips=True` for perceptual scores or `output="results/evaluation"` for one prediction directory per dataset.

### Training

`train()` accepts a recipe path or a `Config` object and returns the run directory.

```python
from dataclasses import replace

from arbsr import load_config, train

if __name__ == "__main__":
    base = load_config("arbrcan")
    config = replace(base, train=replace(base.train, epochs=5), data=replace(base.data, batch_size=8))
    run_dir = train(config, device="auto", output="results/train")
```

Pass `initial_weights` to override the starting model, or `resume="results/train/arbrcan/RUN/last.pt"` to continue an existing run.
See the [experiment guide](docs/experiments.md) for run artifacts, resume rules and TensorBoard.

## Citation

```bibtex
@inproceedings{wang2021arbsr,
  author = {Longguang Wang and Yingqian Wang and Zaiping Lin and Jungang Yang and Wei An and Yulan Guo},
  title = {Learning a Single Network for Scale-Arbitrary Super-Resolution},
  booktitle = {IEEE/CVF International Conference on Computer Vision},
  year = {2021}
}
```

The project is distributed under the [Apache License 2.0](LICENSE).

[paper]: https://arxiv.org/abs/2004.03791
[release]: https://github.com/Lornatang/arbsr/releases/tag/v1.0.0
[weights]: https://github.com/Lornatang/arbsr/releases/download/v1.0.0/arbrcan.pt
[checksums]: https://github.com/Lornatang/arbsr/releases/download/v1.0.0/SHA256SUMS
[backbone]: https://github.com/SYSU-SAIL/ArbSR/blob/e4f3000d839274c4267a53cf24120d61dae8104d/model/RCAN_BIX4.pt
