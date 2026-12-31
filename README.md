# ArbSR

Upscale RGB images by fractional or unequal factors with a single ArbRCAN model in PyTorch.
The [recipe](arbsr/configs/arbrcan.yaml) follows the integer warm-up and arbitrary-scale training
schedule in [Wang et al.][paper].

[Model weights](#model-weights) · [Datasets](#datasets) · [Benchmarks](#benchmark-results) ·
[Experiments](docs/experiments.md) · [Development](CONTRIBUTING.md)

## Quick start

Use Python 3.13.x and PyTorch 2.16.0 or later.
Download ArbRCAN once and use it for both uniform and unequal scaling.

```bash
git clone https://github.com/Lornatang/arbsr.git
cd arbsr
python -m pip install -e .
arbsr download arbrcan
arbsr predict --input assets/119082.png --output results/119082-x4.png
arbsr predict --input assets/119082.png --output results/119082-w2.5-h3.png --width 2.5 --height 3
```

<table>
<tr><th>Input</th><th>ArbRCAN 4×</th><th>ArbRCAN 2.5× wide, 3× high</th></tr>
<tr>
<td><img src="assets/119082.png" width="180" alt="Low-resolution input"></td>
<td><img src="assets/sr_119082.png" width="180" alt="ArbRCAN at 4×"></td>
<td><img src="assets/sr_119082_w2.5_h3.png" width="180" alt="ArbRCAN at 2.5× horizontally and 3× vertically"></td>
</tr>
</table>

The default is 4×. Set `--width` alone for both axes, or add `--height` for a different vertical factor.
For large images, `--tile-size 128` adds 32 input pixels of context per side by default. Channel attention
uses statistics from each tile, so tiled output can differ from full-image output.

Prediction uses mixed FP16 precision on CUDA and FP32 on CPU. Select a device with `--device cpu` or `--device cuda:1`.
Use `--batch-size` to process same-sized images in a folder together.

## Model weights

[Release v1.0.0][release] provides [ArbRCAN weights][weights] and a [SHA-256 manifest][checksums].
`arbsr download all` saves both networks in `results/pretrained_models/` and reuses verified files.

| Network | Download name | Use |
| --- | --- | --- |
| ArbRCAN | `arbrcan` | Prediction, evaluation and fine-tuning at any supported scale |
| [RCAN 4×][backbone] | `rcan-x4` | Initialize shared layers for training |

Both scale factors must be at least 1. Scales outside the training range require extrapolation.

## Datasets

The first training or evaluation run downloads the required Hugging Face Parquet shards.
You can also use [local snapshots](docs/experiments.md#local-snapshots).

| Dataset | Split | Use |
| --- | --- | --- |
| [ChangyuLiu/DIV2K](https://huggingface.co/datasets/ChangyuLiu/DIV2K) | `train` | 800 training images under `DIV2K_train_HR/` |
| [ChangyuLiu/Set5](https://huggingface.co/datasets/ChangyuLiu/Set5) | `test` | 5 stored bicubic pairs per scale |
| [ChangyuLiu/Set14](https://huggingface.co/datasets/ChangyuLiu/Set14) | `test` | 14 stored bicubic pairs per scale |
| [ChangyuLiu/BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100) | `test` | 100 stored bicubic pairs per scale |
| [ChangyuLiu/Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100) | `test` | 100 stored bicubic pairs per scale |

The paper also evaluates on Manga109. Supply a local snapshot to include it.

## Evaluate

Pass a [recipe name](arbsr/configs/) or a YAML path to `--config`. Use `--datasets` to select benchmarks
and `--output` to save predictions by dataset.

```bash
python -m pip install -e ".[data]"
arbsr evaluate --config arbrcan
arbsr evaluate --config arbrcan --width 1.6
arbsr evaluate --config arbrcan --width 2.5 --height 3 --datasets Set5 Set14 --output results/evaluation
arbsr evaluate --config arbrcan --width 4 --paper
```

Use `--weights` to score a training export. Scale pairs always list width before height.
The overall mean gives each benchmark equal weight.
For SqueezeNet LPIPS on uncropped RGB images, install `.[train]` and add `--lpips`. Lower LPIPS is better.

### Benchmark results

**Measured results.** These scores use the [ArbRCAN v1.0.0 weights][release] and full-image FP32 inference.
The evaluator crops `ceil(width)` columns on each side and `ceil(height)` rows at the top and bottom
before scoring luminance.

- Equal 2×, 3×, 4× and 8× factors use stored bicubic pairs and floating-point predictions.
- Other factors and `--paper` use regenerated pairs and 8-bit predictions. Regeneration starts from the
  stored 2× reference images, whose cropped borders can differ from the originals in the paper.

Each cell shows **PSNR (dB) / SSIM**. Higher is better for both metrics.
See the [evaluation protocol](docs/experiments.md#evaluation-protocol) for details.

| Model | Width × height | Set5 | Set14 | BSD100 | Urban100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArbRCAN | 2 × 2 | 38.28 / 0.9616 | 34.09 / 0.9218 | 32.39 / 0.9023 | 33.09 / 0.9372 |
| ArbRCAN | 3 × 3 | 34.79 / 0.9305 | 30.63 / 0.8480 | 29.32 / 0.8111 | 28.99 / 0.8693 |
| ArbRCAN | 4 × 4 | 32.52 / 0.8985 | 28.85 / 0.7884 | 27.75 / 0.7433 | 26.63 / 0.8040 |
| ArbRCAN | 1.6 × 1.6 | 40.71 / 0.9758 | 36.72 / 0.9535 | 34.96 / 0.9447 | 35.99 / 0.9637 |
| ArbRCAN | 2.5 × 3 | 35.51 / 0.9380 | 31.27 / 0.8633 | 29.84 / 0.8304 | 29.75 / 0.8859 |

## Train

Initialize the shared layers from RCAN 4×. Each batch uses one scale pair for 16 low-resolution
50 × 50 patches. The [schedule](docs/experiments.md#arbitrary-scale-training) uses Adam, pixel L1 loss
and 1,000 batches per epoch.

| Stage | Epochs | Learning rate | Scale sampling |
| --- | ---: | --- | --- |
| Warm-up | 1 | 5e-5 | Equal factors of 2, 3 or 4 |
| Arbitrary scales | 2–150 | 1e-4, halved after epochs 30, 60, 90 and 120 | 30 equal and 30 unequal ordered pairs |

```bash
python -m pip install -e ".[train]"
arbsr download rcan-x4
arbsr train --config arbrcan
```

To fine-tune the downloaded ArbRCAN model, add `--initial-weights results/pretrained_models/arbrcan.pt`.
Each epoch validates the exponential moving average (EMA) model at 4× across all four benchmarks.
The highest mean PSNR selects `best.pt`.

### Distributed training

Launch one process per GPU. With the default batch size of 16, two GPUs process eight patches each.

```bash
torchrun --standalone --nproc-per-node=2 --module arbsr train --config arbrcan --device cuda
```

### Resume training

Each run saves its files in `results/train/<recipe>/<timestamp>/`.
The final EMA model is `model.pt`.
To [resume](docs/experiments.md#resume) from the last completed epoch, pass the run's `config.yaml` to
`--config` and `last.pt` to `--resume`. Keep the same device type and process count.

## Python API

### Prediction

```python
from arbsr import Predictor

predictor = Predictor("results/pretrained_models/arbrcan.pt", width=2.5, height=3)
predictor.predict("assets/119082.png", "results/119082-w2.5-h3.png")
```

Pass a file or directory to `predictor.predict()`. For OpenCV arrays, `predictor(image)` accepts and
returns a `uint8` NumPy array in HWC layout with BGR channels.

### Evaluation

```python
from arbsr import evaluate

scores = evaluate("arbrcan", datasets=["Set5", "Set14"], width=2.5, height=3)
print(scores["mean"]["psnr"])
```

### Training

```python
from arbsr import train

if __name__ == "__main__":
    run_dir = train("arbrcan")
```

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
