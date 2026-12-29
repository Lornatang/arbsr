# ArbSR

Train ArbRCAN and upscale RGB images with a single PyTorch model for integer, fractional and asymmetric scales.
The network follows the scale-aware feature adaptation and upsampling design from [Wang et al.][paper].
One set of [pretrained weights][release] supports prediction, evaluation and fine-tuning.

[Pretrained models][release] · [Datasets](#datasets) · [Experiment guide](docs/experiments.md) · [Development](CONTRIBUTING.md)
· [Code organization](CONTRIBUTING.md#code-organization)

## Quick start

We recommend **Python 3.13**. The minimum version is Python 3.12.
The project pins PyTorch 2.16.0. See [installation with uv](CONTRIBUTING.md) for locked CPU and CUDA environments.
If you already have a checkout, start at the installation step in the project root.
The installation includes the `arbsr` command. You can also use `python -m arbsr`.

```shell
git clone https://github.com/Lornatang/arbsr.git
cd arbsr
python -m pip install -e .
arbsr download arbrcan
arbsr predict --input assets/119082.png --output results/119082-x4.png
```

| Input | ArbRCAN 4× | ArbRCAN 2.5× wide, 3× high |
| :---: | :---: | :---: |
| <img src="assets/119082.png" width="240" alt="Input at 120 by 78 pixels"> | <img src="assets/sr_119082.png" width="240" alt="ArbRCAN output at 480 by 312 pixels"> | <img src="assets/sr_119082_w2.5_h3.png" width="240" alt="ArbRCAN output at 300 by 234 pixels"> |

Prediction selects CUDA when available. Use `--device cpu` for the CPU or `--device cuda:1` to select a GPU.
Prediction and evaluation use FP32. Pass `--width` for a uniform factor or set both factors independently.
A folder processes one image at a time and preserves filenames.

```shell
arbsr predict --input assets/119082.png --output results/119082-asymmetric.png --width 2.5 --height 3
arbsr predict --input images --output results/upscaled --width 2
```

## Model weights

[Release v1.0.0][release] includes the ArbRCAN weights and a [SHA-256 manifest][checksums].
The downloader verifies the weights against the [manifest packaged with the code](arbsr/SHA256SUMS)
and reuses verified local copies.

| Network | Scales | Model name | Weights |
| --- | --- | --- | --- |
| ArbRCAN | Integer, fractional and asymmetric | `arbrcan` | [`arbrcan.pt`][weights] |

Use `arbsr download arbrcan` to save `arbrcan.pt` in `results/pretrained_models/`.
Prediction and evaluation use this model by default. Pass `--weights` to select a training export.

## Datasets

Training reads high-resolution DIV2K patches. Evaluation reads paired ground truth (GT) and low-resolution (LR) images.
The [experiment guide](docs/experiments.md#inputs) covers downloads, directory layout and custom datasets.

| Source | Split | Use |
| --- | --- | --- |
| [DIV2K][div2k] | Training HR | Training patches with independent width and height scales |
| Set5 | 5 bicubic pairs per scale | Default validation and evaluation at 4× |
| Set14 | 14 bicubic pairs per scale | Additional evaluation |
| BSDS100 | 100 bicubic pairs per scale | Additional evaluation |

The default recipe expects matching filenames under `datasets/Set5/x4/gt/` and `datasets/Set5/x4/lr/`.
For prediction, you only need the weights and an input image.

## Evaluate

Use the built-in `arbrcan` recipe or pass the path to a custom YAML file.
The [recipe](arbsr/configs/arbrcan.yaml) ships with the Python package. The CLI and Python API use the same loader.

```shell
arbsr download arbrcan
arbsr evaluate --config arbrcan
arbsr evaluate --config arbrcan --output results/evaluation
```

The command prints mean PSNR and SSIM. To change the benchmark or scale, set `data.gt`, `data.lr` and `data.scale`
together as shown in the [evaluation guide](docs/experiments.md#evaluation-protocol).

### Benchmark results

We evaluated the [v1.0.0 ArbRCAN weights][release] on full images in FP32 without self-ensemble.
At 2×, 3× and 4×, we cropped 2, 3 and 4 pixels respectively from each edge before computing PSNR and SSIM
on the BT.601 Y channel. Scores are per-image averages over the local bicubic pairs for each benchmark.

| Model | Scale | Set5 PSNR (dB) | Set5 SSIM | Set14 PSNR (dB) | Set14 SSIM | BSDS100 PSNR (dB) | BSDS100 SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArbRCAN | 2× | 38.28 | 0.9616 | 34.09 | 0.9218 | 32.39 | 0.9023 |
| ArbRCAN | 3× | 34.79 | 0.9305 | 30.63 | 0.8480 | 29.32 | 0.8111 |
| ArbRCAN | 4× | 32.52 | 0.8985 | 28.85 | 0.7884 | 27.75 | 0.7433 |

## Train

Place DIV2K training images in `datasets/DIV2K/original/DIV2K_train_HR/` and prepare the Set5 pairs above.
Run `arbsr prepare` once to extract patches into a new directory.

```shell
python -m pip install -e ".[train]"
arbsr prepare
arbsr train --config arbrcan
```

| Model | Epochs | Learning rate | Objective |
| --- | ---: | --- | --- |
| ArbRCAN | 1,000 | 1e-4, halved every 200 epochs | Pixel L1 |

This recipe trains directly on DIV2K. The paper also describes knowledge transfer from scale-specific teachers.
To fine-tune ArbRCAN, start a new run from the pretrained weights.

```shell
arbsr download arbrcan
arbsr train --config arbrcan --initial-weights results/pretrained_models/arbrcan.pt
```

Each epoch evaluates the current network on Set5. Both PSNR and SSIM must exceed their previous maxima
to replace `best.pt`. Use `model.pt` for the latest network and [`last.pt` for resuming training](docs/experiments.md#resume).

## Python API

Public classes and helpers are available from the top-level `arbsr` package.

### Prediction

`Predictor` loads the weights once and reuses the model for files, folders and arrays.

```python
import cv2
from arbsr import Predictor

predictor = Predictor("results/pretrained_models/arbrcan.pt", device="auto", width=2.5, height=3)
predictor.predict("assets/119082.png", "results/119082-asymmetric.png")
predictor.predict("images", "results/upscaled")

image = cv2.imread("assets/119082.png")
result = predictor(image)
```

- `device` accepts `"auto"`, `"cpu"` or a CUDA device such as `"cuda:0"`.
- `width` defaults to 4. Omitting `height` applies the same scale to both axes.
- `predictor(image)` accepts and returns OpenCV-style NumPy arrays (`uint8`, HWC, BGR).

### Evaluation

`evaluate()` scores the configured image pairs. Pass `weights` to score a training export or `output` to save predictions.

```python
from arbsr import evaluate

scores = evaluate("arbrcan", device="auto")
print(scores.psnr, scores.ssim)
```

### Training

`train()` accepts a recipe name, a YAML path or a `Config` object and returns the run directory.

```python
from dataclasses import replace

from arbsr import load_config, train

if __name__ == "__main__":
    base = load_config("arbrcan")
    config = replace(base, training=replace(base.training, epochs=5, batch_size=8))
    run_dir = train(config, device="auto")
```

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

The project is distributed under the [Apache License 2.0](LICENSE). See the [upstream MIT license](LICENSE-ArbSR)
for the original [ArbSR implementation][upstream].

[paper]: https://arxiv.org/abs/2004.03791
[upstream]: https://github.com/SYSU-SAIL/ArbSR
[release]: https://github.com/Lornatang/arbsr/releases/tag/v1.0.0
[weights]: https://github.com/Lornatang/arbsr/releases/download/v1.0.0/arbrcan.pt
[checksums]: https://github.com/Lornatang/arbsr/releases/download/v1.0.0/SHA256SUMS
[div2k]: https://data.vision.ee.ethz.ch/cvl/DIV2K/
