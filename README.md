# ArbSR-PyTorch

ArbSR uses one RCAN network for integer, fractional and asymmetric super-resolution.
This project implements [Learning A Single Network for Scale-Arbitrary Super-Resolution (ICCV 2021)](https://longguangwang.github.io/Project/ArbSR/) in PyTorch.

## Install

Use Python 3.12 or later. These commands use Python 3.13 and the locked CPU environment.
For CUDA 13.2, replace `--extra cpu` with `--extra cu132`.

```bash
uv sync --locked --python 3.13 --extra cpu --extra train
uv run --no-sync arbsr --help
```

For pip, install the appropriate PyTorch build first and run `python -m pip install ".[train]"`.
The training extra installs tensorboardX for TensorBoard-compatible scalar logs. Inference only needs the base package.

## Quick start with the authors' weights

Download [model_150.pt](https://github.com/SYSU-SAIL/ArbSR/blob/e4f3000d839274c4267a53cf24120d61dae8104d/experiment/ArbRCAN/model/model_150.pt)
into `results/pretrained_models/`. The converter verifies the exact upstream SHA-256 before reading the PyTorch 1.1 archive.

```bash
uv run --no-sync arbsr convert-official results/pretrained_models/model_150.pt
uv run --no-sync arbsr predict --weights results/pretrained_models/ArbRCAN-official-150.pth.tar --input figure/119082_lr.png --output results/example.png --width 4 --height 4
```

Use `--width 2.5 --height 3` for independent horizontal and vertical scales.
The model accepts normalized RGB tensors in NCHW order.

```python
from pathlib import Path
from arbsr import predict

predict(Path("results/pretrained_models/ArbRCAN-official-150.pth.tar"), Path("figure/119082_lr.png"), Path("results/example.png"), 2.5, 3.0)
```

The original project weights remain available from [Google Drive](https://drive.google.com/file/d/1OD8UP_27ZopqB-Ycpr1RoevFMMDmpCTx/view)
and [Baidu Drive](https://pan.baidu.com/s/1yNs4rqIb004-NKEdKBJtYg?pwd=llot).
For compatibility, omitting `--weights` selects
`results/pretrained_models/ArbSR_RCAN_x1_x4-DIV2K-8c206342.pth.tar`.
The tracked [input](figure/119082_lr.png) and [old output](figure/119082_sr.png) illustrate this earlier checkpoint.

## Evaluate, train and resume

Follow [data preparation](data/README.md). Run commands from the repository root.

```bash
uv run --no-sync arbsr evaluate --weights results/pretrained_models/ArbRCAN-official-150.pth.tar --output results/test/official
uv run --no-sync arbsr train --epochs 1 --output results/run
uv run --no-sync arbsr train --epochs 2 --output results/run --resume results/run/last.pth.tar
```

Use `--config path/to/experiment.yaml` to override fields from the [packaged recipe](arbsr/configs/arbsr-rcan.yaml).
The `train.py`, `test.py` and `inference.py` launchers delegate to the same CLI. There is no global mode to edit.
See [experiment details and local results](docs/experiments.md) and [development](docs/development.md).

## Contributing

If you find a bug, create a GitHub issue, or even better, submit a pull request. Similarly, if you have questions,
simply post them as GitHub issues.

I look forward to seeing what the community does with these models!

## Credit

### Learning A Single Network for Scale-Arbitrary Super-Resolution

_Longguang Wang, Yingqian Wang, Zaiping Lin, Jungang Yang, Wei An, Yulan Guo_ <br>

**Abstract** <br>
Recently, the performance of single image super-resolution (SR) has been significantly improved with powerful networks.
However, these networks are developed for image SR with a single specific integer scale (e.g., x2;x3,x4), and cannot be
used for non-integer and asymmetric SR. In this paper, we propose to learn a scale-arbitrary image SR network from
scale-specific networks. Specifically, we propose a plug-in module for existing SR networks to perform scale-arbitrary
SR, which consists of multiple scale-aware feature adaption blocks and a scale-aware upsampling layer. Moreover, we
introduce a scale-aware knowledge transfer paradigm to transfer knowledge from scale-specific networks to the
scale-arbitrary network. Our plug-in module can be easily adapted to existing networks to achieve scale-arbitrary SR.
These networks plugged with our module can achieve promising results for non-integer and asymmetric SR while maintaining
state-of-the-art performance for SR with integer scale factors. Besides, the additional computational and memory cost of
our module is very small.

[[Paper]](https://openaccess.thecvf.com/content/ICCV2021/papers/Wang_Learning_a_Single_Network_for_Scale-Arbitrary_Super-Resolution_ICCV_2021_paper.pdf) [[Code]](https://github.com/The-Learning-And-Vision-Atelier-LAVA/ArbSR)

```bibtex
@InProceedings{Wang2020Learning,
  title={Learning A Single Network for Scale-Arbitrary Super-Resolution},
  author={Longguang Wang, Yingqian Wang, Zaiping Lin, Jungang Yang, Wei An, and Yulan Guo},
  booktitle={ICCV},
  year={2021}
}
```
