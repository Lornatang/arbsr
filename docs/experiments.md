# Running experiments

## Inputs

Paths resolve from the current working directory. For the default recipe, create the following layout
using the [DIV2K training split](https://data.vision.ee.ethz.ch/cvl/DIV2K/) and the Set5 bicubic pairs.
The original dataset mirrors are available on [Google Drive](https://drive.google.com/drive/folders/1A6lzGeQrFMxPqJehK9s37ce-tPDj20mD?usp=sharing)
and [Baidu Drive](https://pan.baidu.com/s/1o-8Ty_7q6DiS3ykLU09IVg?pwd=llot).

```text
datasets/
  DIV2K/original/DIV2K_train_HR/0001.png
  Set5/x4/gt/baby.png
  Set5/x4/lr/baby.png
  Set14/x3/gt/baboon.png
  Set14/x3/lr/baboon.png
```

### Training and validation

`arbsr prepare` extracts complete 544 × 544 training patches at stride 272. The default output is
`datasets/DIV2K/ArbSR/train/`. The command requires a new destination and publishes it after all workers finish.
If you already have suitable HR images, point `data.train` at that directory and skip preparation.

To extract a separate DIV2K validation split, use a stride of 544.

```shell
arbsr prepare --input datasets/DIV2K/original/DIV2K_valid_HR --output datasets/DIV2K/ArbSR/valid --step 544
```

The training recipe uses only the training split and validates against Set5 after each epoch.
Each GT filename must have exactly one LR match with the same name. The GT dimensions must be the LR
dimensions multiplied by `data.scale`. Use separate input and output directories.

## Recipes

The [ArbRCAN recipe](../arbsr/configs/arbrcan.yaml) defines 10 residual groups, 20 residual channel attention blocks
per group and 64 feature channels. A partial YAML file overrides individual settings. For a short experiment, save
the following as `short.yaml` and run `arbsr train --config short.yaml`.

```yaml
training:
  workers: 0
  batch_size: 2
  epochs: 2
output: results/train/short
```

Each image supplies a random square crop, a right-angle rotation and independent horizontal and vertical flips.
For each batch, the training loop samples width and height factors independently from 1.1 to 4.0 in steps of 0.1.
It selects one shared rectangle for all images, downsamples to 50 × 50 with PyTorch bicubic interpolation
(`align_corners=False`) and quantizes LR pixels to 8-bit levels.

### Training performance

Adam starts at 0.0001. StepLR halves the rate every 200 epochs. Changing the target epoch leaves the schedule
intact. Reduce `training.batch_size` or `training.lr_size` to save memory. Each epoch needs at least one full batch.
Training runs on one device. Select `--device cpu` or `--device cuda:0` to override automatic selection.
CUDA uses automatic mixed precision by default. A skipped Adam step also skips the moving average update.

### Checkpoint selection

The training loop tracks a moving average with coefficient `training.ema_decay` on the current parameters.
Validation and inference exports use the current network. A new best checkpoint requires both PSNR and SSIM
to exceed their respective historical maxima in the same epoch. These are validation scores because they
determine model selection.

## Artifacts

New runs use `results/train/arbrcan/<timestamp>/` by default. Each epoch writes the following files.

| Artifact | Contents |
| --- | --- |
| `last.pt` | Model, moving average, optimizer, scheduler, AMP scaler, RNG states, data fingerprint, settings and history |
| `model.pt` | Latest model parameters and architecture for prediction, evaluation and fine-tuning |
| `best.pt` | Model export from the most recent epoch that improved both metrics |
| `history.csv` | Epoch, successful updates, learning rate, mean L1, PSNR and SSIM |
| `logs/` | TensorBoard scalar events |

The `train` extra includes the event writer. To inspect events, run `tensorboard --logdir results/train`
in an environment with TensorBoard installed.

## Resume

After the first two epochs of the short experiment, change `training.epochs` in `short.yaml` to 4.
Replace `RUN` with the timestamp of the existing run.

```shell
arbsr train --config short.yaml --resume results/train/short/RUN/last.pt
arbsr evaluate --config short.yaml --weights results/train/short/RUN/model.pt
```

Resume restores the state at an epoch boundary and writes into the directory containing `last.pt`.
The target epoch must exceed the saved epoch. Model dimensions, training settings, device and dataset
contents must match. The logging interval may change. A failed validation leaves existing artifacts intact.

To start with new optimizer and sampling state, supply `--initial-weights` instead of `--resume`.
The `arbrcan.pt` checkpoint requires the default model dimensions. The loader checks its SHA-256
before deserializing the original archive. Training exports use PyTorch's weights-only loader.

## Evaluation protocol

To reproduce the Set14 3× row, save this file as `set14-x3.yaml` and run
`arbsr evaluate --config set14-x3.yaml` after `arbsr download arbrcan`.

```yaml
data:
  gt: datasets/Set14/x3/gt
  lr: datasets/Set14/x3/lr
  scale: 3
```

For the other [benchmark results](../README.md#benchmark-results), substitute Set5, Set14 or BSDS100 and the
corresponding integer scale in both paths and `scale`. The table uses 5, 14 and 100 pairs respectively.
Scores were measured on an NVIDIA GeForce RTX 2080 Ti with PyTorch 2.16.0 using full-image FP32 inference.
Predictions stay in [0, 1] until scoring. The evaluator removes a border equal to the scale on each side,
converts RGB to BT.601 Y and computes PSNR and SSIM before saving 8-bit images. SSIM uses an 11 × 11
Gaussian window with standard deviation 1.5. Metrics are averaged per image. Set `data.y_only: false`
for RGB scoring. Fractional and asymmetric prediction use `arbsr predict`.
