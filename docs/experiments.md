# Experiments

## Recipe

Start from [arbsr-rcan.yaml](../arbsr/configs/arbsr-rcan.yaml). Relative paths resolve from the working directory.
A partial YAML file can change just a few fields.

```yaml
data:
  train: data/DIV2K/ArbSR/train
  gt: data/Set5/GTmod4
  lr: data/Set5/LRbicx4
  scale: 4
training:
  workers: 0
  batch_size: 2
  epochs: 2
output: results/short-run
```

The original recipe uses 10 groups of 20 RCABs with 64 features. For each image a square patch is cropped,
rotated by 90, 180 or 270 degrees and independently flipped. Width and height factors are independently sampled per batch
from 1.1 through 4.0 in steps of 0.1. The second crop is shared across the batch. Bicubic downsampling to 50×50
uses PyTorch with `align_corners=False`, followed by rounding and clamping to 8-bit levels.

Default training uses L1, Adam at 0.0001 and 1,000 epochs. StepLR halves the rate every 200 epochs.
Set `training.step_size` explicitly for a different schedule. Changing the target epoch leaves the schedule intact.
The historical EMA weights the current parameters by 0.99998. AMP runs on CUDA. An overflow skips Adam and EMA updates.
Training uses one device. Set `--device cpu` or `--device cuda:0` to override automatic selection.

## Artifacts and recovery

- `--initial-weights` strictly loads the model and starts a fresh optimizer, EMA and counters.
  When initializing from converted official weights, set `model: {official: true}`.
- `--resume` restores a full archive. Supply a larger total epoch target and preserve the data, model, device and training settings.
  Legacy full archives restore available components with a warning because they lack random streams, scaler and dataset identity.
- `last.pth.tar` is atomically replaced every epoch before the archive in `epochs/`, `best.pth.tar` (if selected)
  and `history.csv`. tensorboardX writes scalar events in `logs/` for an external TensorBoard viewer. At completion, `model.pth.tar` exports the last base network without optimizer state.
- Reproducibility tests compare every state at a CPU epoch boundary. GPU kernel choices can affect results.
  The run fingerprint hashes filenames and contents at startup. Identical files across training and evaluation are rejected.

## Evaluation

Training validation and standalone evaluation average per-image scores on the base model in FP32.
They crop the scale in pixels from all sides and use BT.601 limited-range Y by default.
PSNR uses float64 0–255 intensities with 1e-8 added to the squared error. SSIM uses a valid 11×11 Gaussian window with sigma 1.5.
The CLI reports raw means without the old standalone display cap. Saving images truncates to uint8 after scoring.
A best file is written only if both means strictly exceed their previous independent maxima, initialized to zero.

### Local Set5 ×4 check

These local results use five matching pairs (baby, bird, butterfly, head and woman), PyTorch 2.16.0+cu132,
FP32 and the protocol above. Bicubic uses PyTorch interpolation with `align_corners=False` and clamping to [0, 1].
The LR image for woman is 86×57 (height × width). The mask path replicate-pads odd edges and trims the mask to the input size.

| Method | PSNR (dB) | SSIM |
| --- | ---: | ---: |
| Original project archive | 25.8772 | 0.776922 |
| Bicubic | 28.6348 | 0.813951 |
| Converted SYSU-SAIL ArbRCAN epoch 150 | 32.5150 | 0.898521 |

The authors' [test script](https://github.com/SYSU-SAIL/ArbSR/blob/e4f3000d839274c4267a53cf24120d61dae8104d/test.sh)
selects epoch 150. The [model](https://github.com/SYSU-SAIL/ArbSR/blob/e4f3000d839274c4267a53cf24120d61dae8104d/model/arbrcan.py)
uses 0–255 inputs, two learned RGB affine transformations and reciprocal height/width conditioning.
The converter preserves all 1,970 entries. The converted model uses explicit PyTorch 1.1 grid alignment.
Original project archives keep their 1,966 entries, [0, 1] convention and original routing order.

| Source file | SHA-256 |
| --- | --- |
| [model_150.pt](https://github.com/SYSU-SAIL/ArbSR/blob/e4f3000d839274c4267a53cf24120d61dae8104d/experiment/ArbRCAN/model/model_150.pt) | `5236200af42ba91049306b028ebd968fc2862a9e58669389f5cd8b5167776bff` |
| [ArbSR_RCAN_x1_x4-DIV2K-8c206342.pth.tar](https://drive.google.com/file/d/1OD8UP_27ZopqB-Ycpr1RoevFMMDmpCTx/view) | `1820cd9cf47b4abeb78cc26cbeeb17f99de1cbbfc5d7558a8a080ec866e47a41` |

Use the complete digest for verification. The Google Drive filename suffix differs from the current SHA-256 prefix.
