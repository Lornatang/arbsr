# Running experiments

Use Python 3.12 or 3.13 and the [locked environment](../CONTRIBUTING.md). Run the commands from the repository root.
Use `.[data]` for PSNR and SSIM evaluation and `.[train]` for training or LPIPS. Prediction needs only the base package.

## Inputs

[arbrcan.yaml](../arbsr/configs/arbrcan.yaml) pins these Hugging Face snapshots. Each source specifies its own split.
The first run fetches matching Parquet shards under `data/` and builds memory-mapped Arrow tables.
Keep space for both the original shards and the cache. The DIV2K training split alone contains about 8.1 GB of Parquet data.

| Dataset | Split | Revision | Selected images |
| --- | --- | --- | ---: |
| [DIV2K](https://huggingface.co/datasets/ChangyuLiu/DIV2K/tree/8610795f2867a6b9a0cacef5c7c2c8da2553f380) | train | `8610795f2867a6b9a0cacef5c7c2c8da2553f380` | 800 |
| [Set5](https://huggingface.co/datasets/ChangyuLiu/Set5/tree/dc763738f41206a7f195831e50f0cf16a4abd051) | test | `dc763738f41206a7f195831e50f0cf16a4abd051` | 5 |
| [Set14](https://huggingface.co/datasets/ChangyuLiu/Set14/tree/8dda982e72f45629547286319c2d10c7fd393d53) | test | `8dda982e72f45629547286319c2d10c7fd393d53` | 14 |
| [BSD100](https://huggingface.co/datasets/ChangyuLiu/BSD100/tree/fd7f0f514e6ca10583505ecafc6af7e74d4d6af0) | test | `fd7f0f514e6ca10583505ecafc6af7e74d4d6af0` | 100 |
| [Urban100](https://huggingface.co/datasets/ChangyuLiu/Urban100/tree/3b4ac9d19852fabf3463b1fa479fd6d29ae2add5) | test | `3b4ac9d19852fabf3463b1fa479fd6d29ae2add5` | 100 |

Use `HF_HOME` to choose a cache location before launching the process. After fetching all required snapshots,
set `HF_HUB_OFFLINE=1` for offline runs. The reader verifies shard numbering and schema, records SHA-256 digests
and rejects duplicate filenames or identical encoded training and validation images.

### Local snapshots

Supply the snapshot root containing `data/`. Omit `revision` for local paths. Shard numbers start at zero
and every shard must declare the same total. For example, a single test shard is `data/test-00000-of-00001.parquet`.

| Source | Required columns |
| --- | --- |
| Training originals | `filename` and `image` |
| Stored test pairs | `filename`, integer `scale`, `degradation`, `lr` and `gt` |
| Uncropped test originals | `filename` and `image` |

Store encoded images in the `bytes` field of each image struct. The reader ignores external paths.
For custom training originals set `data.hr_prefix` to the required prefix or an empty string and set
`expected_count` to the number of matching rows. To use Manga109 from a local copy, put its 109 originals
in a test snapshot using the last schema and select the snapshot root.

```shell
arbsr evaluate --config arbrcan --datasets datasets/Manga109 --width 2.5 --height 3 --paper
```

To include a local benchmark during training, append an entry to `evaluation.benchmarks` in a copy of the recipe.

```yaml
- dataset: datasets/Manga109
  split: test
  expected_count: 109
```

### Training and validation

DIV2K has 11,200 rows in the pinned train split. The `DIV2K_train_HR/` prefix selects only the 800 originals.
The sampler draws distinct originals for a global batch, then partitions that batch across processes.
The run seed, epoch and step determine a common scale pair. Each image has a repeatable crop, rotation and flip.
The loader includes extra HR context for the cubic filter. After downsampling, it trims both images to the same field of view.

Validation groups images by shape and caches local batches in host memory. Standalone evaluation loads only the requested
datasets and scores one full image at a time. Neither path applies test-time augmentation.

## Recipes

`load_config("arbrcan")` reads the packaged YAML. Pass a YAML path or an immutable `Config` object to run a custom experiment.
Use `dataclasses.replace` to change fields in the Python API.

| Section | Settings |
| --- | --- |
| `model` | 64 channels, 10 residual groups, 20 blocks per group, reduction 16, four upsampling experts and the initial weights. |
| `data` | Training source, HR prefix, LR patch size, expected count, global batch size, loader workers, prefetch and validation batch size. |
| `train` | Target epochs, steps per epoch, seed, log interval, AMP and EMA settings. |
| `optimizer` | Adam learning rates, epsilon, milestones and learning rate multiplier. |
| `loss` | Weight of the pixel L1 loss on unclipped RGB predictions. |
| `evaluation` | Benchmark sources, width, height, pair generation, color space and selection metric. |

### Arbitrary-scale training

The recipe uses the scale sets and warm-up in [Wang et al., Sections 3 and 4](https://arxiv.org/pdf/2004.03791#page=4).
The [training command and model code](https://github.com/SYSU-SAIL/ArbSR/tree/e4f3000d839274c4267a53cf24120d61dae8104d)
supply the initialization and training settings.

```shell
arbsr download rcan-x4
arbsr train --config arbrcan
```

The initializer verifies the pinned RCAN 4× file and copies the 1,630 matching tensors, including the RGB projection.
It discards the fixed upsampler. The scale-aware feature adaptation and upsampling layers start with fresh parameters.
Use `model.initial_weights: null` for random initialization. To fine-tune a complete network, pass
`--initial-weights results/pretrained_models/arbrcan.pt` or a trained `model.pt` or `best.pt` of matching architecture.

| Epochs | Sampling | Learning rate |
| --- | --- | ---: |
| 1 | Uniform over 2×, 3× and 4× | 5e-5 |
| 2–30 | Uniform over the 60 ordered pairs below | 1e-4 |
| 31–60 | Same | 5e-5 |
| 61–90 | Same | 2.5e-5 |
| 91–120 | Same | 1.25e-5 |
| 121–150 | Same | 6.25e-6 |

- Equal factors use 1.1 through 4.0 in increments of 0.1, giving 30 pairs.
- Unequal factors use 1.5 through 4.0 in increments of 0.5 on each axis. Excluding the diagonal leaves 30 ordered pairs.
- Each epoch schedules 1,000 global batches of 16 LR patches. The default run schedules 150,000 batches.
  A 50 × 50 LR patch at width 2.5 and height 3 has a 125 × 150 HR target, stated in width × height order.

### Training performance

CUDA uses channels-last convolutions, mixed precision by default, cuDNN tuning during training and fused Adam.
When Triton is installed on a supported CUDA system, Inductor compiles the fixed-size residual groups.
Variable-scale sampling and upsampling run eagerly. Set `train.amp: false` for FP32 training.
The scaler can skip an optimizer step on overflow. Only accepted updates advance the EMA. A whole epoch without an update fails.

Reduce `data.batch_size` first if device memory is tight. Set `data.workers: 0` to decode in the main process.
With workers, `prefetch_factor` controls the number of batches queued per worker. Increase `validation_batch_size`
to group more same-size validation images. Full-image validation and standalone evaluation use FP32.

### Distributed training

```shell
torchrun --standalone --nproc-per-node=2 --module arbsr train --config arbrcan --device cuda
```

Use one process per GPU. The global batch size must divide evenly across ranks. Two processes receive eight
patches each with the default recipe. The training context uses NCCL for CUDA when available and Gloo otherwise.
CUDA processes using Gloo reduce gradients and metrics through host memory. Validation assigns each image to exactly one rank. All ranks reduce the sums and counts for each dataset,
including ranks with no local images in a benchmark. Only rank zero writes run artifacts.

### Checkpoint selection

By default, each epoch validates the EMA model at 4× and selects the highest mean PSNR.
Each dataset has equal weight. Set `evaluation.selection_metric: lpips` for the lowest mean LPIPS.
Earlier weights win ties. Set `train.ema_decay: null` to validate the current model directly.
EMA starts at the first successful step. `ema_buffers: false` copies the latest model buffers.
These run policies extend the paper's training protocol. Report the selected scores as validation results.

## Artifacts

New runs live under `results/train/arbrcan/<timestamp>/`. The `--output` option changes the parent of `arbrcan/`.

| File | Contents |
| --- | --- |
| `config.yaml`, `data.json`, `environment.json` | Initial configuration, selected snapshots with digests, device, precision, versions and Git revision when available |
| `history.jsonl` | One event for each start or accepted resume |
| `metrics.csv` | Epoch, steps, accepted updates, current and best scores, dataset metrics and image counts |
| `tensorboard/` | Training loss and learning rate by step, validation metrics by epoch |
| `last.pt` | Complete state for the last committed epoch, including per-rank RNGs, optimizer, scheduler, AMP, EMA and best records |
| `best_psnr.pt`, `best_lpips.pt` | Best standalone weights for each measured selection metric |
| `best.pt` | Standalone weights for the selected metric |
| `model.pt` | Final standalone weights for prediction or evaluation |

The checkpoint writer takes an independent CPU snapshot, atomically replaces `last.pt`, then updates the best
weights and CSV. An interrupted write leaves the previous complete checkpoint usable. To view logs, point
TensorBoard at the run's `tensorboard/` directory.

## Resume

Increase `train.epochs` in a copy of the saved YAML, then pass the checkpoint path. Replace `RUN` with the timestamp.

```shell
arbsr train --config extended.yaml --resume results/train/arbrcan/RUN/last.pt
```

Resume continues in the checkpoint directory. Keep the data, architecture, device type, world size, optimizer,
step budget, EMA and evaluation protocol unchanged. The target epoch, log interval, loader workers, prefetch
and validation batch size may change. Initial weights are ignored when restoring a run. The CLI rejects simultaneous
`--resume` and `--initial-weights`. Epoch-boundary recovery rebuilds best weights and CSV from the checkpoint.
CUDA kernels can introduce small numerical differences between runs.

## Evaluation protocol

```python
from arbsr import evaluate

for width, height in [(2, 2), (3, 3), (4, 4), (1.6, 1.6), (2.5, 3)]:
    print(width, height, evaluate("arbrcan", width=width, height=height)["datasets"])
```

The [benchmark table](../README.md#benchmark-results) uses full-image FP32 inference with the released
ArbRCAN weights. Width always comes first. Use `--datasets Set5` to select a single benchmark.
`--output` writes one directory per benchmark. The predictor's CUDA autocast, tiling and Conv–BN fusion are
separate deployment options.

- Equal factors 2, 3 and 4 use the stored bicubic pairs by default. Predictions stay in floating point.
  The luminance coefficients are 65.481, 128.553 and 24.966 with a 16-level offset on the 8-bit scale.
- For other factors or `--paper`, start with the GT from the smallest stored scale (2× on these snapshots)
  or an uncropped `image` row. Crop from the top left to fit each rational factor, downsample using
  antialiased cubic filtering with symmetric boundaries and round the LR samples to 8-bit values.
  Trim the LR axes to even lengths, keeping their matching GT region. The paper protocol rounds predictions
  to 8-bit values and uses [65.738, 129.057, 25.064] / 256 for the luminance difference.
  The stored GT may have already lost border pixels. Scores from these pairs need not match the paper.
- Both protocols shave `ceil(width)` columns from each side and `ceil(height)` rows from the top and bottom.
  PSNR uses peak 255. SSIM uses an 11 × 11 Gaussian window with standard deviation 1.5.
  Set `evaluation.y_only: false` to score RGB. Optional LPIPS uses uncropped RGB in [−1, 1] with SqueezeNet.
- First average image scores within each benchmark, then average the dataset means equally.
  Scaling beyond the training range is extrapolation. The network accepts factors of at least one on each axis.
