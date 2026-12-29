# Data preparation

Use [Google Drive](https://drive.google.com/drive/folders/1A6lzGeQrFMxPqJehK9s37ce-tPDj20mD?usp=sharing)
or [Baidu Drive](https://pan.baidu.com/s/1o-8Ty_7q6DiS3ykLU09IVg?pwd=llot) for the original datasets.

Place DIV2K and the matched Set5 pairs under the project root.

```text
data/
  DIV2K/original/DIV2K_train_HR/0001.png
  DIV2K/original/DIV2K_valid_HR/0801.png
  Set5/GTmod4/baby.png
  Set5/LRbicx4/baby.png
```

Run `uv run --no-sync python scripts/run.py`. It extracts 544-pixel squares into
`data/DIV2K/ArbSR/train` and `data/DIV2K/ArbSR/valid` with strides 272 and 544 respectively.
Each split must have a new destination. Only complete patch sets are published.
For training data alone, run

```bash
uv run --no-sync python scripts/prepare_dataset.py --images_dir data/DIV2K/original/DIV2K_train_HR --output_dir data/DIV2K/ArbSR/train --image_size 544 --step 272
```

The default recipe trains on DIV2K train and validates on Set5 each epoch. It does not mix in DIV2K valid.
LR and GT filenames must match exactly. GT dimensions must equal LR dimensions multiplied by the evaluation scale.
Override `data.gt`, `data.lr` and `data.scale` together when using other pairs or scales.
