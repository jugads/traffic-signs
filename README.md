# Traffic sign recognition: CNN

PyTorch CNN for classifying cropped traffic sign images.

| File | What it does |
|---|---|
| `model.py` | `TrafficSignCNN`: 3 VGG-style conv stages (32→64→128), BN, dropout, global avg pool, 256-unit head (~330K params) |
| `data.py` | Loads class-per-folder images, augmentation, stratified val split, optional class balancing |
| `train.py` | AdamW + OneCycle LR, label smoothing, early stopping, saves `runs/<name>/best.pt` |
| `predict.py` | Top-k predictions for images or folders |
| `prepare_gtsrb.py` | Arranges the official GTSRB download into train/val/test folders |

Findings and decisions so far: [`research_log.md`](research_log.md).

## Setup
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # already done here
source .venv/bin/activate
```

## Data layout
```
data/train/<class_name>/*.png    required
data/val/<class_name>/*.png      optional, otherwise 15% of train is held out (--val-frac)
data/test/<class_name>/*.png     optional, evaluated once with the best checkpoint
```
Official GTSRB release: unzip it into `data/raw/` and run `python prepare_gtsrb.py data/raw data/gtsrb`
(see the script for download links). It builds train/val/test folders and holds out whole physical signs for
val, so there is no near-duplicate leakage.

Kaggle GTSRB: point `--data` at the folder containing `Train/` (classes 0–42). Its `Test/` is a flat
folder labelled by `Test.csv`, so it's skipped. Note: GTSRB `Train/` contains ~30 consecutive frames of each
physical sign, so a random val split leaks near-duplicates and inflates val accuracy. Report the official test set.

## Run
```
python train.py --data fake --epochs 2          # pipeline smoke test (random images, ~chance accuracy)
python train.py --data data/ --out runs/v1      # real training (defaults: 48px, 30 epochs, batch 128)
python train.py --data data/ --balance          # oversample rare classes
python predict.py runs/v1/best.pt some_sign.png images_folder/
```

Augmentation intentionally has **no horizontal flips** (mirroring turns "keep left" into "keep right").
