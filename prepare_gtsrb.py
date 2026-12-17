"""Arrange the official GTSRB release into the train/val/test class folders train.py expects.

Download and unzip these three files into data/raw/
(from https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/):
    GTSRB_Final_Training_Images.zip
    GTSRB_Final_Test_Images.zip
    GTSRB_Final_Test_GT.zip

Then:
    python prepare_gtsrb.py data/raw data/gtsrb
    python train.py --data data/gtsrb

Validation holds out ~15% of each class's *tracks* (all ~30 frames of one physical
sign), not random frames, so near-duplicate frames don't leak into val.
Files are hardlinked, so this takes no extra disk space.
"""
import argparse
import csv
import os
import random
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("raw", help="folder holding the unzipped GTSRB/ and GT-final_test.csv")
    p.add_argument("out", help="output folder, e.g. data/gtsrb (must not exist yet)")
    p.add_argument("--val-frac", type=float, default=0.15, help="share of tracks per class held out for val")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} already exists; remove it first")

    rng = random.Random(args.seed)
    counts = defaultdict(int)

    def link(src, split, cls, name):
        dst = os.path.join(args.out, split, cls)
        os.makedirs(dst, exist_ok=True)
        os.link(src, os.path.join(dst, name))
        counts[split] += 1

    # Train/val: filenames are <track>_<frame>.ppm; split by track.
    train_root = os.path.join(args.raw, "GTSRB", "Final_Training", "Images")
    for cls in sorted(os.listdir(train_root)):
        cls_dir = os.path.join(train_root, cls)
        if not os.path.isdir(cls_dir):
            continue
        tracks = defaultdict(list)
        for f in os.listdir(cls_dir):
            if f.endswith(".ppm"):
                tracks[f.split("_")[0]].append(f)
        ids = sorted(tracks)
        rng.shuffle(ids)
        n_val = max(1, round(len(ids) * args.val_frac))
        for i, track in enumerate(ids):
            split = "val" if i < n_val else "train"
            for f in tracks[track]:
                link(os.path.join(cls_dir, f), split, cls, f)

    # Test: a flat folder labelled by GT-final_test.csv.
    test_root = os.path.join(args.raw, "GTSRB", "Final_Test", "Images")
    with open(os.path.join(args.raw, "GT-final_test.csv")) as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            cls = f"{int(row['ClassId']):05d}"  # match the training folder names
            link(os.path.join(test_root, row["Filename"]), "test", cls, row["Filename"])

    print(dict(counts))


if __name__ == "__main__":
    main()
