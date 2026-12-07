"""Classify traffic sign images with a trained checkpoint.

    python predict.py runs/exp/best.pt path/to/sign.png [more.png | folder/ ...]
"""
import argparse
import os

import torch
from PIL import Image

from data import eval_transform
from model import TrafficSignCNN, get_device

IMG_EXTS = (".png", ".jpg", ".jpeg", ".ppm", ".bmp", ".webp")


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = TrafficSignCNN(num_classes=len(ckpt["classes"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["classes"], ckpt["img_size"]


def expand(paths):
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                if name.lower().endswith(IMG_EXTS):
                    yield os.path.join(p, name)
        else:
            yield p


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    device = get_device()
    model, classes, img_size = load_model(args.checkpoint, device)
    tf = eval_transform(img_size)
    k = min(args.top, len(classes))

    for path in expand(args.images):
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        probs = model(x).softmax(1)[0].cpu()
        top_p, top_i = probs.topk(k)
        guesses = ", ".join(f"{classes[i]} {p:.1%}" for p, i in zip(top_p.tolist(), top_i.tolist()))
        print(f"{path}: {guesses}")


if __name__ == "__main__":
    main()
