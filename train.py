"""Train the traffic sign CNN.

    python train.py --data data/              # your dataset (see data.py for layout)
    python train.py --data fake --epochs 2    # smoke test on random images

Saves the best model (by val accuracy) to runs/<name>/best.pt, along with the
class names and settings that predict.py needs.
"""
import argparse
import json
import os
import time

import torch
from torch import nn

from data import build_loaders
from model import TrafficSignCNN, count_params, get_device


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dataset folder, or 'fake' for a smoke test")
    p.add_argument("--img-size", type=int, default=48)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3, help="peak learning rate (OneCycle)")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--val-frac", type=float, default=0.15, help="held out from train/ if there is no val/")
    p.add_argument("--balance", action="store_true", help="oversample rare classes")
    p.add_argument("--patience", type=int, default=8, help="stop after this many epochs without val improvement")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/exp")
    return p.parse_args()


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None):
    """One pass over loader. Trains if optimizer is given, otherwise evaluates."""
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def per_class_accuracy(model, loader, device, num_classes):
    model.eval()
    hits = torch.zeros(num_classes)
    totals = torch.zeros(num_classes)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        totals += torch.bincount(y, minlength=num_classes).float()
        hits += torch.bincount(y[pred == y], minlength=num_classes).float()
    return hits / totals.clamp(min=1), totals


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()
    os.makedirs(args.out, exist_ok=True)

    train_dl, val_dl, test_dl, classes = build_loaders(
        args.data, args.img_size, args.batch_size, args.val_frac, args.balance, args.workers, args.seed
    )
    print(f"device={device}  classes={len(classes)}  "
          f"train={len(train_dl.dataset)}  val={len(val_dl.dataset)}"
          + (f"  test={len(test_dl.dataset)}" if test_dl else ""))

    model = TrafficSignCNN(num_classes=len(classes)).to(device)
    print(f"model params: {count_params(model):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_dl)
    )

    ckpt_path = os.path.join(args.out, "best.pt")
    best_acc, best_epoch, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_dl, device, criterion, optimizer, scheduler)
        va_loss, va_acc = run_epoch(model, val_dl, device, eval_criterion)
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        flag = ""
        if va_acc > best_acc:
            best_acc, best_epoch, flag = va_acc, epoch, "  *saved"
            torch.save({
                "model": model.state_dict(),
                "classes": classes,
                "img_size": args.img_size,
                "epoch": epoch,
                "val_acc": va_acc,
                "args": vars(args),
            }, ckpt_path)
        print(f"epoch {epoch:3d}  train loss {tr_loss:.4f} acc {tr_acc:.4f}  "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}  ({time.time() - t0:.1f}s){flag}")
        if epoch - best_epoch >= args.patience:
            print(f"No val improvement for {args.patience} epochs; stopping.")
            break

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Reload the best weights for the final report.
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    print(f"\nbest val acc {best_acc:.4f} at epoch {best_epoch}  ->  {ckpt_path}")

    eval_dl, split = (test_dl, "test") if test_dl else (val_dl, "val")
    if test_dl:
        te_loss, te_acc = run_epoch(model, test_dl, device, eval_criterion)
        print(f"test loss {te_loss:.4f} acc {te_acc:.4f}")
    accs, totals = per_class_accuracy(model, eval_dl, device, len(classes))
    worst = accs.argsort()[:5].tolist()
    print(f"weakest classes on {split}: " + ", ".join(
        f"{classes[i]} {accs[i]:.2f} (n={int(totals[i])})" for i in worst))


if __name__ == "__main__":
    main()
