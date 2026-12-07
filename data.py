"""Data loading for traffic sign images.

Expected layout (one subfolder per class; the folder name is the label):

    data/
      train/
        stop/        img001.png ...
        yield/       ...
        speed_30/    ...
      val/           (optional: same class folders; if missing, part of train is held out)
      test/          (optional: same class folders)

GTSRB from Kaggle already fits this layout if you point --data at the folder
holding Train/ (folders 0..42). Folder names are matched case-insensitively.
"""
import os

import torch
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms

MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


def train_transform(img_size):
    # No horizontal flips: mirroring changes a sign's meaning (left vs right turn)
    # and mirrored text isn't a real sign.
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=6),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.02),
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def eval_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def _find_split(root, name):
    """Return root/<name>, matched case-insensitively, or None."""
    if not os.path.isdir(root):
        return None
    for entry in os.listdir(root):
        if entry.lower() == name and os.path.isdir(os.path.join(root, entry)):
            return os.path.join(root, entry)
    return None


def _split_indices(targets, val_frac, seed):
    """Stratified split: hold out val_frac of each class."""
    g = torch.Generator().manual_seed(seed)
    by_class = {}
    for i, t in enumerate(targets):
        by_class.setdefault(t, []).append(i)
    train_idx, val_idx = [], []
    for idxs in by_class.values():
        perm = torch.randperm(len(idxs), generator=g).tolist()
        n_val = max(1, int(len(idxs) * val_frac)) if len(idxs) > 1 else 0
        val_idx += [idxs[p] for p in perm[:n_val]]
        train_idx += [idxs[p] for p in perm[n_val:]]
    return train_idx, val_idx


def _fake_datasets(img_size, num_classes=43):
    """Random images, for checking the pipeline runs before real data exists."""
    mk = lambda n, tf, seed: datasets.FakeData(n, (3, img_size, img_size), num_classes, tf, random_offset=seed)
    train = mk(2000, train_transform(img_size), 0)
    val = mk(400, eval_transform(img_size), 10_000)
    classes = [str(i) for i in range(num_classes)]
    return train, val, None, classes, None


def build_datasets(data_dir, img_size, val_frac=0.15, seed=0):
    """Return (train_ds, val_ds, test_ds_or_None, class_names, train_targets)."""
    if data_dir == "fake":
        return _fake_datasets(img_size)

    train_dir = _find_split(data_dir, "train")
    if train_dir is None:
        raise FileNotFoundError(f"No train/ folder found in {data_dir!r}. See data.py for the expected layout.")
    val_dir = _find_split(data_dir, "val")
    test_dir = _find_split(data_dir, "test")

    train_full = datasets.ImageFolder(train_dir, transform=train_transform(img_size))
    classes = train_full.classes

    if val_dir:
        train_ds = train_full
        val_ds = datasets.ImageFolder(val_dir, transform=eval_transform(img_size))
        _check_classes(val_ds, classes, "val")
        train_targets = train_full.targets
    else:
        # Same files, two transforms: augmented view for train, clean view for val.
        eval_view = datasets.ImageFolder(train_dir, transform=eval_transform(img_size))
        tr_idx, va_idx = _split_indices(train_full.targets, val_frac, seed)
        train_ds = Subset(train_full, tr_idx)
        val_ds = Subset(eval_view, va_idx)
        train_targets = [train_full.targets[i] for i in tr_idx]

    test_ds = None
    if test_dir:
        try:
            test_ds = datasets.ImageFolder(test_dir, transform=eval_transform(img_size))
            _check_classes(test_ds, classes, "test")
        except (FileNotFoundError, ValueError) as e:
            # e.g. Kaggle GTSRB's Test/ is a flat folder labelled by a CSV.
            print(f"Skipping test/: {e}")
            test_ds = None

    return train_ds, val_ds, test_ds, classes, train_targets


def _check_classes(ds, classes, split):
    if ds.classes != classes:
        raise ValueError(f"{split}/ class folders {ds.classes} don't match train/ {classes}")


def build_loaders(data_dir, img_size, batch_size, val_frac=0.15, balance=False, workers=2, seed=0):
    train_ds, val_ds, test_ds, classes, train_targets = build_datasets(data_dir, img_size, val_frac, seed)

    sampler = None
    if balance and train_targets is not None:
        # Oversample rare classes so every class is seen about equally often.
        counts = torch.bincount(torch.tensor(train_targets), minlength=len(classes)).float()
        weights = (1.0 / counts.clamp(min=1))[torch.tensor(train_targets)]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_targets), replacement=True)

    kw = dict(batch_size=batch_size, num_workers=workers, persistent_workers=workers > 0)
    train_dl = DataLoader(train_ds, shuffle=sampler is None, sampler=sampler, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, shuffle=False, **kw)
    test_dl = DataLoader(test_ds, shuffle=False, **kw) if test_ds is not None else None
    return train_dl, val_dl, test_dl, classes
