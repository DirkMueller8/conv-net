"""GTSRB data pipeline.

* Downloads GTSRB via torchvision (first run only).
* Decodes and resizes every image once and caches the result as a uint8 tensor file,
  so later runs start in seconds. The whole set fits in RAM easily.
* Splits training data into train/validation either at random (leaky!) or by *track*.
  A track is one physical sign photographed ~30 times as the car drove past;
  near-identical frames must not end up on both sides of the split.
* Augmentation deliberately avoids horizontal flips: a flipped "Turn left" is a "Turn right".
"""
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets
from torchvision.transforms import v2
from tqdm import tqdm

from config import CFG


# ---------------------------------------------------------------------------
# Loading + caching
# ---------------------------------------------------------------------------
def load_split(split: str, img_size: int = CFG.img_size) -> dict:
    """Return {"images": uint8 [N,3,H,W], "labels": [N], "tracks": [N], "orig_sizes": [N,2]}."""
    CFG.data_dir.mkdir(parents=True, exist_ok=True)
    cache = CFG.data_dir / f"gtsrb_{split}_{img_size}px.pt"
    if cache.exists():
        return torch.load(cache)

    ds = datasets.GTSRB(root=CFG.data_dir, split=split, download=True)
    samples = ds._samples  # list of (path, class_id), so we can read track ids from filenames
    n = len(samples)
    images = torch.empty((n, 3, img_size, img_size), dtype=torch.uint8)
    labels = torch.empty(n, dtype=torch.long)
    tracks = torch.full((n,), -1, dtype=torch.long)
    orig_sizes = torch.empty((n, 2), dtype=torch.long)

    for i, (path, label) in enumerate(tqdm(samples, desc=f"Caching GTSRB {split}")):
        img = Image.open(path).convert("RGB")
        orig_sizes[i] = torch.tensor(img.size)
        img = img.resize((img_size, img_size), Image.Resampling.BILINEAR)
        images[i] = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)
        labels[i] = label
        if split == "train":  # training filenames look like 00012_00029.ppm  ->  track 12, frame 29
            tracks[i] = int(Path(path).stem.split("_")[0])

    data = {"images": images, "labels": labels, "tracks": tracks, "orig_sizes": orig_sizes}
    torch.save(data, cache)
    return data


# ---------------------------------------------------------------------------
# Train / validation split
# ---------------------------------------------------------------------------
def split_indices(labels, tracks, mode: str = "track", val_fraction: float = CFG.val_fraction,
                  seed: int = CFG.seed):
    """Return (train_idx, val_idx).

    mode="random": shuffle individual images. Frames of the same physical sign leak into
                   both sets, so validation accuracy is too optimistic.
    mode="track":  hold out whole tracks, stratified per class, which is the honest version.
    """
    rng = random.Random(seed)
    n = len(labels)
    if mode == "random":
        idx = list(range(n))
        rng.shuffle(idx)
        k = int(n * val_fraction)
        return sorted(idx[k:]), sorted(idx[:k])

    if mode != "track":
        raise ValueError(f"unknown split mode {mode!r}")

    groups = defaultdict(list)                      # (class, track) -> image indices
    for i, (c, t) in enumerate(zip(labels.tolist(), tracks.tolist())):
        groups[(c, t)].append(i)
    tracks_per_class = defaultdict(list)
    for key in groups:
        tracks_per_class[key[0]].append(key)

    train_idx, val_idx = [], []
    for c in sorted(tracks_per_class):
        keys = sorted(tracks_per_class[c])
        rng.shuffle(keys)
        n_val = max(1, round(len(keys) * val_fraction))
        for k in keys[:n_val]:
            val_idx += groups[k]
        for k in keys[n_val:]:
            train_idx += groups[k]
    return sorted(train_idx), sorted(val_idx)


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def channel_stats(images: torch.Tensor):
    """Per-channel mean/std of a uint8 image tensor, as plain lists (stored in checkpoints)."""
    x = images.float().div_(255)
    return x.mean(dim=(0, 2, 3)).tolist(), x.std(dim=(0, 2, 3)).tolist()


def train_transform(mean, std):
    return v2.Compose([
        v2.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))], p=0.25),
        # NOTE: no RandomHorizontalFlip, because it would swap "left" and "right" signs.
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
    ])


def eval_transform(mean, std):
    return v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])


class TensorImageDataset(Dataset):
    """Wraps an in-memory uint8 image tensor; applies a transform per sample."""

    def __init__(self, images, labels, transform=None):
        self.images, self.labels, self.transform = images, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.transform is not None:
            x = self.transform(x)
        return x, self.labels[i]


def _loader(ds, shuffle, batch_size, num_workers):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=True, persistent_workers=num_workers > 0, drop_last=False)


def build_loaders(split_mode="track", batch_size=CFG.batch_size, num_workers=CFG.num_workers):
    """Return train/val/test loaders plus the normalisation stats."""
    train_all = load_split("train")
    test = load_split("test")
    tr_idx, va_idx = split_indices(train_all["labels"], train_all["tracks"], mode=split_mode)
    tr_idx, va_idx = torch.tensor(tr_idx), torch.tensor(va_idx)

    mean, std = channel_stats(train_all["images"][tr_idx])
    tr_ds = TensorImageDataset(train_all["images"][tr_idx], train_all["labels"][tr_idx],
                               train_transform(mean, std))
    va_ds = TensorImageDataset(train_all["images"][va_idx], train_all["labels"][va_idx],
                               eval_transform(mean, std))
    te_ds = TensorImageDataset(test["images"], test["labels"], eval_transform(mean, std))

    return {
        "train": _loader(tr_ds, True, batch_size, num_workers),
        "val": _loader(va_ds, False, batch_size * 2, num_workers),
        "test": _loader(te_ds, False, batch_size * 2, num_workers),
        "mean": mean,
        "std": std,
    }
