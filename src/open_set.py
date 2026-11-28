"""The "cat is a stop sign" problem: what does a classifier say about things it was never taught?

A classifier always distributes 100% probability over its 43 classes, even for a cat. The only
defence used here is a confidence threshold on the top-1 probability. This script measures how
well that works, on three groups of images:

  * GTSRB test signs       (should be accepted)
  * CIFAR-10 photos        (cats, dogs, planes, ... should be rejected)
  * my unknown street signs (real signs outside the 43 classes, the hard case; from my_photos/)

    python src/open_set.py [--run signnet_track]

Writes article/figures/41_confidence.png, 42_threshold.png, 43_cats.png.
"""
import argparse
import csv
import json
import textwrap

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets

from config import CFG, CLASS_NAMES, ROOT
from data import load_split
from evaluate import predict_tensor
from models import load_checkpoint
from style import SERIES, TEXT_2, plt, save


def cifar_images(size):
    ds = datasets.CIFAR10(CFG.data_dir, train=False, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float()                 # [N,3,32,32]
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.round().clamp(0, 255).to(torch.uint8), torch.tensor(ds.targets), ds.classes


def unknown_photos(size):
    path = ROOT / "my_photos" / "labels.csv"
    if not path.exists():
        return None
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if int(r["class_id"]) < 0]
    imgs = [np.asarray(Image.open(ROOT / "my_photos" / r["file"]).convert("RGB")
                       .resize((size, size), Image.Resampling.BILINEAR)).copy() for r in rows]
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2) if imgs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="signnet_track")
    args = ap.parse_args()
    model, ckpt = load_checkpoint(CFG.ckpt_dir / f"{args.run}.pt")
    size = ckpt["img_size"]

    test = load_split("test", size)
    p_sign = predict_tensor(model, ckpt, test["images"])
    conf_sign = p_sign.max(1).values.numpy()
    sign_correct = (p_sign.argmax(1) == test["labels"]).numpy()

    c_imgs, c_labels, c_classes = cifar_images(size)
    p_cifar = predict_tensor(model, ckpt, c_imgs)
    conf_cifar = p_cifar.max(1).values.numpy()

    u_imgs = unknown_photos(size)
    conf_unknown = predict_tensor(model, ckpt, u_imgs).max(1).values.numpy() if u_imgs is not None else None

    # ---- numbers ---------------------------------------------------------------------------
    cat = c_classes.index("cat")
    is_cat = (c_labels == cat).numpy()
    cat_pred = p_cifar[is_cat].argmax(1)
    top_cat = torch.bincount(cat_pred, minlength=len(CLASS_NAMES)).topk(3)
    print(f"Cats are mostly called: " + ", ".join(f"{CLASS_NAMES[i]} ({n})" for n, i in
                                                  zip(top_cat.values.tolist(), top_cat.indices.tolist())))
    print(f"Cats called 'Stop': {(cat_pred == 14).sum().item()} of {is_cat.sum()}")

    thresholds = np.round(np.arange(0.0, 0.951, 0.05), 2)
    table = []
    for t in thresholds:
        row = {"threshold": float(t),
               "signs_accepted": float((conf_sign >= t).mean()),
               "signs_accepted_and_right": float(((conf_sign >= t) & sign_correct).mean()),
               "cifar_accepted": float((conf_cifar >= t).mean())}
        if conf_unknown is not None:
            row["unknown_signs_accepted"] = float((conf_unknown >= t).mean())
        table.append(row)
    print(f"{'thr':>5} {'signs kept':>11} {'CIFAR fooled':>13} {'my unknown fooled':>18}")
    for r in table:
        if r["threshold"] in (0.3, 0.5, 0.7, 0.8, 0.9):
            u = f"{100 * r['unknown_signs_accepted']:17.0f}%" if "unknown_signs_accepted" in r else ""
            print(f"{r['threshold']:5.2f} {100 * r['signs_accepted']:10.1f}% {100 * r['cifar_accepted']:12.1f}% {u}")
    (CFG.ckpt_dir / f"{args.run}_open_set.json").write_text(json.dumps(table, indent=1))

    # ---- figure 1: confidence distributions ----------------------------------------------------
    bins = np.linspace(0, 1, 41)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    groups = [(conf_sign, "traffic signs (GTSRB test)", SERIES[0]),
              (conf_cifar, "CIFAR-10 photos: cats, dogs, cars...", SERIES[1])]
    if conf_unknown is not None:
        groups.append((conf_unknown, f"my street signs outside the 43 classes (n={len(conf_unknown)})", SERIES[3]))
    for vals, lab, col in groups:
        w = np.full(len(vals), 100 / len(vals))
        ax.hist(vals, bins=bins, weights=w, histtype="step", linewidth=2, color=col, label=lab)
    ax.axvline(0.5, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(0.505, ax.get_ylim()[1] * 0.9, "threshold 0.5", fontsize=8, color=TEXT_2)
    ax.set_xlabel("model confidence (top-1 probability)")
    ax.set_ylabel("% of images in group")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Signs get high confidence, everything else mostly low. Mostly.")
    save(fig, "41_confidence.png")

    # ---- figure 2: threshold trade-off --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(thresholds, [100 * r["signs_accepted_and_right"] for r in table], color=SERIES[0],
            label="real signs accepted (and correct)")
    ax.plot(thresholds, [100 * r["cifar_accepted"] for r in table], color=SERIES[1],
            label="non-sign photos wrongly accepted")
    if conf_unknown is not None:
        ax.plot(thresholds, [100 * r["unknown_signs_accepted"] for r in table], color=SERIES[3],
                label="unknown street signs wrongly accepted")
    ax.axvline(0.5, color=TEXT_2, linestyle="--", linewidth=1)
    ax.set_xlabel("confidence threshold")
    ax.set_ylabel("%")
    ax.legend(loc="center left", fontsize=8)
    ax.set_title("Choosing the threshold: every setting trades misses against false alarms")
    save(fig, "42_threshold.png")

    # ---- figure 3: the most convinced cats ----------------------------------------------------
    cat_idx = np.nonzero(is_cat)[0]
    best = cat_idx[np.argsort(-conf_cifar[cat_idx])[:8]]
    fig, axes = plt.subplots(1, 8, figsize=(13, 2.6))
    for ax, i in zip(axes, best):
        ax.imshow(c_imgs[i].permute(1, 2, 0).numpy())
        ax.axis("off")
        k = int(p_cifar[i].argmax())
        ax.set_title(textwrap.fill(f"{CLASS_NAMES[k]} {conf_cifar[i]:.0%}", 16), fontsize=8,
                     loc="center", fontweight="normal", color=TEXT_2)
    n_fooled = int((conf_cifar[cat_idx] >= 0.5).sum())
    fig.suptitle(f"Cats, according to a traffic sign model ({n_fooled} of {len(cat_idx)} cats pass the 50% threshold)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "43_cats.png")


if __name__ == "__main__":
    main()
