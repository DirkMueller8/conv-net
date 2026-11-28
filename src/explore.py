"""Explore GTSRB and render the data figures for the article.

    python src/explore.py

Writes to article/figures/:
    01_classes.png             one example of each of the 43 sign classes
    02_class_distribution.png  how unbalanced the classes are
    03_one_track.png           30 frames of the same physical sign: why random splits leak
    04_augmentation.png        one image, many augmented versions
    05_flip_problem.png        why horizontal flipping is forbidden here
and prints dataset statistics.
"""
import textwrap

import numpy as np
import torch
from torchvision.transforms import v2

from config import CFG, CLASS_NAMES, NUM_CLASSES
from data import load_split, split_indices
from style import SERIES, TEXT_2, plt, save


def to_img(t):  # uint8 [3,H,W] -> HxWx3 for imshow
    return t.permute(1, 2, 0).numpy()


def pick_clear(train, c):
    """Index of a crisp example of class c: large original size, then highest contrast."""
    idx = (train["labels"] == c).nonzero().flatten().tolist()
    big = [i for i in idx if train["orig_sizes"][i].min() >= 50] or idx
    def score(i):  # contrast inside the sign area, penalising backlit / washed-out shots
        g = train["images"][i].float().mean(0)
        h = g.shape[0]
        centre = g[h // 5: -h // 5, h // 5: -h // 5]
        return centre.std().item() - 0.6 * abs(centre.mean().item() - 130)
    return max(big, key=score)


def fig_classes(train):
    fig, axes = plt.subplots(5, 9, figsize=(12, 8.6))
    for ax in axes.flat:
        ax.axis("off")
    for c in range(NUM_CLASSES):
        ax = axes.flat[c]
        ax.imshow(to_img(train["images"][pick_clear(train, c)]))
        ax.set_title(textwrap.fill(f"{c}: {CLASS_NAMES[c]}", 18), fontsize=7, color=TEXT_2,
                     loc="center", fontweight="normal")
    fig.suptitle("The 43 traffic sign classes in GTSRB", x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.01, hspace=0.45, wspace=0.08)
    save(fig, "01_classes.png")


def fig_distribution(train):
    counts = torch.bincount(train["labels"], minlength=NUM_CLASSES).numpy()
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(range(NUM_CLASSES), counts[order], color=SERIES[0], height=0.7)
    ax.set_yticks(range(NUM_CLASSES), [CLASS_NAMES[i] for i in order], fontsize=7)
    ax.set_xlabel("training images")
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.01)
    for y, i in enumerate(order):
        ax.text(counts[i] + 15, y, str(counts[i]), va="center", fontsize=6.5, color=TEXT_2)
    ratio = counts.max() / counts.min()
    ax.set_title(f"Unbalanced classes: the most common sign has {ratio:.0f}x more images than the rarest")
    save(fig, "02_class_distribution.png")


def fig_track(train):
    labels, tracks = train["labels"], train["tracks"]
    # a 'Speed limit 30' track with a full 30 frames
    c = 1
    t = next(t for t in sorted(set(tracks[labels == c].tolist()))
             if ((labels == c) & (tracks == t)).sum() == 30)
    idx = ((labels == c) & (tracks == t)).nonzero().flatten()
    fig, axes = plt.subplots(3, 10, figsize=(12, 4))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(to_img(train["images"][i]))
        ax.axis("off")
    fig.suptitle("One physical sign, 30 frames: shuffle these at random and the test is leaked",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "03_one_track.png")


def fig_augmentation(train):
    from data import train_transform
    aug = train_transform([0, 0, 0], [1, 1, 1])  # identity normalisation for display
    c = 25  # road work
    src = train["images"][pick_clear(train, c)]
    torch.manual_seed(3)
    fig, axes = plt.subplots(2, 6, figsize=(11, 4))
    axes.flat[0].imshow(to_img(src))
    axes.flat[0].set_title("original", loc="center", fontsize=9)
    for ax in axes.flat[1:]:
        ax.imshow(aug(src).clamp(0, 1).permute(1, 2, 0).numpy())
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle("Data augmentation: every epoch the network sees a slightly different sign",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "04_augmentation.png")


def fig_flip(train):
    left, right = train["images"][pick_clear(train, 34)], train["images"][pick_clear(train, 33)]
    panels = [(left, "Turn left ahead (34)"), (v2.functional.horizontal_flip(left), "...flipped"),
              (right, "Turn right ahead (33)")]
    fig, axes = plt.subplots(1, 3, figsize=(8, 3.2))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(to_img(img))
        ax.set_title(title, loc="center", fontsize=10)
        ax.axis("off")
    fig.suptitle("Why no horizontal flips: augmentation can change the label",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    save(fig, "05_flip_problem.png")


def export_examples(classes=(1, 14, 17, 25, 33, 40, 12, 28)):
    """Copy the largest test image of a few classes to examples/ (used by the web app)."""
    import csv
    from PIL import Image
    root = CFG.data_dir / "gtsrb"
    rows = list(csv.DictReader(open(root / "GT-final_test.csv"), delimiter=";"))
    out = CFG.data_dir.parent / "examples"
    out.mkdir(exist_ok=True)
    for c in classes:
        r = max((r for r in rows if int(r["ClassId"]) == c), key=lambda r: min(int(r["Width"]), int(r["Height"])))
        name = CLASS_NAMES[c].lower().replace(" ", "_").replace("/", "_")
        Image.open(root / "GTSRB" / "Final_Test" / "Images" / r["Filename"]).save(out / f"{name}.png")
    print(f"exported {len(classes)} example images to {out}")


def main():
    train, test = load_split("train"), load_split("test")
    export_examples()
    tr, va = split_indices(train["labels"], train["tracks"], "track")
    sizes = torch.cat([train["orig_sizes"], test["orig_sizes"]]).float()
    n_tracks = len(set(zip(train["labels"].tolist(), train["tracks"].tolist())))
    print(f"train images {len(train['labels'])} in {n_tracks} tracks | test images {len(test['labels'])}")
    print(f"track split: {len(tr)} train / {len(va)} val")
    print(f"original image size: min {sizes.min():.0f}px, median {sizes.median():.0f}px, max {sizes.max():.0f}px")
    fig_classes(train)
    fig_distribution(train)
    fig_track(train)
    fig_augmentation(train)
    fig_flip(train)


if __name__ == "__main__":
    main()
