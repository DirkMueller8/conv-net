"""Evaluate a trained model on the held-out test set and render the result figures.

    python src/evaluate.py                       # checkpoints/signnet_track.pt
    python src/evaluate.py --run resnet18_track

Writes to article/figures/:
    20_confusions_<run>.png    the most frequent mix-ups
    21_per_class_<run>.png     test accuracy per sign class
    22_failures_<run>.png      gallery of misclassified test images
    23_robustness.png          accuracy under noise / blur / darkness / occlusion (all runs found)
and checkpoints/<run>_eval.json with the numbers.
"""
import argparse
import json
import textwrap

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix

from config import CFG, CLASS_NAMES, NUM_CLASSES
from data import load_split
from models import load_checkpoint
from style import SERIES, TEXT_2, plt, save


@torch.no_grad()
def predict_tensor(model, ckpt, images_u8, batch=1024, corrupt=None):
    """Softmax probabilities for a uint8 [N,3,H,W] tensor; `corrupt` optionally degrades the
    float images in [0,1] before normalisation (for robustness tests)."""
    mean = torch.tensor(ckpt["mean"], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(ckpt["std"], device="cuda").view(1, 3, 1, 1)
    out = []
    for i in range(0, len(images_u8), batch):
        x = images_u8[i:i + batch].cuda().float() / 255
        if corrupt is not None:
            x = corrupt(x).clamp(0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model((x - mean) / std)
        out.append(logits.float().softmax(1).cpu())
    return torch.cat(out)


# --- corruptions: each takes a batch in [0,1] and a severity in [0,1] ---------------------------
def noise(x, s):
    return x + torch.randn_like(x) * 0.35 * s


def blur(x, s):
    k = 1 + 2 * round(4 * s)  # kernel 1,3,5,7,9
    return x if k == 1 else F.avg_pool2d(x, k, stride=1, padding=k // 2, count_include_pad=False)


def darken(x, s):
    return x * (1 - 0.9 * s)


def occlude(x, s):
    """Grey square over a random position, side up to 60% of the image."""
    side = int(x.shape[-1] * 0.6 * s)
    if side == 0:
        return x
    x = x.clone()
    g = torch.Generator().manual_seed(0)
    for i in range(len(x)):
        r, c = torch.randint(0, x.shape[-1] - side + 1, (2,), generator=g).tolist()
        x[i, :, r:r + side, c:c + side] = 0.5
    return x


CORRUPTIONS = {"noise": noise, "blur": blur, "darkness": darken, "occlusion": occlude}
SEVERITIES = [0, 0.25, 0.5, 0.75, 1.0]


def robustness(model, ckpt, test):
    torch.manual_seed(0)
    res = {}
    for name, fn in CORRUPTIONS.items():
        accs = []
        for s in SEVERITIES:
            probs = predict_tensor(model, ckpt, test["images"], corrupt=lambda x: fn(x, s))
            accs.append((probs.argmax(1) == test["labels"]).float().mean().item())
        res[name] = accs
    return res


# --- figures -------------------------------------------------------------------------------------
def fig_confusions(cm, run, k=12):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((off[t, p], t, p) for t in range(NUM_CLASSES) for p in range(NUM_CLASSES) if off[t, p]),
                   reverse=True)[:k]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(pairs) + 1))
    labels = [f"{CLASS_NAMES[t]}  →  {CLASS_NAMES[p]}" for _, t, p in pairs]
    vals = [n for n, _, _ in pairs]
    ax.barh(range(len(pairs))[::-1], vals, color=SERIES[1], height=0.65)
    ax.set_yticks(range(len(pairs))[::-1], labels, fontsize=8)
    for y, v in zip(range(len(pairs))[::-1], vals):
        ax.text(v + 0.2, y, str(v), va="center", fontsize=8, color=TEXT_2)
    ax.set_xlabel("test images (true sign  →  predicted sign)")
    ax.grid(axis="y", visible=False)
    ax.set_title("The most common mistakes")
    save(fig, f"20_confusions_{run}.png")


def fig_per_class(cm, run):
    acc = cm.diagonal() / cm.sum(1)
    order = np.argsort(acc)
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh(range(NUM_CLASSES), 100 * acc[order], color=SERIES[0], height=0.7)
    ax.set_yticks(range(NUM_CLASSES), [CLASS_NAMES[i] for i in order], fontsize=7)
    lo = max(0, 100 * acc.min() - 3)
    ax.set_xlim(lo, 100.5)
    for y, i in enumerate(order):
        ax.text(100 * acc[i] - 0.1, y, f"{100 * acc[i]:.1f}", va="center", ha="right", fontsize=6.5, color="white")
    ax.set_xlabel(f"test accuracy (%), axis starts at {lo:.0f}%")
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.01)
    ax.set_title("Accuracy per sign class (weakest at the bottom)")
    save(fig, f"21_per_class_{run}.png")


def fig_failures(test, probs, run, n=24):
    pred = probs.argmax(1)
    wrong = (pred != test["labels"]).nonzero().flatten()
    if len(wrong) == 0:
        return
    conf = probs.max(1).values[wrong]
    wrong = wrong[conf.argsort(descending=True)][:n]  # most confident mistakes first
    cols = 8
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.3 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, wrong.tolist()):
        ax.imshow(test["images"][i].permute(1, 2, 0).numpy())
        t, p = test["labels"][i].item(), pred[i].item()
        ax.set_title(textwrap.fill(f"is: {CLASS_NAMES[t]}", 22) + "\n" +
                     textwrap.fill(f"said: {CLASS_NAMES[p]} ({100 * probs[i, p]:.0f}%)", 22),
                     fontsize=6.5, loc="center", fontweight="normal", color=TEXT_2)
    fig.suptitle("The model's most confident mistakes on the test set", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, f"22_failures_{run}.png")


def fig_robustness():
    runs = [(r, json.loads((CFG.ckpt_dir / f"{r}_eval.json").read_text()))
            for r in ("signnet_track", "resnet18_track") if (CFG.ckpt_dir / f"{r}_eval.json").exists()]
    if not runs:
        return
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    pretty = {"signnet_track": "SignNet (from scratch)", "resnet18_track": "ResNet-18 (transfer)"}
    for ax, name in zip(axes, CORRUPTIONS):
        for k, (run, ev) in enumerate(runs):
            ax.plot([100 * s for s in SEVERITIES], [100 * a for a in ev["robustness"][name]],
                    color=SERIES[k], marker="o", markersize=5, label=pretty[run])
        ax.set_title(name, fontsize=10, fontweight="normal", color=TEXT_2)
        ax.set_xlabel("severity (%)")
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("How gracefully does accuracy degrade when images get worse?", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "23_robustness.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="signnet_track")
    p.add_argument("--no-robustness", action="store_true")
    args = p.parse_args()

    model, ckpt = load_checkpoint(CFG.ckpt_dir / f"{args.run}.pt")
    test = load_split("test", ckpt["img_size"])
    probs = predict_tensor(model, ckpt, test["images"])
    pred = probs.argmax(1).numpy()
    y = test["labels"].numpy()
    acc = (pred == y).mean()
    cm = confusion_matrix(y, pred, labels=range(NUM_CLASSES))
    print(f"[{args.run}] test accuracy {acc:.4f}  ({(pred != y).sum()} of {len(y)} wrong)")
    report = classification_report(y, pred, target_names=CLASS_NAMES, digits=3, output_dict=True)

    result = {"run": args.run, "test_acc": float(acc), "n_wrong": int((pred != y).sum()),
              "per_class_acc": (cm.diagonal() / cm.sum(1)).tolist(), "macro_f1": report["macro avg"]["f1-score"]}
    if not args.no_robustness:
        result["robustness"] = robustness(model, ckpt, test)
        for k, v in result["robustness"].items():
            print(f"  {k:9s} " + "  ".join(f"{100 * a:5.1f}" for a in v))
    (CFG.ckpt_dir / f"{args.run}_eval.json").write_text(json.dumps(result, indent=1))

    fig_confusions(cm, args.run)
    fig_per_class(cm, args.run)
    fig_failures(test, probs, args.run)
    fig_robustness()


if __name__ == "__main__":
    main()
