"""Look inside the network: feature maps per layer, learned filters and Grad-CAM heatmaps.

    python src/explain.py                      # SignNet
    python src/explain.py --run resnet18_track # Grad-CAM for ResNet-18 as well

Writes to article/figures/:
    30_feature_maps.png        what each of the three conv stages "sees" for one sign
    31_filters.png             the 32 learned first-layer filters
    32_gradcam_<run>.png       where the network looks when it decides
"""
import argparse

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import CFG, CLASS_NAMES
from data import load_split
from models import gradcam_layer, load_checkpoint
from style import TEXT_2, plt, save

# classes used for the showcase figures: varied shapes and pictograms
SHOWCASE = [1, 14, 17, 25, 28, 33, 13, 40]


def normalise(ckpt, img_u8):
    mean = torch.tensor(ckpt["mean"]).view(3, 1, 1)
    std = torch.tensor(ckpt["std"]).view(3, 1, 1)
    return ((img_u8.float() / 255 - mean) / std)


def clear_example(test, c, rank=0):
    """A well-lit, high-contrast test image of class c."""
    idx = (test["labels"] == c).nonzero().flatten().tolist()
    big = [i for i in idx if test["orig_sizes"][i].min() >= 45] or idx

    def score(i):
        g = test["images"][i].float().mean(0)
        centre = g[10:-10, 10:-10]
        return centre.std().item() - 0.6 * abs(centre.mean().item() - 130)
    return sorted(big, key=score, reverse=True)[rank]


@torch.no_grad()
def fig_feature_maps(model, ckpt, test):
    i = clear_example(test, 25)  # road work
    x = normalise(ckpt, test["images"][i]).unsqueeze(0).cuda()
    maps = []
    for block in model.features:
        x = block(x)
        maps.append(x[0].float().cpu())
    n = 8
    fig, axes = plt.subplots(4, n, figsize=(12, 6.4))
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(test["images"][i].permute(1, 2, 0).numpy())
    axes[0, 0].set_title("input 48×48", fontsize=8, loc="left", fontweight="normal", color=TEXT_2)
    titles = ["stage 1: 32 maps of 24×24 (edges, colours)", "stage 2: 64 maps of 12×12 (parts, curves)",
              "stage 3: 128 maps of 6×6 (whole symbols)"]
    for r, (m, t) in enumerate(zip(maps, titles), start=1):
        strongest = m.mean((1, 2)).argsort(descending=True)[:n]  # the most active channels
        for c, ch in enumerate(strongest):
            axes[r, c].imshow(m[ch].numpy(), cmap="magma")
        axes[r, 0].set_title(t, fontsize=8, loc="left", fontweight="normal", color=TEXT_2)
    fig.suptitle("What the network sees: the image dissolves into ever more abstract feature maps",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, "30_feature_maps.png")


def fig_filters(model):
    w = model.features[0][0].weight.detach().float().cpu()  # [32, 3, 3, 3]
    w = (w - w.amin((1, 2, 3), keepdim=True)) / (w.amax((1, 2, 3), keepdim=True) - w.amin((1, 2, 3), keepdim=True))
    fig, axes = plt.subplots(2, 16, figsize=(12, 1.9))
    for ax, f in zip(axes.flat, w):
        ax.imshow(f.permute(1, 2, 0).numpy(), interpolation="nearest")
        ax.axis("off")
    fig.suptitle("The 32 first-layer filters SignNet learned by itself (3×3 pixels, colour)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, "31_filters.png")


def fig_gradcam(model, ckpt, test, run):
    idx = [clear_example(test, c) for c in SHOWCASE]
    x = torch.stack([normalise(ckpt, test["images"][i]) for i in idx]).cuda()
    with torch.no_grad():
        pred = model(x).argmax(1).tolist()
    with GradCAM(model=model, target_layers=[gradcam_layer(model, ckpt["model_name"])]) as cam:
        heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(p) for p in pred])
    fig, axes = plt.subplots(2, len(idx), figsize=(13, 3.9))
    for k, i in enumerate(idx):
        rgb = test["images"][i].permute(1, 2, 0).numpy().astype(np.float32) / 255
        axes[0, k].imshow(rgb)
        axes[1, k].imshow(show_cam_on_image(rgb, heat[k], use_rgb=True, image_weight=0.55))
        axes[0, k].set_title(CLASS_NAMES[pred[k]], fontsize=8, loc="center", fontweight="normal", color=TEXT_2)
        for ax in axes[:, k]:
            ax.axis("off")
    pretty = "SignNet" if ckpt["model_name"] == "signnet" else "ResNet-18"
    fig.suptitle(f"Grad-CAM: where {pretty} looks when it decides (red = most important)",
                 x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, f"32_gradcam_{run}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="signnet_track")
    args = p.parse_args()
    model, ckpt = load_checkpoint(CFG.ckpt_dir / f"{args.run}.pt")
    test = load_split("test", ckpt["img_size"])
    if ckpt["model_name"] == "signnet":
        fig_feature_maps(model, ckpt, test)
        fig_filters(model)
    fig_gradcam(model, ckpt, test, args.run)


if __name__ == "__main__":
    main()
