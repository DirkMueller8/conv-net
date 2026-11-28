"""Training-curve and comparison figures from checkpoints/*_history.json and *_summary.json.

    python src/plot_training.py
"""
import json

from config import CFG
from style import SERIES, TEXT_2, plt, save


def load(run, kind):
    path = CFG.ckpt_dir / f"{run}_{kind}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fig_curves(run, title):
    h = load(run, "history")
    if not h:
        return
    ep = [r["epoch"] for r in h]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, key, lab in [(a1, "loss", "loss (training includes augmentation, dropout, label smoothing)"),
                         (a2, "acc", "accuracy in % (zoomed to 90-100)")]:
        scale = 100 if key == "acc" else 1
        ax.plot(ep, [scale * r[f"train_{key}"] for r in h], color=SERIES[0], label="training")
        ax.plot(ep, [scale * r[f"val_{key}"] for r in h], color=SERIES[1], label="validation")
        ax.set_xlabel("epoch")
        ax.set_title(lab, fontsize=9, fontweight="normal", color=TEXT_2)
        ax.legend()
    a2.set_ylim(90, 100.2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save(fig, f"10_curves_{run}.png")


def fig_leak():
    """Validation accuracy vs test accuracy for the random and the track split."""
    rows = [(s, load(f"signnet_{s}", "summary")) for s in ("random", "track")]
    rows = [(s, r) for s, r in rows if r]
    if len(rows) < 2:
        return
    fig, ax = plt.subplots(figsize=(7, 3.6))
    labels = {"random": "random split\n(leaky)", "track": "split by track\n(honest)"}
    width = 0.36
    for i, (s, r) in enumerate(rows):
        for j, (key, name) in enumerate([("best_val_acc", "validation"), ("test_acc", "test")]):
            v = 100 * (1 - r[key])  # error rate is easier to compare than 99.x% accuracies
            x = i + (j - 0.5) * width
            ax.bar(x, v, width - 0.02, color=SERIES[j], label=name if i == 0 else None)
            ax.text(x, v + 0.03, f"{v:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(range(len(rows)), [labels[s] for s, _ in rows])
    ax.set_ylabel("error rate (%)")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the value labels
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    gap = 100 * (rows[0][1]["test_acc"] - rows[0][1]["best_val_acc"])
    ax.set_title("The leaky split promised zero errors. The test set disagreed.")
    save(fig, "11_leaky_split.png")
    print(f"random split: val->test accuracy change {gap:+.2f} pts")


if __name__ == "__main__":
    titles = {"signnet_track": "SignNet, split by track", "signnet_random": "SignNet, random (leaky) split",
              "resnet18_track": "ResNet-18 (transfer learning), split by track"}
    for run, t in titles.items():
        fig_curves(run, f"Training curves: {t}")
    fig_leak()
