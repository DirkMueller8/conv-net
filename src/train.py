"""Part 1: train a traffic-sign classifier on the GPU.

Examples (run from the project root):
    python src/train.py                          # SignNet, honest track-based split
    python src/train.py --model resnet18         # transfer learning
    python src/train.py --split random           # the leaky split, for comparison

Outputs, named <model>_<split>:
    checkpoints/<run>.pt            best model (by validation accuracy) + metadata
    checkpoints/<run>_history.json  per-epoch curves
    checkpoints/<run>_summary.json  final validation & test numbers
    runs/<run>/                     TensorBoard logs  (tensorboard --logdir runs)
"""
import argparse
import json
import sys
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from config import CFG, CLASS_NAMES
from data import build_loaders
from models import build_model, count_params


def run_epoch(model, loader, device, criterion, optimizer=None, scheduler=None):
    """One pass over `loader`. Trains if an optimizer is given, otherwise just evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            # bfloat16 mixed precision: tensor cores on the RTX 4070, no gradient scaler needed
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += y.size(0)
    return total_loss / n, correct / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="signnet", choices=["signnet", "resnet18"])
    p.add_argument("--split", default="track", choices=["track", "random"])
    p.add_argument("--epochs", type=int, default=CFG.epochs)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=CFG.batch_size)
    p.add_argument("--workers", type=int, default=CFG.num_workers)
    args = p.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # show progress live even when piped to a log

    torch.manual_seed(CFG.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not found. Check the PyTorch install (see README).")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True  # let cuDNN pick the fastest conv algorithms

    run = f"{args.model}_{args.split}"
    lr = args.lr or CFG.lr[args.model]
    CFG.ckpt_dir.mkdir(parents=True, exist_ok=True)

    loaders = build_loaders(args.split, args.batch_size, args.workers)
    model = build_model(args.model, CFG.img_size).to(device, memory_format=torch.channels_last)
    n_params = count_params(model)
    print(f"[{run}] {n_params / 1e6:.2f} M parameters | train {len(loaders['train'].dataset)} "
          f"| val {len(loaders['val'].dataset)} | test {len(loaders['test'].dataset)} | lr {lr}")

    train_crit = nn.CrossEntropyLoss(label_smoothing=CFG.label_smoothing)
    eval_crit = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CFG.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=args.epochs, steps_per_epoch=len(loaders["train"]))
    writer = SummaryWriter(CFG.runs_dir / run)

    history, best_acc, best_epoch = [], -1.0, 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        te = time.perf_counter()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], device, train_crit, optimizer, scheduler)
        va_loss, va_acc = run_epoch(model, loaders["val"], device, eval_crit)
        dt = time.perf_counter() - te
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "seconds": dt})
        for k in ("loss", "acc"):
            writer.add_scalars(k, {"train": history[-1][f"train_{k}"], "val": history[-1][f"val_{k}"]}, epoch)

        flag = ""
        if va_acc > best_acc:
            best_acc, best_epoch, flag = va_acc, epoch, "  * saved"
            torch.save({
                "model_name": args.model, "state_dict": model.state_dict(),
                "img_size": CFG.img_size, "mean": loaders["mean"], "std": loaders["std"],
                "class_names": CLASS_NAMES, "epoch": epoch, "val_acc": va_acc, "split": args.split,
            }, CFG.ckpt_dir / f"{run}.pt")
        print(f"epoch {epoch:2d}/{args.epochs} | train loss {tr_loss:.3f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.4f} | {dt:4.1f}s{flag}")
        if epoch - best_epoch >= CFG.patience and epoch < args.epochs:
            print(f"Early stopping: no improvement for {CFG.patience} epochs.")
            break
    train_minutes = (time.perf_counter() - t0) / 60

    # Final test-set evaluation of the *selected* model. Test data played no part in
    # training or model selection, so this is the honest number to report.
    ckpt = torch.load(CFG.ckpt_dir / f"{run}.pt", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc = run_epoch(model, loaders["test"], device, eval_crit)
    writer.close()

    summary = {"run": run, "model": args.model, "split": args.split, "params": n_params,
               "lr": lr, "epochs_run": len(history), "best_epoch": best_epoch,
               "best_val_acc": best_acc, "test_acc": te_acc, "test_loss": te_loss,
               "train_minutes": train_minutes, "gpu": torch.cuda.get_device_name(0)}
    (CFG.ckpt_dir / f"{run}_history.json").write_text(json.dumps(history, indent=1))
    (CFG.ckpt_dir / f"{run}_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nBest val acc {best_acc:.4f} (epoch {best_epoch}) | TEST acc {te_acc:.4f} | "
          f"training time {train_minutes:.1f} min")


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this file
    main()
