"""Warm-up: the smallest useful CNN on MNIST handwritten digits.

    python src/warmup_mnist.py

A complete training loop in ~60 lines. Expect ~99% test accuracy in under a minute.
"""
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from config import CFG


def main():
    device = torch.device("cuda")
    tf = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.1307], [0.3081])])
    train = datasets.MNIST(CFG.data_dir, train=True, download=True, transform=tf)
    test = datasets.MNIST(CFG.data_dir, train=False, download=True, transform=tf)
    train_dl = DataLoader(train, batch_size=128, shuffle=True, num_workers=2, persistent_workers=True)
    test_dl = DataLoader(test, batch_size=1000, num_workers=2)

    model = nn.Sequential(                          # 28x28x1
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # -> 14x14x32
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # -> 7x7x64
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(128, 10),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, 4):
        t0 = time.perf_counter()
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)   # 1. forward pass: how wrong are we?
            opt.zero_grad()
            loss.backward()               # 2. backpropagation: which weights are to blame?
            opt.step()                    # 3. nudge every weight a little in the right direction

        model.eval()
        correct = 0
        with torch.no_grad():
            for x, y in test_dl:
                correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
        print(f"epoch {epoch}: test accuracy {correct / len(test):.4f}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
