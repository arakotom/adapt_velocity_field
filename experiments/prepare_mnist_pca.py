#!/usr/bin/env python3
"""Prepare a single compact 64D MNIST PCA dataset + frozen digit classifier (data/mnist_pca64.pt).

Run once on a machine/login node with access to MNIST (or --download):
    python experiments/prepare_mnist_pca.py --download
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST


class PCADigitClassifier(nn.Module):
    """Lightweight MLP digit classifier operating directly in 64D PCA space."""

    def __init__(self, in_dim: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit 64D PCA on MNIST and train a frozen 64D digit classifier."
    )
    parser.add_argument(
        "--mnist-dir",
        type=Path,
        default=Path("data/mnist_raw"),
        help="Directory holding raw MNIST files (or download cache).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/mnist_pca64.pt"),
        help="Output single-file PyTorch bundle (default: data/mnist_pca64.pt).",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=64,
        help="Number of principal components to retain (default: 64).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download MNIST if not already present in --mnist-dir.",
    )
    parser.add_argument(
        "--clf-epochs",
        type=int,
        default=25,
        help="Epochs to train the frozen 64D digit classifier (default: 25).",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)

    train_ds = MNIST(root=str(args.mnist_dir), train=True, download=args.download)
    test_ds = MNIST(root=str(args.mnist_dir), train=False, download=args.download)

    train_x = train_ds.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    train_y = train_ds.targets.to(dtype=torch.long)
    test_x = test_ds.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    test_y = test_ds.targets.to(dtype=torch.long)

    # Fit exact PCA via SVD on the 60,000 training images.
    pca_mean = train_x.mean(dim=0)
    centered = train_x - pca_mean
    _, svals, vh = torch.linalg.svd(centered, full_matrices=False)
    components = vh[: args.pca_dim].contiguous()  # [pca_dim, 784]
    total_var = (svals**2).sum().item()
    explained_var = float((svals[: args.pca_dim] ** 2).sum().item() / total_var)

    train_z = (train_x - pca_mean) @ components.T  # [60000, pca_dim]
    test_z = (test_x - pca_mean) @ components.T  # [10000, pca_dim]

    print(
        f"Fitted {args.pca_dim}D PCA on MNIST ({len(train_z)} train / {len(test_z)} test); "
        f"explained variance = {100.0 * explained_var:.2f}%."
    )

    # Class centroids and mean per-coordinate within-class std.
    centers = torch.stack([train_z[train_y == c].mean(dim=0) for c in range(10)], dim=0)
    within_vars = [
        float(train_z[train_y == c].var(dim=0, unbiased=True).mean().item())
        for c in range(10)
    ]
    sigma_mode = float((sum(within_vars) / len(within_vars)) ** 0.5)
    overall_var_per_dim = train_z.var(dim=0, unbiased=True)

    # Train frozen MLP classifier in 64D PCA space for digit-proportion evaluation.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf = PCADigitClassifier(in_dim=args.pca_dim, num_classes=10).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(train_z, train_y), batch_size=256, shuffle=True)

    for epoch in range(1, args.clf_epochs + 1):
        clf.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(clf(bx), by)
            loss.backward()
            opt.step()

    clf.eval()
    with torch.no_grad():
        logits = clf(test_z.to(device))
        preds = logits.argmax(dim=1).cpu()
        test_acc = float((preds == test_y).to(torch.float32).mean().item())
    print(f"Trained 64D PCA digit classifier: test accuracy = {100.0 * test_acc:.2f}%.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pca_dim": args.pca_dim,
        "pca_mean": pca_mean.cpu(),
        "pca_components": components.cpu(),
        "explained_var_ratio": explained_var,
        "train_z": train_z.cpu(),
        "train_y": train_y.cpu(),
        "test_z": test_z.cpu(),
        "test_y": test_y.cpu(),
        "class_centers": centers.cpu(),
        "sigma_mode": sigma_mode,
        "overall_var_per_dim": overall_var_per_dim.cpu(),
        "clf_state_dict": {k: v.cpu() for k, v in clf.state_dict().items()},
        "clf_test_acc": test_acc,
    }
    torch.save(payload, args.output)
    print(f"Saved single-file bundle to {args.output} ({args.output.stat().st_size / 1e6:.2f} MB).")


if __name__ == "__main__":
    main()
