#!/usr/bin/env python3
"""Prepare a 64D separated MNIST feature embedding (data/mnist_sep64.pt).

Trains a lightweight CNN encoder with a cross-entropy classification head (which naturally
separates the 10 digit classes into distinct clusters) plus a linear decoder for visualization,
then saves the exact same single-file bundle schema as ``prepare_mnist_pca.py`` so
``EmpiricalPCADistribution``, ``train.py``, and ``eval_mnist_pca.py`` work without changes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST


class SepMNISTEncoder(nn.Module):
    """Lightweight MLP encoder mapping flattened 28x28 MNIST to a separated 64D space."""

    def __init__(self, out_dim: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.SiLU(),
            nn.Linear(256, out_dim),
        )
        self.head = nn.Linear(out_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return z, self.head(z)


class PCADigitClassifier(nn.Module):
    """Frozen MLP digit classifier operating in the 64D embedding space."""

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
        description="Build a 64D separated MNIST embedding bundle (data/mnist_sep64.pt)."
    )
    parser.add_argument("--mnist-dir", type=Path, default=Path("data/mnist_raw"))
    parser.add_argument("--output", type=Path, default=Path("data/mnist_sep64.pt"))
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--enc-epochs", type=int, default=15)
    parser.add_argument("--clf-epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = MNIST(root=str(args.mnist_dir), train=True, download=args.download)
    test_ds = MNIST(root=str(args.mnist_dir), train=False, download=args.download)

    train_x = train_ds.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    train_y = train_ds.targets.to(dtype=torch.long)
    test_x = test_ds.data.reshape(-1, 784).to(dtype=torch.float32) / 255.0
    test_y = test_ds.targets.to(dtype=torch.long)

    # 1. Train encoder to separate digit classes in 64D.
    enc = SepMNISTEncoder(out_dim=args.embed_dim, num_classes=10).to(device)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=256, shuffle=True)

    for _ in range(args.enc_epochs):
        enc.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            _, logits = enc(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()

    enc.eval()
    with torch.no_grad():
        train_z_list, test_z_list = [], []
        for bx in train_x.split(1024):
            z, _ = enc(bx.to(device))
            train_z_list.append(z.cpu())
        for bx in test_x.split(1024):
            z, _ = enc(bx.to(device))
            test_z_list.append(z.cpu())
        train_z = torch.cat(train_z_list, dim=0)
        test_z = torch.cat(test_z_list, dim=0)

    # Report exact cluster separation statistics.
    centers = torch.stack([train_z[train_y == c].mean(dim=0) for c in range(10)], dim=0)
    within_vars = [
        float(train_z[train_y == c].var(dim=0, unbiased=True).mean().item())
        for c in range(10)
    ]
    sigma_mode = float((sum(within_vars) / len(within_vars)) ** 0.5)
    overall_var_per_dim = train_z.var(dim=0, unbiased=True)
    cdist = torch.cdist(centers, centers)
    cdist.fill_diagonal_(float("inf"))
    min_sep = float(cdist.min().item())
    mean_sep = float(cdist[torch.triu(torch.ones(10, 10, dtype=torch.bool), diagonal=1)].mean().item())
    print(
        f"Separated 64D MNIST embedding: sigma_mode={sigma_mode:.3f}, "
        f"min center dist={min_sep:.2f} ({min_sep/sigma_mode:.1f}x), "
        f"mean center dist={mean_sep:.2f} ({mean_sep/sigma_mode:.1f}x)."
    )

    # Fit least-squares linear decoder for rough 28x28 visualization.
    z_mean = train_z.mean(dim=0)
    x_mean = train_x.mean(dim=0)
    zc = train_z - z_mean
    xc = train_x - x_mean
    decoder_w = torch.linalg.lstsq(zc, xc).solution.T.contiguous()  # [784, 64]
    decoder_b = (x_mean - z_mean @ decoder_w.T).contiguous()  # [784]

    # 2. Train frozen 64D MLP classifier for downstream evaluation.
    clf = PCADigitClassifier(in_dim=args.embed_dim, num_classes=10).to(device)
    copt = torch.optim.Adam(clf.parameters(), lr=1e-3)
    cloader = DataLoader(TensorDataset(train_z, train_y), batch_size=256, shuffle=True)
    for _ in range(args.clf_epochs):
        clf.train()
        for bz, by in cloader:
            bz, by = bz.to(device), by.to(device)
            copt.zero_grad()
            loss = loss_fn(clf(bz), by)
            loss.backward()
            copt.step()

    clf.eval()
    with torch.no_grad():
        preds = clf(test_z.to(device)).argmax(dim=1).cpu()
        test_acc = float((preds == test_y).to(torch.float32).mean().item())
    print(f"Trained 64D classifier: test accuracy = {100.0 * test_acc:.2f}%.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pca_dim": args.embed_dim,
        "pca_mean": decoder_b.cpu(),
        "pca_components": decoder_w.T.cpu(),
        "explained_var_ratio": 1.0,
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
