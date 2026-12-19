#!/usr/bin/env python3
"""Prepare a single compact 512D FFHQ-ALAE dataset + frozen 6-class demographic classifier.

Reads ``latents.npy``, ``gender.npy``, and ``age.npy`` from ``--data-dir`` (default: ``ffhq_data``),
splits them into the standard 60,000 train / 10,000 test split across the 6 FFHQ demographic classes
(``male_children``, ``male_adult``, ``male_old``, ``female_children``, ``female_adult``, ``female_old``),
trains a frozen 512D MLP demographic classifier for Class KL / minority-mass evaluation, and writes
a single compact PyTorch bundle (default: ``data/ffhq_alae512.pt``).

Usage on Jean Zay:
    python experiments/ffhq_alae/prepare_ffhq_alae.py --data-dir ffhq_data --output data/ffhq_alae512.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments.ffhq_alae.data_ffhq import FFHQ_CLASSES, _class_mask


class LatentMLPClassifier(nn.Module):
    """Lightweight MLP demographic classifier operating in 512D FFHQ-ALAE latent space."""

    def __init__(self, in_dim: int = 512, num_classes: int = 6) -> None:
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


def _assign_labels(gender: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Map (gender, age) arrays to integer class IDs in ``0..len(FFHQ_CLASSES)-1`` (``-1`` if unmatched)."""
    labels = np.full(len(age.reshape(-1)), -1, dtype=np.int64)
    for cls_idx, cls_name in enumerate(FFHQ_CLASSES):
        mask = _class_mask(gender, age, cls_name)
        labels[mask] = cls_idx
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build data/ffhq_alae512.pt bundle with frozen 6-class demographic classifier."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ffhq_data"),
        help="Directory containing latents.npy, gender.npy, and age.npy (default: ffhq_data).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/ffhq_alae512.pt"),
        help="Output single-file PyTorch bundle (default: data/ffhq_alae512.pt).",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=60000,
        help="Number of leading samples assigned to the training split (default: 60000).",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        default=False,
        help="Z-score standardize latents per coordinate using training mean/std (default: False, raw ALAE space).",
    )
    parser.add_argument(
        "--clf-epochs",
        type=int,
        default=30,
        help="Training epochs for the frozen 6-class demographic classifier (default: 30).",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    latents_path = args.data_dir / "latents.npy"
    gender_path = args.data_dir / "gender.npy"
    age_path = args.data_dir / "age.npy"
    for p in (latents_path, gender_path, age_path):
        if not p.exists():
            raise FileNotFoundError(f"Required FFHQ-ALAE file not found: {p}")

    latents = np.load(latents_path).astype(np.float32)
    gender = np.load(gender_path)
    age = np.load(age_path)

    n_total, dim = latents.shape
    train_size = min(int(args.train_size), n_total)
    print(f"Loaded FFHQ-ALAE latents from {args.data_dir}: shape={latents.shape}, train_size={train_size}")

    tr_lat_raw, te_lat_raw = latents[:train_size], latents[train_size:]
    tr_y_raw = _assign_labels(gender[:train_size], age[:train_size])
    te_y_raw = _assign_labels(gender[train_size:], age[train_size:])

    tr_valid = tr_y_raw >= 0
    te_valid = te_y_raw >= 0
    n_tr_dropped = int((~tr_valid).sum())
    n_te_dropped = int((~te_valid).sum())
    if n_tr_dropped or n_te_dropped:
        print(f"Filtered unmatched samples: train dropped={n_tr_dropped}, test dropped={n_te_dropped}")

    train_z = torch.from_numpy(tr_lat_raw[tr_valid].copy())
    train_y = torch.from_numpy(tr_y_raw[tr_valid].copy())
    test_z = torch.from_numpy(te_lat_raw[te_valid].copy())
    test_y = torch.from_numpy(te_y_raw[te_valid].copy())

    mean = train_z.mean(dim=0)
    std = train_z.std(dim=0, unbiased=True).clamp_min(1e-6)
    if args.standardize:
        train_z = (train_z - mean) / std
        test_z = (test_z - mean) / std

    num_classes = len(FFHQ_CLASSES)
    print("\nPer-class sample counts:")
    tr_counts = []
    for c, cname in enumerate(FFHQ_CLASSES):
        n_tr_c = int((train_y == c).sum().item())
        n_te_c = int((test_y == c).sum().item())
        tr_counts.append(n_tr_c)
        print(f"  [{c}] {cname:16s}: train={n_tr_c:6d}, test={n_te_c:5d}")
        if n_tr_c < 2 or n_te_c < 2:
            raise RuntimeError(f"Class {cname!r} has too few samples (train={n_tr_c}, test={n_te_c}).")

    # Class centroids and within-class RMS per-coordinate std.
    centers = torch.stack([train_z[train_y == c].mean(dim=0) for c in range(num_classes)], dim=0)
    within_vars = [
        float(train_z[train_y == c].var(dim=0, unbiased=True).mean().item())
        for c in range(num_classes)
    ]
    sigma_mode = float((sum(within_vars) / len(within_vars)) ** 0.5)
    overall_var_per_dim = train_z.var(dim=0, unbiased=True)

    # Pairwise geometry diagnostics (for verifying kernel bandwidth coverage).
    sub_idx = torch.randperm(train_z.shape[0])[: min(2048, train_z.shape[0])]
    sub_z = train_z[sub_idx]
    pdist = torch.cdist(sub_z, sub_z, p=2)
    triu = pdist[torch.triu(torch.ones_like(pdist, dtype=torch.bool), diagonal=1)]
    cdist = torch.cdist(centers, centers, p=2)
    c_triu = cdist[torch.triu(torch.ones_like(cdist, dtype=torch.bool), diagonal=1)]
    print(
        f"\nLatent geometry (dim={dim}, standardize={args.standardize}):\n"
        f"  sigma_mode            = {sigma_mode:.4f}\n"
        f"  coord std min/med/max = {std.min():.4f} / {std.median():.4f} / {std.max():.4f}\n"
        f"  pairwise dist q10/q50/q90 = "
        f"{triu.quantile(0.1):.3f} / {triu.median():.3f} / {triu.quantile(0.9):.3f}\n"
        f"  centroid dist min/med/max = "
        f"{c_triu.min():.3f} / {c_triu.median():.3f} / {c_triu.max():.3f}"
    )

    # Train frozen 6-class demographic MLP classifier with class-balanced cross-entropy.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf = LatentMLPClassifier(in_dim=dim, num_classes=num_classes).to(device)
    inv_freq = torch.tensor([1.0 / max(c, 1) for c in tr_counts], dtype=torch.float32, device=device)
    class_loss_weights = inv_freq / inv_freq.mean()
    loss_fn = nn.CrossEntropyLoss(weight=class_loss_weights)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.clf_epochs)
    loader = DataLoader(TensorDataset(train_z, train_y), batch_size=256, shuffle=True)

    for _epoch in range(1, args.clf_epochs + 1):
        clf.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = loss_fn(clf(bx), by)
            loss.backward()
            opt.step()
        scheduler.step()

    clf.eval()
    with torch.no_grad():
        logits = clf(test_z.to(device))
        preds = logits.argmax(dim=1).cpu()
        test_acc = float((preds == test_y).to(torch.float32).mean().item())
        per_class_recall = {}
        for c, cname in enumerate(FFHQ_CLASSES):
            mask_c = test_y == c
            rec = float((preds[mask_c] == c).to(torch.float32).mean().item())
            per_class_recall[cname] = rec
    bal_acc = float(sum(per_class_recall.values()) / len(per_class_recall))
    print(
        f"\nTrained 512D demographic classifier: overall test acc = {100.0 * test_acc:.2f}%, "
        f"balanced acc = {100.0 * bal_acc:.2f}%."
    )
    for cname, rec in per_class_recall.items():
        print(f"  recall[{cname:16s}] = {100.0 * rec:.2f}%")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dim": dim,
        "class_names": list(FFHQ_CLASSES),
        "standardize": bool(args.standardize),
        "mean": mean.cpu(),
        "std": std.cpu(),
        "train_z": train_z.cpu(),
        "train_y": train_y.cpu(),
        "test_z": test_z.cpu(),
        "test_y": test_y.cpu(),
        "class_centers": centers.cpu(),
        "sigma_mode": sigma_mode,
        "overall_var_per_dim": overall_var_per_dim.cpu(),
        "clf_state_dict": {k: v.cpu() for k, v in clf.state_dict().items()},
        "clf_test_acc": test_acc,
        "clf_balanced_acc": bal_acc,
        "clf_per_class_recall": per_class_recall,
    }
    torch.save(payload, args.output)
    print(f"\nSaved single-file FFHQ-ALAE bundle to {args.output} ({args.output.stat().st_size / 1e6:.2f} MB).")


if __name__ == "__main__":
    main()
