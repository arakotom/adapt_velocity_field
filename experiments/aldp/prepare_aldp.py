#!/usr/bin/env python3
"""Prepare the 30D Alanine Dipeptide (ALDP) Boltzmann molecular dataset (data/aldp_30d.pt).

Reads the public FU Berlin / mdshare heavy-atom MD trajectories:
  - alanine-dipeptide-3x250ns-heavy-atom-positions.npz
    (direct URL: http://ftp.imp.fu-berlin.de/pub/cmb-data/alanine-dipeptide-3x250ns-heavy-atom-positions.npz)
  - Optional verification file: alanine-dipeptide-3x250ns-backbone-dihedrals.npz
    (direct URL: http://ftp.imp.fu-berlin.de/pub/cmb-data/alanine-dipeptide-3x250ns-backbone-dihedrals.npz)

Heavy-atom ordering (10 heavy atoms, 0-based):
  0: ACE:CH3, 1: ACE:C, 2: ACE:O, 3: ALA:N, 4: ALA:CA,
  5: ALA:CB,  6: ALA:C, 7: ALA:O, 8: NME:N, 9: NME:C
Backbone dihedrals:
  phi = dihedral(1, 3, 4, 6)  [ACE:C - ALA:N - ALA:CA - ALA:C]
  psi = dihedral(3, 4, 6, 8)  [ALA:N - ALA:CA - ALA:C - NME:N]

Uses independent trajectories arr_0 + arr_1 for training and arr_2 for held-out test
(zero temporal leakage), aligns each frame to the central (ALA:N, ALA:CA, ALA:C)
backbone frame to remove rigid-body translation/rotation, and converts nm -> Angstrom.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

PHI_ATOMS = (1, 3, 4, 6)  # ACE:C, ALA:N, ALA:CA, ALA:C
PSI_ATOMS = (3, 4, 6, 8)  # ALA:N, ALA:CA, ALA:C, NME:N
# 6 identically-zero gauge-fixed entries after backbone alignment:
#   atom 3 (ALA:N) z (11), atom 4 (ALA:CA) xyz (12, 13, 14), atom 6 (ALA:C) yz (19, 20).
GAUGE_ZERO_INDICES = (11, 12, 13, 14, 19, 20)
ACTIVE_INDICES = tuple(i for i in range(30) if i not in GAUGE_ZERO_INDICES)  # 24 active DOFs
# 9 covalent bonds among the 10 heavy atoms of Alanine Dipeptide.
COVALENT_BONDS = (
    (0, 1),  # ACE:CH3 - ACE:C
    (1, 2),  # ACE:C   - ACE:O
    (1, 3),  # ACE:C   - ALA:N
    (3, 4),  # ALA:N   - ALA:CA
    (4, 5),  # ALA:CA  - ALA:CB
    (4, 6),  # ALA:CA  - ALA:C
    (6, 7),  # ALA:C   - ALA:O
    (6, 8),  # ALA:C   - NME:N
    (8, 9),  # NME:N   - NME:C
)
BASIN_NAMES = ("beta_C5", "alpha_R", "rare_phi_pos")


def compute_dihedral_np(coords: np.ndarray, atoms: tuple[int, int, int, int]) -> np.ndarray:
    """Compute signed IUPAC dihedral angles in ``[-pi, pi]`` for ``coords`` of shape ``[N, 10, 3]``."""
    p0 = coords[:, atoms[0], :]
    p1 = coords[:, atoms[1], :]
    p2 = coords[:, atoms[2], :]
    p3 = coords[:, atoms[3], :]

    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2

    b1_norm = np.linalg.norm(b1, axis=-1, keepdims=True)
    b1_unit = b1 / np.maximum(b1_norm, 1e-12)

    v = b0 - np.sum(b0 * b1_unit, axis=-1, keepdims=True) * b1_unit
    w = b2 - np.sum(b2 * b1_unit, axis=-1, keepdims=True) * b1_unit

    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1_unit, v) * w, axis=-1)
    # Standard IUPAC right-hand-rule sign convention matching MDTraj / PyEMMA.
    return np.arctan2(y, x)


def align_backbone_frame(coords: np.ndarray) -> np.ndarray:
    """Remove global translation and rotation using the central (ALA:N, ALA:CA, ALA:C) triad.

    Places ALA:CA (atom 4) at the origin, ALA:CA -> ALA:C (atom 6) along +x,
    and ALA:CA -> ALA:N (atom 3) in the +y half of the xy-plane.
    """
    centered = coords - coords[:, 4:5, :]  # [N, 10, 3]
    v_c = centered[:, 6, :]  # CA -> C
    v_n = centered[:, 3, :]  # CA -> N

    ex = v_c / np.maximum(np.linalg.norm(v_c, axis=-1, keepdims=True), 1e-12)
    proj = np.sum(v_n * ex, axis=-1, keepdims=True) * ex
    ey_raw = v_n - proj
    ey = ey_raw / np.maximum(np.linalg.norm(ey_raw, axis=-1, keepdims=True), 1e-12)
    ez = np.cross(ex, ey)

    # Rotation matrix R = [ex, ey, ez] applied per frame: x_aligned = x @ R.
    rot = np.stack([ex, ey, ez], axis=-1)  # [N, 3, 3]
    return np.einsum("naj,njk->nak", centered, rot).astype(np.float32)


def assign_ramachandran_basins(phi: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Assign each frame to one of 3 canonical physical metastable basins.

    0: beta / C5 / C7eq  (phi <= 0, psi > 0.8 or psi <= -1.8)
    1: alpha_R           (phi <= 0, -1.8 < psi <= 0.8)
    2: rare C7ax/alpha_L (phi > 0) — rare positive-phi metastable state (~1.5-3% mass)
    """
    labels = np.zeros(len(phi), dtype=np.int64)
    alpha_r = (phi <= 0.0) & (psi > -1.8) & (psi <= 0.8)
    rare_pos = phi > 0.0
    labels[alpha_r] = 1
    labels[rare_pos] = 2
    return labels


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build data/aldp_30d.pt from FU Berlin Alanine Dipeptide MD trajectories."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/aldp_raw"),
        help="Directory holding alanine-dipeptide-3x250ns-heavy-atom-positions.npz.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/aldp_24d.pt"),
        help="Output single-file PyTorch bundle (default: data/aldp_24d.pt).",
    )
    parser.add_argument(
        "--train-stride",
        type=int,
        default=5,
        help="Stride across arr_0 + arr_1 (500k frames / 5 = 100k train frames).",
    )
    parser.add_argument(
        "--test-stride",
        type=int,
        default=5,
        help="Stride across arr_2 (250k frames / 5 = 50k independent test frames).",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=10.0,
        help="Coordinate scale factor (default: 10.0 converts nanometers -> Angstroms).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pos_path = args.data_dir / "alanine-dipeptide-3x250ns-heavy-atom-positions.npz"
    dih_path = args.data_dir / "alanine-dipeptide-3x250ns-backbone-dihedrals.npz"

    if not pos_path.exists():
        raise FileNotFoundError(
            f"Heavy-atom trajectory file not found: {pos_path}\n"
            f"Download it from:\n"
            f"  http://ftp.imp.fu-berlin.de/pub/cmb-data/alanine-dipeptide-3x250ns-heavy-atom-positions.npz"
        )

    with np.load(pos_path) as fh:
        keys = sorted(fh.keys())
        if len(keys) < 3:
            raise ValueError(f"Expected 3 trajectory arrays in {pos_path}, found {keys}")
        trajs = [fh[k].astype(np.float32) for k in keys[:3]]

    print(f"Loaded {pos_path}: {[t.shape for t in trajs]}")

    # Optional cross-check of dihedral angle convention against ground-truth dihedrals .npz.
    if dih_path.exists():
        with np.load(dih_path) as dfh:
            gt_dih = dfh[sorted(dfh.keys())[0]][:2000]
        sample_coords = trajs[0][:2000].reshape(-1, 10, 3)
        phi_chk = compute_dihedral_np(sample_coords, PHI_ATOMS)
        psi_chk = compute_dihedral_np(sample_coords, PSI_ATOMS)
        err_phi = np.abs(np.arctan2(np.sin(phi_chk - gt_dih[:, 0]), np.cos(phi_chk - gt_dih[:, 0])))
        err_psi = np.abs(np.arctan2(np.sin(psi_chk - gt_dih[:, 1]), np.cos(psi_chk - gt_dih[:, 1])))
        max_err = float(max(err_phi.max(), err_psi.max()))
        print(f"Verified dihedral formula vs. {dih_path.name}: max angular error = {max_err:.3e} rad")
        if max_err > 1e-2:
            raise RuntimeError(f"Dihedral verification failed (max error {max_err:.3e} rad)!")

    # Independent trajectory split: arr_0 + arr_1 -> train, arr_2 -> held-out test.
    tr_raw = np.concatenate([trajs[0][:: args.train_stride], trajs[1][:: args.train_stride]], axis=0)
    te_raw = trajs[2][:: args.test_stride]

    tr_coords = align_backbone_frame(tr_raw.reshape(-1, 10, 3)) * float(args.scale)
    te_coords = align_backbone_frame(te_raw.reshape(-1, 10, 3)) * float(args.scale)

    tr_phi = compute_dihedral_np(tr_coords, PHI_ATOMS)
    tr_psi = compute_dihedral_np(tr_coords, PSI_ATOMS)
    te_phi = compute_dihedral_np(te_coords, PHI_ATOMS)
    te_psi = compute_dihedral_np(te_coords, PSI_ATOMS)

    tr_y = assign_ramachandran_basins(tr_phi, tr_psi)
    te_y = assign_ramachandran_basins(te_phi, te_psi)

    active_idx = np.array(ACTIVE_INDICES, dtype=np.int64)
    train_z = torch.from_numpy(tr_coords.reshape(-1, 30)[:, active_idx].copy()).to(dtype=torch.float32)
    test_z = torch.from_numpy(te_coords.reshape(-1, 30)[:, active_idx].copy()).to(dtype=torch.float32)
    train_y = torch.from_numpy(tr_y).to(dtype=torch.long)
    test_y = torch.from_numpy(te_y).to(dtype=torch.long)

    num_basins = len(BASIN_NAMES)
    tr_counts = [int((train_y == c).sum().item()) for c in range(num_basins)]
    te_counts = [int((test_y == c).sum().item()) for c in range(num_basins)]
    natural_weights = torch.tensor(tr_counts, dtype=torch.float32)
    natural_weights = natural_weights / natural_weights.sum()

    print("\nNatural Boltzmann metastable basin populations:")
    for c, name in enumerate(BASIN_NAMES):
        print(
            f"  [{c}] {name:14s}: train={tr_counts[c]:6d} ({100.0 * tr_counts[c] / len(train_y):5.2f}%), "
            f"test={te_counts[c]:5d} ({100.0 * te_counts[c] / len(test_y):5.2f}%)"
        )

    centers = torch.stack([train_z[train_y == c].mean(dim=0) for c in range(num_basins)], dim=0)
    within_vars = [
        float(train_z[train_y == c].var(dim=0, unbiased=True).mean().item())
        for c in range(num_basins)
    ]
    sigma_mode = float(math.sqrt(sum(within_vars) / len(within_vars)))
    overall_var_per_dim = train_z.var(dim=0, unbiased=True)

    # Reference mean covalent bond lengths (Angstroms).
    ref_bonds = []
    for a, b in COVALENT_BONDS:
        d = np.linalg.norm(tr_coords[:, a, :] - tr_coords[:, b, :], axis=-1)
        ref_bonds.append(float(d.mean()))
    ref_bond_lengths = torch.tensor(ref_bonds, dtype=torch.float32)

    # Pairwise geometry diagnostics.
    sub_idx = torch.randperm(train_z.shape[0])[:2048]
    pdist = torch.cdist(train_z[sub_idx], train_z[sub_idx], p=2)
    triu = pdist[torch.triu(torch.ones_like(pdist, dtype=torch.bool), diagonal=1)]
    cdist = torch.cdist(centers, centers, p=2)
    c_triu = cdist[torch.triu(torch.ones_like(cdist, dtype=torch.bool), diagonal=1)]
    print(
        f"\n24D gauge-fixed heavy-atom geometry (scale={args.scale} -> Angstroms):\n"
        f"  sigma_mode                = {sigma_mode:.4f} A\n"
        f"  min/max coord std         = {overall_var_per_dim.sqrt().min():.4f} / {overall_var_per_dim.sqrt().max():.4f} A\n"
        f"  pairwise dist q10/q50/q90 = "
        f"{triu.quantile(0.1):.3f} / {triu.median():.3f} / {triu.quantile(0.9):.3f} A\n"
        f"  basin centroid dists      = {[round(float(v), 3) for v in c_triu.tolist()]} A\n"
        f"  covalent bond means       = {[round(v, 3) for v in ref_bonds]} A"
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dim": len(ACTIVE_INDICES),
        "active_indices": ACTIVE_INDICES,
        "basin_names": list(BASIN_NAMES),
        "scale": float(args.scale),
        "phi_atoms": PHI_ATOMS,
        "psi_atoms": PSI_ATOMS,
        "covalent_bonds": COVALENT_BONDS,
        "ref_bond_lengths": ref_bond_lengths,
        "train_z": train_z,
        "train_y": train_y,
        "test_z": test_z,
        "test_y": test_y,
        "natural_weights": natural_weights,
        "class_centers": centers,
        "sigma_mode": sigma_mode,
        "overall_var_per_dim": overall_var_per_dim,
    }
    torch.save(payload, args.output)
    print(f"\nSaved single-file ALDP bundle to {args.output} ({args.output.stat().st_size / 1e6:.2f} MB).")


if __name__ == "__main__":
    main()
