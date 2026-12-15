#!/usr/bin/env python3
"""Decomposed 64D evaluation for Exp D & E (zero retraining; reads samples_pct100.npy).

Prevents finite-sample high-D W2 gaming via variance shrinkage by reporting separately:
  1. W2_2D (multi-heldout, K=5) and Gap to 2D Stratified Oracle on the 2 structured dims (x_1, x_2).
  2. Noise-block variance ratio: mean per-dim variance in dims 2..63 divided by sigma_extra^2 (target = 1.0).
  3. Noise-block Bures-Wasserstein distance to N(0, sigma_extra^2 I_62) (target = 0.0; cannot be gamed by shrinkage).
  4. 2D allocation (Mode KL, |Sat - 0.30|) and 2D shape (Within 3sigma, Var Ratio).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.diagnostics import compute_mode_metrics, compute_w2
from src.distributions import GaussianMixtureDistribution, build_distribution
from src.method_names import CORE_METHODS, short_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 64D experiments (D, E) with 2D signal W2 + 62D noise-block Bures/variance."
    )
    parser.add_argument("--exp", type=str, required=True, choices=["D", "E"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--methods", nargs="+", default=list(CORE_METHODS))
    parser.add_argument("--num-heldout", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def _exact_mode_counts(weights: torch.Tensor, n: int) -> list[int]:
    raw = [float(w) * n for w in weights.tolist()]
    floors = [int(math.floor(x)) for x in raw]
    rem = n - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - floors[i], reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return floors


def _sample_stratified_2d(
    dist: GaussianMixtureDistribution,
    num_samples: int,
    generator: torch.Generator,
) -> torch.Tensor:
    counts = _exact_mode_counts(dist.weights, num_samples)
    mode_ids = torch.cat(
        [torch.full((c,), k, dtype=torch.long) for k, c in enumerate(counts)]
    )
    centers_2d = dist.centers[mode_ids, :2]
    noise_2d = torch.randn((num_samples, 2), generator=generator, dtype=torch.float32)
    return centers_2d + noise_2d * dist.sigma_mode


def noise_block_metrics(samples: np.ndarray, sigma_extra: float) -> tuple[float, float]:
    """Compute (noise_var_ratio, bures_wasserstein_62d) on coordinates ``2..d-1``."""
    z = samples[:, 2:].astype(np.float64)
    d_noise = z.shape[1]
    mu = z.mean(axis=0)
    centered = z - mu
    cov = (centered.T @ centered) / float(max(z.shape[0] - 1, 1))

    # Mean per-coordinate variance divided by true sigma_extra^2 (target = 1.0).
    mean_var = float(np.diag(cov).mean())
    var_ratio = mean_var / (sigma_extra * sigma_extra)

    # Exact Gaussian Bures-Wasserstein distance to N(0, sigma_extra^2 I):
    #   BW^2 = ||mu||^2 + sum_i (sqrt(lambda_i) - sigma_extra)^2
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals, 0.0, None)
    bw_sq = float(np.dot(mu, mu) + np.sum((np.sqrt(eigvals) - sigma_extra) ** 2))
    return var_ratio, math.sqrt(max(bw_sq, 0.0))


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray([v for v in vals if math.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return math.nan, math.nan
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def _fmt(m: float, s: float, fmt: str = ".4f") -> str:
    if not math.isfinite(m):
        return "—"
    return f"{m:{fmt}} ± {s:{fmt}}"


def main() -> None:
    args = parse_args()
    cfg_path = args.config or Path("configs") / f"exp_{args.exp.lower()}.json"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = json.load(fh)

    dist = build_distribution(cfg["distribution"])
    if dist.dim <= 2 or dist.extra_dim_std is None:
        raise ValueError(f"Experiment {args.exp} is not a high-D embedded experiment.")
    sigma_extra = float(dist.extra_dim_std)
    eval_samples = int(cfg["training"]["eval_samples"])

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    heldouts_2d = [
        dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32)[:, :2]
        for _ in range(args.num_heldout)
    ]

    # 2D Stratified Oracle across the same K fresh heldouts (5 draws per heldout).
    oracle_2d_per_h = [
        float(
            np.mean(
                [
                    compute_w2(_sample_stratified_2d(dist, eval_samples, rng), h)
                    for _ in range(5)
                ]
            )
        )
        for h in heldouts_2d
    ]
    oracle_2d_m, oracle_2d_s = _mean_std(oracle_2d_per_h)

    # Also compute true-sample finite-N Bures-Wasserstein reference on 62D noise block.
    true_noise_vr: list[float] = []
    true_noise_bw: list[float] = []
    for _ in range(10):
        y_true = dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32).numpy()
        vr, bw = noise_block_metrics(y_true, sigma_extra)
        true_noise_vr.append(vr)
        true_noise_bw.append(bw)
    tn_vr_m, tn_vr_s = _mean_std(true_noise_vr)
    tn_bw_m, tn_bw_s = _mean_std(true_noise_bw)

    exp_dir = args.output_dir / args.exp
    records: list[dict[str, Any]] = []

    for method in args.methods:
        mdir = exp_dir / method
        if not mdir.exists():
            continue
        seed_dirs = sorted(
            p
            for p in mdir.iterdir()
            if p.is_dir()
            and p.name.startswith("seed")
            and (p / "samples_pct100.npy").exists()
            and (p / "checkpoint_final.pt").exists()
        )
        if not seed_dirs:
            continue

        w2_2d_seeds: list[float] = []
        nvr_seeds: list[float] = []
        nbw_seeds: list[float] = []
        kl_seeds: list[float] = []
        sat_err_seeds: list[float] = []
        w3_seeds: list[float] = []
        vr2d_seeds: list[float] = []

        for sdir in seed_dirs:
            arr = np.load(sdir / "samples_pct100.npy")
            q_t = torch.from_numpy(arr).to(dtype=torch.float32)
            q_2d = q_t[:, :2]

            w2_2d_seeds.append(float(np.mean([compute_w2(q_2d, h) for h in heldouts_2d])))
            nvr, nbw = noise_block_metrics(arr, sigma_extra)
            nvr_seeds.append(nvr)
            nbw_seeds.append(nbw)

            mm = compute_mode_metrics(q_t, dist)
            kl_seeds.append(mm["mode_kl"])
            if math.isfinite(mm["satellite_mass"]):
                sat_err_seeds.append(abs(mm["satellite_mass"] - 0.30))
            w3_seeds.append(mm["within_3sigma_frac"])
            vr2d_seeds.append(mm["variance_ratio"])

        w2_m, w2_s = _mean_std(w2_2d_seeds)
        nvr_m, nvr_s = _mean_std(nvr_seeds)
        nbw_m, nbw_s = _mean_std(nbw_seeds)
        kl_m, kl_s = _mean_std(kl_seeds)
        se_m, se_s = _mean_std(sat_err_seeds)
        w3_m, w3_s = _mean_std(w3_seeds)
        vr2d_m, vr2d_s = _mean_std(vr2d_seeds)

        records.append(
            {
                "method": method,
                "short_name": short_name(method),
                "n_seeds": len(seed_dirs),
                "gap_2d": w2_m - oracle_2d_m,
                "w2_2d_mean": w2_m,
                "w2_2d_std": w2_s,
                "noise_var_ratio_mean": nvr_m,
                "noise_var_ratio_std": nvr_s,
                "noise_bw_mean": nbw_m,
                "noise_bw_std": nbw_s,
                "mode_kl_mean": kl_m,
                "mode_kl_std": kl_s,
                "sat_err_mean": se_m,
                "sat_err_std": se_s,
                "within_3sigma_mean": w3_m,
                "within_3sigma_std": w3_s,
                "var_ratio_2d_mean": vr2d_m,
                "var_ratio_2d_std": vr2d_s,
            }
        )

    records.sort(key=lambda r: r["w2_2d_mean"])

    has_sat = dist.has_satellite
    headers = [
        "Method",
        "Seeds",
        "Gap 2D",
        "W2 (2D Signal)",
        "Noise Var Ratio",
        "Noise Bures-W2",
        "Mode KL",
    ]
    if has_sat:
        headers.append("|Sat - 0.30|")
    headers.extend(["Within 3σ", "Var Ratio (2D)"])

    plain_rows: list[list[str]] = []
    md_rows: list[list[str]] = []
    for r in records:
        cells = [
            str(r["n_seeds"]),
            f"{r['gap_2d']:+.4f}",
            _fmt(r["w2_2d_mean"], r["w2_2d_std"]),
            _fmt(r["noise_var_ratio_mean"], r["noise_var_ratio_std"], ".3f"),
            _fmt(r["noise_bw_mean"], r["noise_bw_std"]),
            _fmt(r["mode_kl_mean"], r["mode_kl_std"]),
        ]
        if has_sat:
            cells.append(_fmt(r["sat_err_mean"], r["sat_err_std"]))
        cells.extend(
            [
                _fmt(r["within_3sigma_mean"], r["within_3sigma_std"]),
                _fmt(r["var_ratio_2d_mean"], r["var_ratio_2d_std"]),
            ]
        )
        plain_rows.append([r["short_name"], *cells])
        md_rows.append([f"`{r['short_name']}`", *cells])

    widths = [len(h) for h in headers]
    for row in plain_rows:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))

    def _fmt_row(row: list[str]) -> str:
        return " | ".join(
            [row[0].ljust(widths[0])]
            + [row[i].rjust(widths[i]) for i in range(1, len(row))]
        )

    sep = "-+-".join("-" * w for w in widths)
    print(f"\nExperiment {args.exp} — Decomposed 64D Evaluation (sigma_extra = {sigma_extra})")
    print(f"  2D Stratified Oracle (K={args.num_heldout}) : {oracle_2d_m:.4f} ± {oracle_2d_s:.4f}")
    print(
        f"  True-sample 62D noise ref   : Var Ratio = {tn_vr_m:.3f} ± {tn_vr_s:.3f}, "
        f"Bures-W2 = {tn_bw_m:.4f} ± {tn_bw_s:.4f}"
    )
    print("=" * len(sep))
    print(_fmt_row(headers))
    print(sep)
    for row in plain_rows:
        print(_fmt_row(row))
    print("=" * len(sep))

    md_lines = [
        f"# Experiment {args.exp} — Decomposed 64D Evaluation (sigma_extra = {sigma_extra})",
        "",
        f"- 2D Stratified Oracle (K={args.num_heldout}): `{oracle_2d_m:.4f} ± {oracle_2d_s:.4f}`",
        f"- True-sample 62D noise ref: `Var Ratio = {tn_vr_m:.3f} ± {tn_vr_s:.3f}`, `Bures-W2 = {tn_bw_m:.4f} ± {tn_bw_s:.4f}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in md_rows:
        md_lines.append("| " + " | ".join(row) + " |")

    md_path = exp_dir / "highd_decomposed.md"
    csv_path = exp_dir / "highd_decomposed.csv"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved to: {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
