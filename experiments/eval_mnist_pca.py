#!/usr/bin/env python3
"""Evaluate 64D MNIST PCA experiments (Exp H balanced, Exp I imbalanced) with un-gameable 64D metrics.

Metrics (evaluated against held-out MNIST test split):
  - PCA-FID (64D Bures-Wasserstein distance): exact Gaussian W2 in 64D PCA space (strictly penalizes shrinkage)
  - SWD-4096: 64D Sliced Wasserstein-2 over 4096 fixed directions
  - 64D Var Ratio: mean per-PC variance ratio (target 1.000; catches variance collapse)
  - Class KL: KL divergence of frozen-classifier digit distribution vs. target class weights
  - Minority Mass (Exp I): fraction of generated samples in minority classes {8, 9} (target 0.100)
  - Reconstructed 28x28 digit sample grids saved to outputs/<EXP>/mnist_grid_comparison.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.distributions import EmpiricalPCADistribution, build_distribution
from src.method_names import CORE_METHODS, short_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 64D MNIST PCA experiments (Exp H / Exp I)."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["H"],
        choices=["H", "I"],
        help="MNIST PCA experiments to evaluate (default: H).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(CORE_METHODS),
        help="Method keys to include (default: CORE_METHODS).",
    )
    parser.add_argument("--num-projections", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def _mean_std(vals: list[float]) -> tuple[float, float]:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return math.nan, math.nan
    mean = statistics.fmean(finite)
    std = statistics.stdev(finite) if len(finite) > 1 else 0.0
    return mean, std


def _fmt_ms(m: float, s: float, fmt: str = ".4f") -> str:
    if not math.isfinite(m):
        return "—"
    return f"{m:{fmt}} ± {s:{fmt}}"


def _sqrtm_psd(mat: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
    evals = np.clip(evals, 0.0, None)
    return (evecs * np.sqrt(evals)[None, :]) @ evecs.T


def _bures_w2(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Gaussian Bures-Wasserstein distance (PCA-FID) between samples x and y."""
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    mu_x = x64.mean(axis=0)
    mu_y = y64.mean(axis=0)
    cov_x = np.cov(x64, rowvar=False)
    cov_y = np.cov(y64, rowvar=False)
    sqrt_y = _sqrtm_psd(cov_y)
    mid = _sqrtm_psd(sqrt_y @ cov_x @ sqrt_y)
    diff_mu = float(np.sum((mu_x - mu_y) ** 2))
    bw_sq = diff_mu + float(np.trace(cov_x) + np.trace(cov_y) - 2.0 * np.trace(mid))
    return math.sqrt(max(0.0, bw_sq))


def _swd_w2(x: np.ndarray, y: np.ndarray, dirs: np.ndarray) -> float:
    """Exact Sliced Wasserstein-2 over fixed unit directions ``dirs`` [L, D]."""
    px = np.sort(x.astype(np.float64) @ dirs.T, axis=0)
    py = np.sort(y.astype(np.float64) @ dirs.T, axis=0)
    if px.shape[0] != py.shape[0]:
        # Interpolate quantiles to match sample counts.
        q_grid = np.linspace(0.0, 1.0, px.shape[0])
        y_grid = np.linspace(0.0, 1.0, py.shape[0])
        py = np.vstack([np.interp(q_grid, y_grid, py[:, l]) for l in range(dirs.shape[0])]).T
    return float(np.sqrt(np.mean((px - py) ** 2)))


def _var_ratio_64d(x: np.ndarray, ref_var: np.ndarray) -> float:
    gen_var = np.var(x.astype(np.float64), axis=0, ddof=1)
    return float(np.mean(gen_var / np.maximum(ref_var, 1e-12)))


def _render_aligned_table(
    title: str,
    info_lines: list[str],
    headers: list[str],
    rows: list[list[str]],
) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt(r: list[str]) -> str:
        return " | ".join(
            f"{c:<{widths[i]}}" if i == 0 else f"{c:>{widths[i]}}"
            for i, c in enumerate(r)
        )

    sep = "-+-".join("-" * w for w in widths)
    out = [f"\n{title}"]
    for info in info_lines:
        out.append(f"  {info}")
    out.extend(["=" * len(sep), _fmt(headers), sep])
    for row in rows:
        out.append(_fmt(row))
    out.append("=" * len(sep))
    return "\n".join(out)


def evaluate_mnist_exp(exp: str, args: argparse.Namespace) -> None:
    exp_dir = args.output_dir / exp
    if not exp_dir.exists():
        print(f"[Skip] Output directory not found: {exp_dir}", flush=True)
        return

    cfg_path = _REPO_ROOT / "configs" / f"exp_{exp.lower()}.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    dist = build_distribution(cfg["distribution"])
    assert isinstance(dist, EmpiricalPCADistribution)

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    ref_test = dist.sample_eval(4096, generator=rng, device="cpu", dtype=torch.float32).numpy()
    ref_var = np.var(ref_test.astype(np.float64), axis=0, ddof=1)

    # Fixed random unit directions for SWD-4096.
    np_rng = np.random.default_rng(args.seed)
    dirs = np_rng.standard_normal((args.num_projections, dist.dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # True test-vs-test reference floor (5 independent 2048-sample test draws vs. ref_test).
    ref_fids, ref_swds, ref_vrs = [], [], []
    for _ in range(5):
        t_draw = dist.sample_eval(2048, generator=rng, device="cpu", dtype=torch.float32).numpy()
        ref_fids.append(_bures_w2(t_draw, ref_test))
        ref_swds.append(_swd_w2(t_draw, ref_test, dirs))
        ref_vrs.append(_var_ratio_64d(t_draw, ref_var))
    rf_m, rf_s = _mean_std(ref_fids)
    rs_m, rs_s = _mean_std(ref_swds)
    rv_m, rv_s = _mean_std(ref_vrs)

    has_min = dist.has_satellite
    target_min_mass = (
        float(sum(dist.weights[i].item() for i in dist.satellite_indices)) if has_min else math.nan
    )

    records: list[dict[str, Any]] = []
    sample_panels: list[tuple[str, np.ndarray]] = [("True Test", ref_test[:16])]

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

        print(f"[Exp {exp}] Evaluating {short_name(method)} ({len(seed_dirs)} seeds)...", flush=True)
        fid_s, swd_s, vr_s, kl_s, min_s, min_err_s, wc_s = [], [], [], [], [], [], []
        first_arr: np.ndarray | None = None

        for sdir in seed_dirs:
            arr = np.load(sdir / "samples_pct100.npy")
            if first_arr is None:
                first_arr = arr[:16]
            fid_s.append(_bures_w2(arr, ref_test))
            swd_s.append(_swd_w2(arr, ref_test, dirs))
            vr_s.append(_var_ratio_64d(arr, ref_var))

            q_t = torch.from_numpy(arr).to(dtype=torch.float32)
            pred_ids, _ = dist.nearest_mode(q_t)
            counts = torch.bincount(pred_ids, minlength=dist.num_modes).to(dtype=torch.float64)
            p_hat = counts / float(q_t.shape[0])
            p_true = dist.weights.to(dtype=torch.float64)
            nz = p_hat > 0
            kl_s.append(float((p_hat[nz] * torch.log(p_hat[nz] / p_true[nz])).sum().item()))

            if has_min:
                m_mass = float(sum(p_hat[i].item() for i in dist.satellite_indices))
                min_s.append(m_mass)
                min_err_s.append(abs(m_mass - target_min_mass))

            train_csv = sdir / "train_log.csv"
            if train_csv.exists():
                with train_csv.open("r", encoding="utf-8") as fh:
                    trows = list(csv.DictReader(fh))
                if trows:
                    try:
                        wc_s.append(float(trows[-1].get("wall_clock_sec", "nan")))
                    except ValueError:
                        pass

        if first_arr is not None:
            sample_panels.append((short_name(method), first_arr))

        fid_m, fid_sd = _mean_std(fid_s)
        swd_m, swd_sd = _mean_std(swd_s)
        vr_m, vr_sd = _mean_std(vr_s)
        kl_m, kl_sd = _mean_std(kl_s)
        mm_m, mm_sd = _mean_std(min_s)
        me_m, me_sd = _mean_std(min_err_s)
        wc_m, wc_sd = _mean_std(wc_s)

        records.append(
            {
                "method": method,
                "short_name": short_name(method),
                "n_seeds": len(seed_dirs),
                "pca_fid_mean": fid_m,
                "pca_fid_std": fid_sd,
                "swd_mean": swd_m,
                "swd_std": swd_sd,
                "var_ratio_mean": vr_m,
                "var_ratio_std": vr_sd,
                "class_kl_mean": kl_m,
                "class_kl_std": kl_sd,
                "min_mass_mean": mm_m,
                "min_mass_std": mm_sd,
                "min_err_mean": me_m,
                "min_err_std": me_sd,
                "wall_clock_mean": wc_m,
                "wall_clock_std": wc_sd,
            }
        )

    if not records:
        print(f"[Exp {exp}] No completed runs found.", flush=True)
        return

    records.sort(key=lambda r: r["pca_fid_mean"])

    headers = ["Method", "Seeds", "PCA-FID (64D)", "SWD-4096", "64D Var Ratio", "Class KL"]
    if has_min:
        headers.extend([f"|Min - {target_min_mass:.2f}|", "Min Mass"])
    headers.append("Time (s)")

    plain_rows, md_rows = [], []
    for r in records:
        cells = [
            str(r["n_seeds"]),
            _fmt_ms(r["pca_fid_mean"], r["pca_fid_std"]),
            _fmt_ms(r["swd_mean"], r["swd_std"]),
            _fmt_ms(r["var_ratio_mean"], r["var_ratio_std"], ".3f"),
            _fmt_ms(r["class_kl_mean"], r["class_kl_std"]),
        ]
        if has_min:
            cells.append(_fmt_ms(r["min_err_mean"], r["min_err_std"]))
            cells.append(_fmt_ms(r["min_mass_mean"], r["min_mass_std"]))
        cells.append(_fmt_ms(r["wall_clock_mean"], r["wall_clock_std"], ".1f"))
        plain_rows.append([r["short_name"], *cells])
        md_rows.append([f"`{r['short_name']}`", *cells])

    kind = "Imbalanced (90/10)" if has_min else "Balanced"
    title = f"Experiment {exp} — 64D MNIST PCA ({kind})"
    info_lines = [
        f"True Test Ref : PCA-FID = {rf_m:.4f} ± {rf_s:.4f}, SWD-4096 = {rs_m:.4f} ± {rs_s:.4f}, 64D Var Ratio = {rv_m:.3f} ± {rv_s:.3f}",
    ]
    print(_render_aligned_table(title, info_lines, headers, plain_rows), flush=True)

    md_lines = [f"## {title}", "", f"- {info_lines[0]}", ""]
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in md_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_path = exp_dir / "results_table.md"
    csv_path = exp_dir / "results_table.csv"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved: {md_path} and {csv_path}", flush=True)

    # Save 4x4 reconstructed 28x28 digit grids for visual inspection.
    if not args.no_plots and sample_panels:
        n_panels = len(sample_panels)
        ncols = min(4, n_panels)
        nrows = math.ceil(n_panels / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.4 * nrows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (label, z_arr) in zip(axes_flat, sample_panels):
            imgs = dist.decode_images(torch.from_numpy(z_arr)).numpy()  # [16, 28, 28]
            canvas = np.zeros((4 * 28, 4 * 28), dtype=np.float32)
            for idx in range(min(16, imgs.shape[0])):
                rr, cc = divmod(idx, 4)
                canvas[rr * 28 : (rr + 1) * 28, cc * 28 : (cc + 1) * 28] = imgs[idx]
            ax.imshow(canvas, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(label, fontsize=10)
            ax.axis("off")
        for ax in axes_flat[n_panels:]:
            ax.axis("off")
        fig.suptitle(f"Experiment {exp} — 64D MNIST PCA Reconstructed Digits ({kind})")
        fig.tight_layout()
        grid_path = exp_dir / "mnist_grid_comparison.png"
        fig.savefig(grid_path, dpi=180)
        plt.close(fig)
        print(f"Saved reconstructed digit grid to: {grid_path}", flush=True)


def main() -> None:
    args = parse_args()
    for exp in args.exps:
        evaluate_mnist_exp(exp, args)


if __name__ == "__main__":
    main()
