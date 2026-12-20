#!/usr/bin/env python3
"""Evaluate 24D Alanine Dipeptide (ALDP) Boltzmann molecular sampling (Experiment M).

Metrics (evaluated against the independent held-out MD test trajectory arr_2):
  - Rama Torus-W2: exact 2D Wasserstein-2 on the periodic Ramachandran torus (phi, psi) in rad
  - Rama JSD: Jensen-Shannon divergence of 36x36 binned (phi, psi) histograms vs. full test MD
  - 24D Bures-W2: exact full-dimensional Gaussian Bures-Wasserstein distance (catches shrinkage)
  - SWD-4096: 24D Sliced Wasserstein-2 over 4096 fixed directions
  - 24D Var Ratio: mean per-coordinate variance ratio (target 1.000)
  - Basin KL: KL divergence across the 3 physical metastable basins (beta/C5, alpha_R, rare phi>0)
  - Rare Mass P(phi > 0) & |Rare - p_true|: recovery of the rare C7ax / alpha_L metastable state
  - Bond MAE (A): mean absolute covalent bond-length error across all 9 heavy-atom bonds
  - Ramachandran comparison scatter figure saved to outputs/M/ramachandran_comparison.png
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
import ot
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.distributions import AlanineDipeptideDistribution, build_distribution
from src.method_names import CORE_METHODS, short_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 24D Alanine Dipeptide Boltzmann experiments (Exp M)."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["M"],
        choices=["M"],
        help="ALDP experiments to evaluate (default: M).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[*CORE_METHODS, "sinkhorn_eps1.0_30", "sinkhorn_eps0.25"],
        help="Method keys to include.",
    )
    parser.add_argument("--num-projections", type=int, default=4096)
    parser.add_argument("--torus-n", type=int, default=2048)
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
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    mu_x, mu_y = x64.mean(axis=0), y64.mean(axis=0)
    cov_x = np.cov(x64, rowvar=False)
    cov_y = np.cov(y64, rowvar=False)
    sqrt_y = _sqrtm_psd(cov_y)
    mid = _sqrtm_psd(sqrt_y @ cov_x @ sqrt_y)
    diff_mu = float(np.sum((mu_x - mu_y) ** 2))
    fd = max(0.0, diff_mu + float(np.trace(cov_x) + np.trace(cov_y) - 2.0 * np.trace(mid)))
    return math.sqrt(fd)


def _swd_w2(x: np.ndarray, y: np.ndarray, dirs: np.ndarray) -> float:
    d_t = dirs.astype(np.float32, copy=False).T
    px = np.sort(x.astype(np.float32, copy=False) @ d_t, axis=0)
    py = np.sort(y.astype(np.float32, copy=False) @ d_t, axis=0)
    if px.shape[0] != py.shape[0]:
        idx = np.linspace(0, py.shape[0] - 1, px.shape[0]).round().astype(np.int64)
        py = py[idx]
    return float(np.sqrt(np.mean((px - py) ** 2)))


def _var_ratio_nd(x: np.ndarray, ref_var: np.ndarray) -> float:
    gen_var = np.var(x.astype(np.float64), axis=0, ddof=1)
    return float(np.mean(gen_var / np.maximum(ref_var, 1e-12)))


def _torus_w2(phi_q: np.ndarray, psi_q: np.ndarray, phi_p: np.ndarray, psi_p: np.ndarray) -> float:
    """Exact 2D Wasserstein-2 distance on the periodic Ramachandran torus [-pi, pi]^2."""
    dphi = ((phi_q[:, None] - phi_p[None, :] + math.pi) % (2.0 * math.pi)) - math.pi
    dpsi = ((psi_q[:, None] - psi_p[None, :] + math.pi) % (2.0 * math.pi)) - math.pi
    cost = (dphi * dphi + dpsi * dpsi).astype(np.float64, copy=False)
    a = np.full(len(phi_q), 1.0 / len(phi_q), dtype=np.float64)
    b = np.full(len(phi_p), 1.0 / len(phi_p), dtype=np.float64)
    w2_sq = float(ot.emd2(a, b, cost, numItermax=1_000_000))
    return math.sqrt(max(0.0, w2_sq))


def _rama_jsd(phi_q: np.ndarray, psi_q: np.ndarray, ref_hist: np.ndarray, bins: int = 36) -> float:
    """Jensen-Shannon divergence between binned 2D (phi, psi) histograms (natural log)."""
    hq, _, _ = np.histogram2d(
        phi_q, psi_q, bins=bins, range=[[-math.pi, math.pi], [-math.pi, math.pi]]
    )
    pq = hq.ravel().astype(np.float64)
    pq = pq / max(pq.sum(), 1.0)
    pp = ref_hist
    m = 0.5 * (pq + pp)
    mask_q = pq > 0
    mask_p = pp > 0
    kl_qm = float(np.sum(pq[mask_q] * np.log(pq[mask_q] / m[mask_q])))
    kl_pm = float(np.sum(pp[mask_p] * np.log(pp[mask_p] / m[mask_p])))
    return 0.5 * (kl_qm + kl_pm)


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


def evaluate_aldp_exp(exp: str, args: argparse.Namespace) -> None:
    exp_dir = args.output_dir / exp
    if not exp_dir.exists():
        print(f"[Skip] Output directory not found: {exp_dir}", flush=True)
        return

    cfg_path = _REPO_ROOT / "configs" / f"exp_{exp.lower()}.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    dist = build_distribution(cfg["distribution"])
    assert isinstance(dist, AlanineDipeptideDistribution)

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    ref_test_t = dist.sample_eval(8192, generator=rng, device="cpu", dtype=torch.float32)
    ref_test = ref_test_t.numpy()
    ref_var = np.var(ref_test.astype(np.float64), axis=0, ddof=1)

    # Full held-out test trajectory dihedrals for exact Ramachandran histogram reference.
    full_test_phi_t, full_test_psi_t = dist.compute_dihedrals(dist.test_z)
    full_test_phi = full_test_phi_t.numpy()
    full_test_psi = full_test_psi_t.numpy()
    ref_h, _, _ = np.histogram2d(
        full_test_phi, full_test_psi, bins=36, range=[[-math.pi, math.pi], [-math.pi, math.pi]]
    )
    ref_hist = ref_h.ravel().astype(np.float64)
    ref_hist = ref_hist / max(ref_hist.sum(), 1.0)

    # Torus W2 reference subset (matched size torus_n).
    ref_phi_t, ref_psi_t = dist.compute_dihedrals(ref_test_t[: args.torus_n])
    ref_phi_sub = ref_phi_t.numpy()
    ref_psi_sub = ref_psi_t.numpy()

    # Exact test-trajectory target rare-state mass P(phi > 0).
    true_rare_mass = float((full_test_phi > 0.0).mean())
    true_bond_mae = dist.compute_bond_mae(ref_test_t[:4096])

    # Fixed random unit directions for SWD-4096.
    np_rng = np.random.default_rng(args.seed)
    dirs = np_rng.standard_normal((args.num_projections, dist.dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # True test-vs-test reference floor (5 independent 4096-sample test draws).
    ref_tw2, ref_jsd, ref_bw2, ref_swd, ref_vr = [], [], [], [], []
    for _ in range(5):
        t_draw_t = dist.sample_eval(4096, generator=rng, device="cpu", dtype=torch.float32)
        t_draw = t_draw_t.numpy()
        p_t, s_t = dist.compute_dihedrals(t_draw_t)
        p_np, s_np = p_t.numpy(), s_t.numpy()
        ref_tw2.append(_torus_w2(p_np[: args.torus_n], s_np[: args.torus_n], ref_phi_sub, ref_psi_sub))
        ref_jsd.append(_rama_jsd(p_np, s_np, ref_hist))
        ref_bw2.append(_bures_w2(t_draw, ref_test))
        ref_swd.append(_swd_w2(t_draw, ref_test, dirs))
        ref_vr.append(_var_ratio_nd(t_draw, ref_var))
    rt_m, rt_s = _mean_std(ref_tw2)
    rj_m, rj_s = _mean_std(ref_jsd)
    rb_m, rb_s = _mean_std(ref_bw2)
    rs_m, rs_s = _mean_std(ref_swd)
    rv_m, rv_s = _mean_std(ref_vr)

    records: list[dict[str, Any]] = []
    rama_panels: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("True MD Test", full_test_phi[:4096], full_test_psi[:4096])
    ]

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

        sname = short_name(method)
        print(f"[Exp {exp}] Evaluating {sname} ({len(seed_dirs)} seeds)...", flush=True)
        tw2_s, jsd_s, bw2_s, swd_s, vr_s, kl_s, rare_s, rare_err_s, bond_s, wc_s = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        first_rama: tuple[np.ndarray, np.ndarray] | None = None

        for sdir in seed_dirs:
            arr = np.load(sdir / "samples_pct100.npy")
            q_t = torch.from_numpy(arr).to(dtype=torch.float32)
            phi_t, psi_t = dist.compute_dihedrals(q_t)
            phi_np, psi_np = phi_t.numpy(), psi_t.numpy()
            if first_rama is None:
                first_rama = (phi_np[:4096], psi_np[:4096])

            n_t = min(args.torus_n, len(phi_np))
            tw2_s.append(_torus_w2(phi_np[:n_t], psi_np[:n_t], ref_phi_sub[:n_t], ref_psi_sub[:n_t]))
            jsd_s.append(_rama_jsd(phi_np, psi_np, ref_hist))
            bw2_s.append(_bures_w2(arr, ref_test))
            swd_s.append(_swd_w2(arr, ref_test, dirs))
            vr_s.append(_var_ratio_nd(arr, ref_var))
            bond_s.append(dist.compute_bond_mae(q_t))

            pred_ids, _ = dist.nearest_mode(q_t)
            counts = torch.bincount(pred_ids, minlength=dist.num_modes).to(dtype=torch.float64)
            p_hat = counts / float(q_t.shape[0])
            p_true = dist.weights.to(dtype=torch.float64)
            nz = p_hat > 0
            kl_s.append(float((p_hat[nz] * torch.log(p_hat[nz] / p_true[nz])).sum().item()))

            rare_mass = float((phi_np > 0.0).mean())
            rare_s.append(rare_mass)
            rare_err_s.append(abs(rare_mass - true_rare_mass))

            train_csv = sdir / "train_log.csv"
            if train_csv.exists():
                with train_csv.open("r", encoding="utf-8") as fh:
                    trows = list(csv.DictReader(fh))
                if trows:
                    try:
                        wc_s.append(float(trows[-1].get("wall_clock_sec", "nan")))
                    except ValueError:
                        pass

        if first_rama is not None:
            rama_panels.append((sname, first_rama[0], first_rama[1]))

        records.append(
            {
                "method": method,
                "short_name": sname,
                "n_seeds": len(seed_dirs),
                "rama_tw2_mean": _mean_std(tw2_s)[0],
                "rama_tw2_std": _mean_std(tw2_s)[1],
                "rama_jsd_mean": _mean_std(jsd_s)[0],
                "rama_jsd_std": _mean_std(jsd_s)[1],
                "bures_w2_mean": _mean_std(bw2_s)[0],
                "bures_w2_std": _mean_std(bw2_s)[1],
                "swd_mean": _mean_std(swd_s)[0],
                "swd_std": _mean_std(swd_s)[1],
                "var_ratio_mean": _mean_std(vr_s)[0],
                "var_ratio_std": _mean_std(vr_s)[1],
                "basin_kl_mean": _mean_std(kl_s)[0],
                "basin_kl_std": _mean_std(kl_s)[1],
                "rare_err_mean": _mean_std(rare_err_s)[0],
                "rare_err_std": _mean_std(rare_err_s)[1],
                "rare_mass_mean": _mean_std(rare_s)[0],
                "rare_mass_std": _mean_std(rare_s)[1],
                "bond_mae_mean": _mean_std(bond_s)[0],
                "bond_mae_std": _mean_std(bond_s)[1],
                "wall_clock_mean": _mean_std(wc_s)[0],
                "wall_clock_std": _mean_std(wc_s)[1],
            }
        )

    if not records:
        print(f"[Exp {exp}] No completed runs found.", flush=True)
        return

    records.sort(key=lambda r: r["rama_tw2_mean"])

    headers = [
        "Method",
        "Seeds",
        "Rama Torus-W2",
        "Rama JSD",
        "24D Bures-W2",
        "SWD-4096",
        "24D Var Ratio",
        "Basin KL",
        f"|Rare - {true_rare_mass:.3f}|",
        "Rare P(φ>0)",
        "Bond MAE (A)",
        "Time (s)",
    ]

    plain_rows, md_rows = [], []
    for r in records:
        cells = [
            str(r["n_seeds"]),
            _fmt_ms(r["rama_tw2_mean"], r["rama_tw2_std"]),
            _fmt_ms(r["rama_jsd_mean"], r["rama_jsd_std"]),
            _fmt_ms(r["bures_w2_mean"], r["bures_w2_std"]),
            _fmt_ms(r["swd_mean"], r["swd_std"]),
            _fmt_ms(r["var_ratio_mean"], r["var_ratio_std"], ".3f"),
            _fmt_ms(r["basin_kl_mean"], r["basin_kl_std"]),
            _fmt_ms(r["rare_err_mean"], r["rare_err_std"]),
            _fmt_ms(r["rare_mass_mean"], r["rare_mass_std"]),
            _fmt_ms(r["bond_mae_mean"], r["bond_mae_std"]),
            _fmt_ms(r["wall_clock_mean"], r["wall_clock_std"], ".1f"),
        ]
        plain_rows.append([r["short_name"], *cells])
        md_rows.append([f"`{r['short_name']}`", *cells])

    title = f"Experiment {exp} — 24D Alanine Dipeptide (Boltzmann MD Equilibrium)"
    info_lines = [
        f"True MD Test Ref : Rama Torus-W2 = {rt_m:.4f} ± {rt_s:.4f}, Rama JSD = {rj_m:.4f} ± {rj_s:.4f}, "
        f"24D Bures-W2 = {rb_m:.4f} ± {rb_s:.4f}, SWD-4096 = {rs_m:.4f} ± {rs_s:.4f}, 24D Var Ratio = {rv_m:.3f} ± {rv_s:.3f}",
        f"True Rare State  : P(phi > 0) = {true_rare_mass:.4f}, True MD Bond MAE = {true_bond_mae:.4f} A",
    ]
    print(_render_aligned_table(title, info_lines, headers, plain_rows), flush=True)

    md_lines = [f"## {title}", "", f"- {info_lines[0]}", f"- {info_lines[1]}", ""]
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

    if not args.no_plots and rama_panels:
        n_panels = len(rama_panels)
        ncols = min(4, n_panels)
        nrows = math.ceil(n_panels / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.2 * nrows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (label, phi_np, psi_np) in zip(axes_flat, rama_panels):
            phi_deg = np.degrees(phi_np)
            psi_deg = np.degrees(psi_np)
            rare_pct = 100.0 * float((phi_np > 0.0).mean())
            ax.scatter(phi_deg, psi_deg, s=1.5, alpha=0.35, c="#1f77b4", rasterized=True)
            ax.axvline(0.0, color="#d62728", linestyle="--", linewidth=0.9, alpha=0.7)
            ax.set_xlim(-180, 180)
            ax.set_ylim(-180, 180)
            ax.set_xticks([-180, -90, 0, 90, 180])
            ax.set_yticks([-180, -90, 0, 90, 180])
            ax.set_title(f"{label} (φ>0: {rare_pct:.2f}%)", fontsize=9.5)
            ax.set_xlabel("φ (deg)", fontsize=8)
            ax.set_ylabel("ψ (deg)", fontsize=8)
        for ax in axes_flat[n_panels:]:
            ax.axis("off")
        fig.suptitle(f"Experiment {exp} — Alanine Dipeptide Ramachandran (φ, ψ) Comparison")
        fig.tight_layout()
        plot_path = exp_dir / "ramachandran_comparison.png"
        fig.savefig(plot_path, dpi=180)
        plt.close(fig)
        print(f"Saved Ramachandran comparison figure to: {plot_path}", flush=True)


def main() -> None:
    args = parse_args()
    for exp in args.exps:
        evaluate_aldp_exp(exp, args)


if __name__ == "__main__":
    main()
