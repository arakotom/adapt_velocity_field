"""Read training logs and snapshots to generate figures and summary tables (Spec §2.7 rule 7)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.calibration import load_calibration
from src.combiners import (
    ConflictGuardCombiner,
    PotentialLSECombiner,
    SNRGlobalCombiner,
    VSNRScheduleCombiner,
    build_combiner,
)
from src.distributions import GaussianMixtureDistribution, build_distribution
from src.fields import build_field
from src.generator import ResidualMLPGenerator
from src.method_names import CORE_METHODS, short_name


DEFAULT_CORE_METHODS: list[str] = list(CORE_METHODS)


def _display_name(method: str) -> str:
    return short_name(method)


def _load_stratified_oracle(exp_dir: Path) -> float | None:
    """Read Check 2 stratified oracle mean from ``null_floor_checks.md`` if available."""
    path = exp_dir / "null_floor_checks.md"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    m = re.search(r"`W2\(stratified oracle, heldout_data\)`:\s*\*\*([0-9]+\.[0-9]+)", text)
    return float(m.group(1)) if m else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot results, heatmaps, and summary tables from saved drifting runs."
    )
    parser.add_argument("--exp", type=str, required=True, choices=["A", "B", "C", "D", "E", "F", "G", "H", "I"])
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--figures_dir", type=Path, default=None)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Methods to plot (default: curated core methods; pass 'all' for every discovered method).",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--methods_config", type=Path, default=Path("configs/methods.json"))
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--grid_res", type=int, default=80)
    parser.add_argument(
        "--curves-only",
        action="store_true",
        help="Plot only learning curves from eval_log.csv (skip checkpoint_final.pt check, scatter grids, telemetry, and heatmaps; works on outputs_tables/).",
    )
    return parser.parse_args()


def _read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    """Load a numeric CSV file into a dict of float64 numpy arrays."""
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        return {}
    cols: dict[str, np.ndarray] = {}
    for key in rows[0]:
        vals = []
        for row in rows:
            raw = row[key]
            vals.append(float(raw) if raw not in ("", "None", "nan", "NaN") else math.nan)
        cols[key] = np.asarray(vals, dtype=np.float64)
    return cols


def _discover_runs(
    exp_dir: Path,
    requested_methods: list[str] | None,
    *,
    require_checkpoint: bool = True,
) -> dict[str, list[Path]]:
    """Find completed ``outputs/<exp>/<method>/seed<k>`` directories grouped by method."""
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment output directory does not exist: {exp_dir}")

    if requested_methods is None:
        method_order: list[str] | None = list(DEFAULT_CORE_METHODS)
    elif len(requested_methods) == 1 and requested_methods[0].lower() == "all":
        method_order = None
    else:
        method_order = list(requested_methods)

    all_dirs = {p.name: p for p in exp_dir.iterdir() if p.is_dir()}
    ordered_names = (
        [m for m in method_order if m in all_dirs]
        if method_order is not None
        else sorted(all_dirs.keys())
    )

    runs: dict[str, list[Path]] = {}
    for method in ordered_names:
        method_dir = all_dirs[method]
        seed_dirs = sorted(
            p
            for p in method_dir.iterdir()
            if p.is_dir()
            and p.name.startswith("seed")
            and (p / "eval_log.csv").exists()
            and (not require_checkpoint or (p / "checkpoint_final.pt").exists())
        )
        if seed_dirs:
            runs[method] = seed_dirs
    return runs


def _fmt_mean_std(vals: list[float], fmt: str = ".4f") -> str:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return "N/A"
    arr = np.asarray(finite, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return f"{mean:{fmt}} +/- {std:{fmt}}"


def _plot_w2_curves(
    runs: dict[str, list[Path]],
    w2_null_mean: float,
    figures_dir: Path,
    exp: str,
    stratified_oracle: float | None = None,
) -> None:
    """Plot W_2 vs. iteration and vs. wall-clock with i.i.d. reference and oracle lines."""
    for x_col, x_label, fname in [
        ("iteration", "Iteration", "w2_vs_iter.png"),
        ("wall_clock_sec", "Wall-clock time (s)", "w2_vs_wallclock.png"),
    ]:
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        for method, seed_dirs in runs.items():
            xs_list = []
            ys_list = []
            for sdir in seed_dirs:
                data = _read_csv_columns(sdir / "eval_log.csv")
                if x_col in data and "w2" in data:
                    xs_list.append(data[x_col])
                    ys_list.append(data["w2"])
            if not xs_list:
                continue
            min_len = min(len(a) for a in ys_list)
            xs_mat = np.stack([a[:min_len] for a in xs_list], axis=0)
            ys_mat = np.stack([a[:min_len] for a in ys_list], axis=0)
            x_mean = xs_mat.mean(axis=0)
            y_mean = ys_mat.mean(axis=0)
            y_std = ys_mat.std(axis=0, ddof=1) if ys_mat.shape[0] > 1 else np.zeros_like(y_mean)
            lw = 2.2 if method.startswith("vsnr_") else 1.4
            line = ax.plot(x_mean, y_mean, label=_display_name(method), linewidth=lw)[0]
            if ys_mat.shape[0] > 1:
                ax.fill_between(
                    x_mean,
                    np.maximum(y_mean - y_std, 1e-6),
                    y_mean + y_std,
                    color=line.get_color(),
                    alpha=0.14,
                )

        ax.axhline(
            w2_null_mean,
            color="black",
            linestyle="--",
            linewidth=1.2,
            label="2-sample i.i.d. ref",
        )
        if stratified_oracle is not None:
            ax.axhline(
                stratified_oracle,
                color="black",
                linestyle="-.",
                linewidth=1.1,
                label="Stratified oracle",
            )
        ax.axhline(
            1.5 * w2_null_mean,
            color="gray",
            linestyle=":",
            linewidth=1.1,
            label="1.5x i.i.d. ref",
        )
        ax.set_xlabel(x_label)
        ax.set_ylabel("Exact W_2 (EMA generator)")
        ax.set_yscale("log")
        ax.set_title(f"Experiment {exp}: W_2 vs. {x_label}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2, loc="upper right")
        fig.tight_layout()
        fig.savefig(figures_dir / fname, dpi=180)
        plt.close(fig)


def _plot_scatter_grids(
    runs: dict[str, list[Path]],
    dist: GaussianMixtureDistribution,
    figures_dir: Path,
    exp: str,
) -> None:
    """Plot sample scatter grids at saved checkpoints (0%, 10%, 25%, 50%, 100%) per method."""
    centers_2d = dist.centers[:, :2].numpy()
    rng = torch.Generator(device="cpu").manual_seed(0)
    target_2d = dist.sample(2048, generator=rng, device="cpu", dtype=torch.float32)[:, :2].numpy()
    pcts = [0, 10, 25, 50, 100]

    for method, seed_dirs in runs.items():
        sdir = seed_dirs[0]  # Show first seed's checkpoint progression.
        available = [p for p in pcts if (sdir / f"samples_pct{p:03d}.npy").exists()]
        if not available:
            continue
        fig, axes = plt.subplots(1, len(available), figsize=(3.4 * len(available), 3.4))
        if len(available) == 1:
            axes = [axes]
        for ax, pct in zip(axes, available):
            pts = np.load(sdir / f"samples_pct{pct:03d}.npy")
            ax.scatter(
                target_2d[:, 0],
                target_2d[:, 1],
                s=4,
                alpha=0.2,
                c="tab:red",
                label="target",
                rasterized=True,
            )
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=4,
                alpha=0.35,
                c="tab:blue",
                label="model",
                rasterized=True,
            )
            ax.scatter(
                centers_2d[:, 0],
                centers_2d[:, 1],
                s=25,
                c="darkred",
                marker="x",
                linewidths=1.0,
                label="modes",
            )
            ax.set_title(f"{pct}%")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.25)
        name = _display_name(method)
        fig.suptitle(f"Experiment {exp} — {name} ({sdir.name})")
        fig.tight_layout()
        fig.savefig(figures_dir / f"scatter_{name}.png", dpi=150)
        plt.close(fig)

    # Overview grid comparing final (100%) samples across all methods.
    final_methods = [
        (m, sdirs[0] / "samples_pct100.npy")
        for m, sdirs in runs.items()
        if (sdirs[0] / "samples_pct100.npy").exists()
    ]
    if final_methods:
        ncols = min(4, len(final_methods))
        nrows = math.ceil(len(final_methods) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.4 * nrows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (method, npy_path) in zip(axes_flat, final_methods):
            pts = np.load(npy_path)
            ax.scatter(
                target_2d[:, 0],
                target_2d[:, 1],
                s=4,
                alpha=0.2,
                c="tab:red",
                rasterized=True,
            )
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=4,
                alpha=0.35,
                c="tab:blue",
                rasterized=True,
            )
            ax.scatter(centers_2d[:, 0], centers_2d[:, 1], s=20, c="darkred", marker="x", linewidths=1.0)
            ax.set_title(_display_name(method), fontsize=9)
            ax.set_aspect("equal", adjustable="box")
            ax.grid(True, alpha=0.25)
        for ax in axes_flat[len(final_methods) :]:
            ax.axis("off")
        fig.suptitle(f"Experiment {exp}: Final EMA Samples (100%)")
        fig.tight_layout()
        fig.savefig(figures_dir / "scatter_final_comparison.png", dpi=180)
        plt.close(fig)


def _rolling_mean(vals: np.ndarray, window: int = 200) -> np.ndarray:
    """Centered rolling mean ignoring NaNs, with shrinking window at the ends (no zero-pad dip)."""
    n = len(vals)
    if n == 0 or window <= 1:
        return vals.copy()
    w = min(window, n)
    valid = np.isfinite(vals).astype(np.float64)
    clean = np.where(np.isfinite(vals), vals, 0.0)
    half_l = w // 2
    half_r = w - 1 - half_l
    csum_v = np.concatenate(([0.0], np.cumsum(clean)))
    csum_c = np.concatenate(([0.0], np.cumsum(valid)))
    idx = np.arange(n)
    lo = np.maximum(0, idx - half_l)
    hi = np.minimum(n, idx + half_r + 1)
    counts = csum_c[hi] - csum_c[lo]
    sums = csum_v[hi] - csum_v[lo]
    return np.where(counts > 0, sums / np.maximum(counts, 1.0), np.nan)


def _plot_telemetry(
    runs: dict[str, list[Path]],
    figures_dir: Path,
    exp: str,
) -> None:
    """Plot per-method telemetry (weights, shares, Z, SNR) for multi-field combiners only."""
    for method, seed_dirs in runs.items():
        data = _read_csv_columns(seed_dirs[0] / "train_log.csv")
        if not data or "iteration" not in data:
            continue
        iters = data["iteration"]
        field_names = [
            col[len("weight_") :] for col in data if col.startswith("weight_")
        ]
        # Skip single-field methods (weight and share are trivially 1.0).
        if len(field_names) <= 1:
            continue

        fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
        panels = [
            (axes[0, 0], "weight_", "Weight alpha_k"),
            (axes[0, 1], "share_", "Effective share s_k"),
            (axes[1, 0], "Z_", "Scalar Z_k"),
            (axes[1, 1], "SNR_", "Velocity SNR_k"),
        ]
        for ax, prefix, ylabel in panels:
            for fname in field_names:
                col = f"{prefix}{fname}"
                if col in data and np.isfinite(data[col]).any():
                    raw = data[col]
                    smooth = _rolling_mean(raw, window=200)
                    label = _display_name(fname)
                    line = ax.plot(iters, smooth, label=label, linewidth=1.8)[0]
                    ax.plot(
                        iters,
                        raw,
                        color=line.get_color(),
                        alpha=0.25,
                        linewidth=0.6,
                    )
            if prefix == "SNR_":
                ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9, label="SNR = 1")
                ax.set_yscale("log")
            if prefix == "Z_":
                ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9, label="Z = 0")
                ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        axes[1, 0].set_xlabel("Iteration")
        axes[1, 1].set_xlabel("Iteration")
        name = _display_name(method)
        fig.suptitle(f"Experiment {exp} — Telemetry: {name} ({seed_dirs[0].name})")
        fig.tight_layout()
        fig.savefig(figures_dir / f"telemetry_{name}.png", dpi=150)
        plt.close(fig)


def _plot_calibrated_discrepancies(
    runs: dict[str, list[Path]],
    figures_dir: Path,
    exp: str,
) -> None:
    """Plot per-field calibrated discrepancies Z_eval_k vs. iteration for H4."""
    for method, seed_dirs in runs.items():
        data = _read_csv_columns(seed_dirs[0] / "eval_log.csv")
        if not data or "iteration" not in data:
            continue
        iters = data["iteration"]
        z_cols = [c for c in data if c.startswith("Z_eval_") and np.isfinite(data[c]).any()]
        if not z_cols:
            continue

        name = _display_name(method)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for col in z_cols:
            ax.plot(iters, data[col], label=_display_name(col[len("Z_eval_") :]))
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="null floor (Z = 0)")
        ax.set_yscale("symlog", linthresh=1.0)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Calibrated discrepancy Z_k")
        ax.set_title(f"Experiment {exp} — Calibrated D_k (H4): {name}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures_dir / f"discrepancies_{name}.png", dpi=150)
        plt.close(fig)


def _restore_combiner_state(combiner: Any, state: dict[str, Any]) -> None:
    """Restore saved EMA weights / SNR / prior onto a combiner for heatmap plotting."""
    target = combiner.base if isinstance(combiner, ConflictGuardCombiner) else combiner
    if isinstance(target, SNRGlobalCombiner) and "ema_weights" in state:
        target._ema_weights = list(state["ema_weights"])
    elif isinstance(target, VSNRScheduleCombiner) and "ema_snrs" in state:
        target._ema_snrs = list(state["ema_snrs"])
    elif isinstance(target, PotentialLSECombiner) and "ema_prior" in state:
        target._ema_prior = list(state["ema_prior"])


@torch.no_grad()
def _plot_exp_c_heatmaps(
    runs: dict[str, list[Path]],
    dist: GaussianMixtureDistribution,
    cfg: dict[str, Any],
    methods_cfg: dict[str, Any],
    calibration: Any,
    figures_dir: Path,
    grid_res: int,
) -> None:
    """Plot 2D heatmaps of w_k(x) (potential_lse) and effective shares over [-6, 18] x [-6, 6].

    Evaluated at 10%, 40%, and 80% of training from saved snapshots (Spec §2.7 rule 7).
    """
    xs = torch.linspace(-6.0, 18.0, steps=grid_res, dtype=torch.float32)
    ys = torch.linspace(-6.0, 6.0, steps=grid_res, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(xs, ys, indexing="xy")  # [grid_res, grid_res]
    query_grid = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)

    batch_size = int(cfg["training"]["batch_size_model"])
    gen_cfg = cfg["generator"]
    num_iters = int(cfg["training"]["num_iterations"])
    pcts = [10, 40, 80]

    # Fixed data and noise draws for clean cross-method visual comparison.
    g_data = torch.Generator(device="cpu").manual_seed(999)
    data_batch = dist.sample(batch_size, generator=g_data, device="cpu", dtype=torch.float32)
    g_noise = torch.Generator(device="cpu").manual_seed(1000)
    noise_batch = torch.randn((batch_size, int(gen_cfg["noise_dim"])), generator=g_noise)
    centers_2d = dist.centers[:, :2].numpy()

    for method, seed_dirs in runs.items():
        if method not in methods_cfg:
            continue
        m_cfg = methods_cfg[method]
        field_names = list(m_cfg["fields"])
        if len(field_names) < 2:
            continue

        sdir = seed_dirs[0]
        available_pcts = [
            p for p in pcts if (sdir / f"heatmap_snapshot_pct{p:03d}.pt").exists()
        ]
        if not available_pcts:
            continue

        fields = [build_field(fname, cfg["fields"]) for fname in field_names]
        combiner = build_combiner(m_cfg, fields, calibration.fields)
        gen_model = ResidualMLPGenerator(
            noise_dim=int(gen_cfg["noise_dim"]),
            data_dim=int(gen_cfg["data_dim"]),
            num_blocks=int(gen_cfg["num_blocks"]),
            width=int(gen_cfg["width"]),
        )
        gen_model.eval()

        shares_by_pct: dict[int, np.ndarray] = {}
        weights_by_pct: dict[int, np.ndarray] = {}
        model_pts_by_pct: dict[int, np.ndarray] = {}

        for pct in available_pcts:
            snap = torch.load(
                sdir / f"heatmap_snapshot_pct{pct:03d}.pt",
                map_location="cpu",
                weights_only=False,
            )
            gen_model.load_state_dict(snap["ema_state_dict"])
            _restore_combiner_state(combiner, snap.get("combiner_state", {}))
            model_batch = gen_model(noise_batch)
            res = combiner.combine(
                query_grid,
                model_batch,
                data_batch,
                iteration=int(snap["iteration"]),
                total_iterations=num_iters,
                query_is_model=False,
                update_state=False,
            )
            shares_by_pct[pct] = (
                res.pointwise_shares.reshape(grid_res, grid_res, len(field_names)).numpy()
            )
            weights_by_pct[pct] = (
                res.pointwise_weights.reshape(grid_res, grid_res, len(field_names)).numpy()
            )
            model_pts_by_pct[pct] = model_batch.numpy()

        def _render_grid(
            maps_by_pct: dict[int, np.ndarray], title_prefix: str, out_name: str
        ) -> None:
            nrows = len(available_pcts)
            ncols = len(field_names)
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(4.5 * ncols, 2.8 * nrows), squeeze=False
            )
            for r, pct in enumerate(available_pcts):
                arr = maps_by_pct[pct]
                m_pts = model_pts_by_pct[pct]
                for c, fname in enumerate(field_names):
                    ax = axes[r, c]
                    im = ax.imshow(
                        arr[:, :, c],
                        origin="lower",
                        extent=[-6.0, 18.0, -6.0, 6.0],
                        vmin=0.0,
                        vmax=1.0,
                        aspect="auto",
                        cmap="viridis",
                    )
                    ax.scatter(m_pts[:, 0], m_pts[:, 1], s=2, c="white", alpha=0.25)
                    ax.scatter(
                        centers_2d[:, 0], centers_2d[:, 1], s=25, c="red", marker="x"
                    )
                    if r == 0:
                        ax.set_title(_display_name(fname))
                    if c == 0:
                        ax.set_ylabel(f"{pct}% iter\ny")
                    if r == nrows - 1:
                        ax.set_xlabel("x")
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            name = _display_name(method)
            fig.suptitle(f"Experiment C — {title_prefix}: {name}")
            fig.tight_layout()
            fig.savefig(figures_dir / out_name, dpi=150)
            plt.close(fig)

        name = _display_name(method)
        _render_grid(shares_by_pct, "Effective shares s_k(x)", f"expC_shares_{name}.png")
        if m_cfg["combiner"] == "potential_lse":
            _render_grid(weights_by_pct, "LSE weights w_k(x)", f"expC_weights_{name}.png")


def _write_summary_tables(
    runs: dict[str, list[Path]],
    w2_null_mean: float,
    figures_dir: Path,
    exp: str,
) -> None:
    """Write summary_table.csv and summary_table.md (mean +/- std over seeds, Spec §2.7 rule 7)."""
    threshold = 1.5 * w2_null_mean
    summary_rows: list[dict[str, Any]] = []

    for method, seed_dirs in runs.items():
        final_w2s: list[float] = []
        iters_to_thresh: list[float] = []
        mode_kls: list[float] = []
        sat_masses: list[float] = []
        var_ratios: list[float] = []

        for sdir in seed_dirs:
            data = _read_csv_columns(sdir / "eval_log.csv")
            if not data or len(data.get("w2", [])) == 0:
                continue
            final_w2s.append(float(data["w2"][-1]))
            mode_kls.append(float(data["mode_kl"][-1]))
            sat_masses.append(float(data["satellite_mass"][-1]))
            var_ratios.append(float(data["variance_ratio"][-1]))

            below = np.where(data["w2"] <= threshold)[0]
            if len(below) > 0:
                iters_to_thresh.append(float(data["iteration"][int(below[0])]))
            else:
                iters_to_thresh.append(float("nan"))

        def _stats(vals: list[float]) -> tuple[float, float]:
            finite = [v for v in vals if math.isfinite(v)]
            if not finite:
                return float("nan"), float("nan")
            arr = np.asarray(finite, dtype=np.float64)
            return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0

        w2_m, w2_s = _stats(final_w2s)
        it_m, it_s = _stats(iters_to_thresh)
        kl_m, kl_s = _stats(mode_kls)
        sat_m, sat_s = _stats(sat_masses)
        vr_m, vr_s = _stats(var_ratios)

        summary_rows.append(
            {
                "method": _display_name(method),
                "config_key": method,
                "num_seeds": len(seed_dirs),
                "final_w2_mean": w2_m,
                "final_w2_std": w2_s,
                "iters_to_1p5x_floor_mean": it_m,
                "iters_to_1p5x_floor_std": it_s,
                "mode_kl_mean": kl_m,
                "mode_kl_std": kl_s,
                "satellite_mass_mean": sat_m,
                "satellite_mass_std": sat_s,
                "variance_ratio_mean": vr_m,
                "variance_ratio_std": vr_s,
                "final_w2_fmt": _fmt_mean_std(final_w2s, ".4f"),
                "iters_to_1p5x_floor_fmt": _fmt_mean_std(iters_to_thresh, ".1f"),
                "mode_kl_fmt": _fmt_mean_std(mode_kls, ".4f"),
                "satellite_mass_fmt": _fmt_mean_std(sat_masses, ".4f"),
                "variance_ratio_fmt": _fmt_mean_std(var_ratios, ".4f"),
            }
        )

    csv_path = figures_dir / "summary_table.csv"
    if summary_rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    md_path = figures_dir / "summary_table.md"
    lines = [
        f"# Summary Table — Experiment {exp}",
        "",
        f"W2 null floor: `{w2_null_mean:.4f}` | 1.5x threshold: `{threshold:.4f}`",
        "",
        "| Method | Seeds | Final W2 | Iters to 1.5x Floor | Mode KL | Satellite Mass | Variance Ratio |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in summary_rows:
        lines.append(
            f"| `{row['method']}` | {row['num_seeds']} | {row['final_w2_fmt']} | "
            f"{row['iters_to_1p5x_floor_fmt']} | {row['mode_kl_fmt']} | "
            f"{row['satellite_mass_fmt']} | {row['variance_ratio_fmt']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    exp_cfg_path = args.config or Path("configs") / f"exp_{args.exp.lower()}.json"
    with exp_cfg_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = json.load(fh)
    with args.methods_config.open("r", encoding="utf-8") as fh:
        methods_cfg: dict[str, Any] = json.load(fh)

    cal_path = args.calibration or (args.output_dir / "calibration" / f"{args.exp}.json")
    calibration = load_calibration(cal_path)
    dist = build_distribution(cfg["distribution"])

    exp_dir = args.output_dir / args.exp
    runs = _discover_runs(
        exp_dir, args.methods, require_checkpoint=not args.curves_only
    )
    if not runs:
        raise RuntimeError(f"No completed runs found under {exp_dir}.")

    figures_dir = args.figures_dir or (args.output_dir / "figures" / args.exp)
    figures_dir.mkdir(parents=True, exist_ok=True)

    stratified_oracle = _load_stratified_oracle(exp_dir)
    _plot_w2_curves(
        runs,
        calibration.w2_null_mean,
        figures_dir,
        args.exp,
        stratified_oracle=stratified_oracle,
    )
    _plot_calibrated_discrepancies(runs, figures_dir, args.exp)
    if not args.curves_only:
        _plot_scatter_grids(runs, dist, figures_dir, args.exp)
        _plot_telemetry(runs, figures_dir, args.exp)
        if args.exp == "C":
            _plot_exp_c_heatmaps(
                runs, dist, cfg, methods_cfg, calibration, figures_dir, args.grid_res
            )
    _write_summary_tables(runs, calibration.w2_null_mean, figures_dir, args.exp)
    print(f"Wrote figures for {len(runs)} methods to {figures_dir}")


if __name__ == "__main__":
    main()
