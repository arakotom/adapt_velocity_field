#!/usr/bin/env python3
"""All-in-one results builder for Experiments A-E (merges check_null_floor, eval_highd_decomposed, and summarize_results).

For 2D benchmarks (A, B, C):
  - Multi-heldout W2 (K fresh heldouts) & Gap to Stratified Oracle
  - Allocation error (Mode KL, |Sat - 0.30|, Sat Mass), Local shape (Within 3sigma, Var Ratio), Speed (Iters, Time)

For 64D benchmarks (D, E):
  - Decomposed 64D evaluation: Multi-heldout 2D-Signal W2 & Gap 2D (cannot be gamed by noise-dim shrinkage)
  - 62D Noise Block: Noise Var Ratio (target 1.000) & Gaussian Bures-Wasserstein distance (target 0.000)
  - Allocation error, 2D local shape, Speed

Also prints & saves a Cross-Benchmark Regret Table (raw + oracle-normalized relative regret) when >=2 experiments are run.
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
        description="Build unified paper results tables (2D multi-heldout, 64D decomposed, and cross-benchmark regret)."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["B", "C", "G", "F", "D", "E"],
        choices=["A", "B", "C", "D", "E", "F", "G", "N", "O", "P"],
        help="Experiments to evaluate (default: B C G F D E; stress tests: N O P).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Root outputs directory (default: outputs).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(CORE_METHODS),
        help="Method keys to include (default: curated CORE_METHODS).",
    )
    parser.add_argument(
        "--num-heldout",
        type=int,
        default=5,
        help="Number of fresh heldout draws for multi-heldout W2 (default: 5).",
    )
    parser.add_argument(
        "--num-resamples",
        type=int,
        default=0,
        help="Optional Check-3 multinomial resamples per seed (default: 0 = skipped for speed).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="Random seed for fresh heldouts and stratified oracle draws.",
    )
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Read existing outputs/<EXP>/results_table.csv directly without recomputing from .npy files.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore cached results_table.csv / results_table.meta.json and recompute everything from scratch.",
    )
    return parser.parse_args()


def _parse_float(raw: str | None) -> float:
    if raw is None or raw in ("", "None", "nan", "NaN"):
        return math.nan
    try:
        return float(raw)
    except ValueError:
        return math.nan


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


def _multinomial_resample_2d(
    samples_2d: torch.Tensor,
    dist: GaussianMixtureDistribution,
    generator: torch.Generator,
) -> torch.Tensor:
    n = samples_2d.shape[0]
    mode_ids, _ = dist.nearest_mode(samples_2d)
    pools = [torch.nonzero(mode_ids == k, as_tuple=False).squeeze(-1) for k in range(dist.num_modes)]
    drawn_modes = torch.multinomial(
        dist.weights.to(dtype=torch.float64),
        num_samples=n,
        replacement=True,
        generator=generator,
    )
    picked: list[torch.Tensor] = []
    for k in range(dist.num_modes):
        c_k = int((drawn_modes == k).sum().item())
        if c_k == 0:
            continue
        pool = pools[k]
        if pool.numel() > 0:
            choice = torch.randint(0, pool.numel(), (c_k,), generator=generator)
            picked.append(pool[choice])
        else:
            picked.append(torch.randint(0, n, (c_k,), generator=generator))
    return samples_2d[torch.cat(picked, dim=0)]


def _noise_block_metrics(samples: np.ndarray, sigma_extra: float) -> tuple[float, float]:
    """Return (noise_var_ratio, bures_wasserstein_62d) on coordinates 2..d-1."""
    z = samples[:, 2:].astype(np.float64)
    mu = z.mean(axis=0)
    centered = z - mu
    cov = (centered.T @ centered) / float(max(z.shape[0] - 1, 1))
    mean_var = float(np.diag(cov).mean())
    var_ratio = mean_var / (sigma_extra * sigma_extra)
    eigvals = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    bw_sq = float(np.dot(mu, mu) + np.sum((np.sqrt(eigvals) - sigma_extra) ** 2))
    return var_ratio, math.sqrt(max(bw_sq, 0.0))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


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

    def _fmt(row: list[str]) -> str:
        return " | ".join(
            [row[0].ljust(widths[0])]
            + [row[i].rjust(widths[i]) for i in range(1, len(row))]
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


_INT_FIELDS = {"n_seeds", "n_reached"}
_STR_FIELDS = {"method", "short_name"}
_BOOL_FIELDS = {"collapsed"}


def _load_cached_csv(csv_path: Path) -> dict[str, dict[str, Any]]:
    """Load previously computed per-method rows from results_table.csv."""
    if not csv_path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            method = row.get("method", "").strip()
            if not method:
                continue
            rec: dict[str, Any] = {}
            for k, v in row.items():
                if k in _STR_FIELDS:
                    rec[k] = v
                elif k in _INT_FIELDS:
                    rec[k] = int(float(v)) if v not in ("", "None", "nan", "NaN") else 0
                elif k in _BOOL_FIELDS:
                    rec[k] = str(v).strip().lower() in ("true", "1", "yes")
                else:
                    rec[k] = _parse_float(v)
            rec["short_name"] = short_name(method)
            out[method] = rec
    return out


def _load_cached_meta(
    exp_dir: Path,
    cached_rows: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    """Load cached reference statistics from results_table.meta.json (or fall back to CSV/MD)."""
    meta_path = exp_dir / "results_table.meta.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if args.from_csv or (
                meta.get("seed") == args.seed
                and meta.get("num_heldout") == args.num_heldout
            ):
                return meta
        except (OSError, json.JSONDecodeError):
            pass

    if not cached_rows:
        return None

    # Fallback for pre-existing results_table.csv generated before results_table.meta.json existed.
    first = next(iter(cached_rows.values()))
    oracle_m = first["w2_mean"] - first["gap_to_oracle"]
    info_lines: list[str] = []
    md_path = exp_dir / "results_table.md"
    if md_path.exists():
        for line in md_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("- "):
                info_lines.append(line[2:].strip())
    return {
        "seed": args.seed,
        "num_heldout": args.num_heldout,
        "oracle_mean": oracle_m,
        "oracle_std": math.nan,
        "iid_mean": math.nan,
        "iid_std": math.nan,
        "tn_vr_mean": math.nan,
        "tn_vr_std": math.nan,
        "tn_bw_mean": math.nan,
        "tn_bw_std": math.nan,
        "info_lines": info_lines,
        "from_fallback": True,
    }


def evaluate_experiment(
    exp: str,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    exp_dir = args.output_dir / exp
    if not exp_dir.exists():
        print(f"[Skip] Output directory not found: {exp_dir}", flush=True)
        return None

    cfg_path = _REPO_ROOT / "configs" / f"exp_{exp.lower()}.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    dist = build_distribution(cfg["distribution"])
    eval_samples = int(cfg["training"]["eval_samples"])
    is_highd = dist.dim > 2 and dist.extra_dim_std is not None
    sigma_extra = float(dist.extra_dim_std) if is_highd else math.nan

    cal_path = args.output_dir / "calibration" / f"{exp}.json"
    w2_ref = math.nan
    if cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        w2_ref = _parse_float(str(cal_data.get("w2_null_mean", "nan")))
    threshold = 1.5 * w2_ref if math.isfinite(w2_ref) else math.nan

    csv_path = exp_dir / "results_table.csv"
    md_path = exp_dir / "results_table.md"
    meta_path = exp_dir / "results_table.meta.json"
    use_cache = not args.recompute
    cached_by_method = _load_cached_csv(csv_path) if use_cache else {}
    csv_mtime = csv_path.stat().st_mtime if csv_path.exists() else -1.0
    cached_meta = _load_cached_meta(exp_dir, cached_by_method, args) if use_cache else None

    # Determine which methods can be reused from CSV vs. which must be evaluated from .npy.
    reusable_records: dict[str, dict[str, Any]] = {}
    to_eval: list[tuple[str, list[Path]]] = []

    if args.from_csv:
        if not cached_by_method:
            print(f"[Skip] No cached CSV found for Exp {exp}: {csv_path}", flush=True)
            return None
        for method in args.methods:
            if method in cached_by_method:
                reusable_records[method] = cached_by_method[method]
    else:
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
            cached = cached_by_method.get(method)
            newest_sample_mtime = max((p / "samples_pct100.npy").stat().st_mtime for p in seed_dirs)
            need_resamp = args.num_resamples > 0 and (
                cached is None or not math.isfinite(cached.get("resamp_w2_mean", math.nan))
            )
            if (
                cached is not None
                and cached.get("n_seeds") == len(seed_dirs)
                and newest_sample_mtime <= csv_mtime + 1.0
                and not need_resamp
            ):
                reusable_records[method] = cached
            else:
                to_eval.append((method, seed_dirs))

    if not reusable_records and not to_eval:
        return None

    # Compute heldouts and references only when needed.
    heldouts_2d: list[torch.Tensor] = []
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    need_refs = cached_meta is None or (bool(to_eval) and cached_meta.get("from_fallback", False))

    if to_eval or need_refs:
        heldouts_2d = [
            dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32)[:, :2]
            for _ in range(args.num_heldout)
        ]

    if not need_refs and cached_meta is not None:
        oracle_m = float(cached_meta["oracle_mean"])
        oracle_s = _parse_float(str(cached_meta.get("oracle_std", "nan")))
        iid_m = _parse_float(str(cached_meta.get("iid_mean", "nan")))
        iid_s = _parse_float(str(cached_meta.get("iid_std", "nan")))
        tn_vr_m = _parse_float(str(cached_meta.get("tn_vr_mean", "nan")))
        tn_vr_s = _parse_float(str(cached_meta.get("tn_vr_std", "nan")))
        tn_bw_m = _parse_float(str(cached_meta.get("tn_bw_mean", "nan")))
        tn_bw_s = _parse_float(str(cached_meta.get("tn_bw_std", "nan")))
    else:
        # 2D Stratified Oracle across the exact same K fresh heldouts (5 draws per heldout).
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
        oracle_m, oracle_s = _mean_std(oracle_2d_per_h)

        # Fresh i.i.d. reference in 2D across the same K fresh heldouts.
        iid_2d_per_h = [
            compute_w2(
                dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32)[:, :2],
                h,
            )
            for h in heldouts_2d
        ]
        iid_m, iid_s = _mean_std(iid_2d_per_h)

        # True-sample 62D noise reference for high-D experiments.
        tn_vr_m = tn_vr_s = tn_bw_m = tn_bw_s = math.nan
        if is_highd:
            vrs, bws = [], []
            for _ in range(10):
                y_true = dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32).numpy()
                vr, bw = _noise_block_metrics(y_true, sigma_extra)
                vrs.append(vr)
                bws.append(bw)
            tn_vr_m, tn_vr_s = _mean_std(vrs)
            tn_bw_m, tn_bw_s = _mean_std(bws)

    if reusable_records:
        if to_eval:
            print(
                f"[Exp {exp}] Reusing {len(reusable_records)} cached methods from {csv_path}; "
                f"evaluating {len(to_eval)} new/updated...",
                flush=True,
            )
        else:
            print(
                f"[Exp {exp}] Loaded {len(reusable_records)} methods from {csv_path} (no recomputation needed).",
                flush=True,
            )

    records: list[dict[str, Any]] = []
    for rec in reusable_records.values():
        rec_copy = dict(rec)
        rec_copy["gap_to_oracle"] = rec_copy["w2_mean"] - oracle_m
        records.append(rec_copy)

    for method, seed_dirs in to_eval:
        print(f"[Exp {exp}] Evaluating {short_name(method)} ({len(seed_dirs)} seeds)...", flush=True)

        w2_2d_seeds: list[float] = []
        resamp_seeds: list[float] = []
        nvr_seeds: list[float] = []
        nbw_seeds: list[float] = []
        kl_seeds: list[float] = []
        sat_seeds: list[float] = []
        sat_err_seeds: list[float] = []
        w3_seeds: list[float] = []
        vr2d_seeds: list[float] = []
        iters_seeds: list[float] = []
        wc_seeds: list[float] = []

        for sdir in seed_dirs:
            arr = np.load(sdir / "samples_pct100.npy")
            q_t = torch.from_numpy(arr).to(dtype=torch.float32)
            q_2d = q_t[:, :2]

            w2_2d_seeds.append(float(np.mean([compute_w2(q_2d, h) for h in heldouts_2d])))

            if args.num_resamples > 0:
                r_vals = [
                    compute_w2(_multinomial_resample_2d(q_2d, dist, rng), heldouts_2d[0])
                    for _ in range(args.num_resamples)
                ]
                resamp_seeds.append(float(np.mean(r_vals)))

            if is_highd:
                nvr, nbw = _noise_block_metrics(arr, sigma_extra)
                nvr_seeds.append(nvr)
                nbw_seeds.append(nbw)

            mm = compute_mode_metrics(q_t, dist)
            kl_seeds.append(mm["mode_kl"])
            sat_target = (
                float(dist.weights[list(dist.satellite_indices)].sum().item())
                if dist.has_satellite
                else 0.30
            )
            if math.isfinite(mm["satellite_mass"]):
                sat_seeds.append(mm["satellite_mass"])
                sat_err_seeds.append(abs(mm["satellite_mass"] - sat_target))
            w3_seeds.append(mm["within_3sigma_frac"])
            vr2d_seeds.append(mm["variance_ratio"])

            eval_csv = sdir / "eval_log.csv"
            if eval_csv.exists() and math.isfinite(threshold):
                erows = _read_csv_rows(eval_csv)
                reached = [
                    _parse_float(r.get("iteration"))
                    for r in erows
                    if math.isfinite(_parse_float(r.get("w2")))
                    and _parse_float(r.get("w2")) <= threshold
                ]
                if reached:
                    iters_seeds.append(reached[0])

            train_csv = sdir / "train_log.csv"
            if train_csv.exists():
                trows = _read_csv_rows(train_csv)
                if trows:
                    wc_seeds.append(_parse_float(trows[-1].get("wall_clock_sec")))

        w2_m, w2_s = _mean_std(w2_2d_seeds)
        rs_m, rs_s = _mean_std(resamp_seeds)
        nvr_m, nvr_s = _mean_std(nvr_seeds)
        nbw_m, nbw_s = _mean_std(nbw_seeds)
        kl_m, kl_s = _mean_std(kl_seeds)
        sat_m, sat_s = _mean_std(sat_seeds)
        se_m, se_s = _mean_std(sat_err_seeds)
        w3_m, w3_s = _mean_std(w3_seeds)
        vr_m, vr_s = _mean_std(vr2d_seeds)
        it_m, it_s = _mean_std(iters_seeds)
        wc_m, wc_s = _mean_std(wc_seeds)

        records.append(
            {
                "method": method,
                "short_name": short_name(method),
                "n_seeds": len(seed_dirs),
                "gap_to_oracle": w2_m - oracle_m,
                "w2_mean": w2_m,
                "w2_std": w2_s,
                "resamp_w2_mean": rs_m,
                "resamp_w2_std": rs_s,
                "noise_var_ratio_mean": nvr_m,
                "noise_var_ratio_std": nvr_s,
                "noise_bw_mean": nbw_m,
                "noise_bw_std": nbw_s,
                "iters_mean": it_m,
                "iters_std": it_s,
                "n_reached": len(iters_seeds),
                "mode_kl_mean": kl_m,
                "mode_kl_std": kl_s,
                "sat_err_mean": se_m,
                "sat_err_std": se_s,
                "sat_mass_mean": sat_m,
                "sat_mass_std": sat_s,
                "within_3sigma_mean": w3_m,
                "within_3sigma_std": w3_s,
                "var_ratio_mean": vr_m,
                "var_ratio_std": vr_s,
                "wall_clock_mean": wc_m,
                "wall_clock_std": wc_s,
                "collapsed": bool(
                    dist.has_satellite
                    and math.isfinite(sat_m)
                    and sat_m < min(0.05, 0.25 * sat_target)
                ),
            }
        )

    if not records:
        return None

    records.sort(key=lambda r: r["w2_mean"])

    # Build headers and rows
    headers = [
        "Method",
        "Seeds",
        "Gap 2D" if is_highd else "Gap to Oracle",
        "W2 (2D Signal)" if is_highd else "Multi-H W2",
    ]
    if args.num_resamples > 0:
        headers.append("Resamp W2")
    if is_highd:
        headers.extend(["Noise Var", "Noise Bures-W2"])
    headers.extend(["Iters to 1.5x Ref", "Mode KL"])
    if dist.has_satellite:
        sat_target_hdr = float(dist.weights[list(dist.satellite_indices)].sum().item())
        headers.extend([f"|Sat - {sat_target_hdr:.2f}|", "Sat Mass"])
    headers.extend(["Within 3σ", "Var Ratio", "Time (s)"])

    plain_rows: list[list[str]] = []
    md_rows: list[list[str]] = []
    for r in records:
        it_str = (
            f"{_fmt_ms(r['iters_mean'], r['iters_std'], '.0f')} ({r['n_reached']}/{r['n_seeds']})"
            if math.isfinite(r["iters_mean"])
            else f"— (0/{r['n_seeds']})"
        )
        cells = [
            str(r["n_seeds"]),
            f"{r['gap_to_oracle']:+.4f}",
            _fmt_ms(r["w2_mean"], r["w2_std"]),
        ]
        if args.num_resamples > 0:
            cells.append(_fmt_ms(r["resamp_w2_mean"], r["resamp_w2_std"]))
        if is_highd:
            cells.append(_fmt_ms(r["noise_var_ratio_mean"], r["noise_var_ratio_std"], ".3f"))
            cells.append(_fmt_ms(r["noise_bw_mean"], r["noise_bw_std"]))
        cells.extend([it_str, _fmt_ms(r["mode_kl_mean"], r["mode_kl_std"])])
        if dist.has_satellite:
            cells.append(_fmt_ms(r["sat_err_mean"], r["sat_err_std"]))
            cells.append(_fmt_ms(r["sat_mass_mean"], r["sat_mass_std"]))
        cells.extend(
            [
                _fmt_ms(r["within_3sigma_mean"], r["within_3sigma_std"]),
                _fmt_ms(r["var_ratio_mean"], r["var_ratio_std"], ".2f"),
                _fmt_ms(r["wall_clock_mean"], r["wall_clock_std"], ".1f"),
            ]
        )
        plain_rows.append([r["short_name"], *cells])
        md_rows.append([f"`{r['short_name']}`", *cells])

    kind_desc = f"64D Decomposed (sigma_extra={sigma_extra})" if is_highd else "2D Multi-Heldout"
    title = f"Experiment {exp} — {kind_desc} (K={args.num_heldout} fresh heldouts)"
    used_fallback_refs = (
        (not need_refs)
        and (cached_meta is not None)
        and bool(cached_meta.get("from_fallback", False))
    )
    if used_fallback_refs and cached_meta is not None and cached_meta.get("info_lines"):
        info_lines = list(cached_meta["info_lines"])
    else:
        info_lines = [
            f"Stratified Oracle (2D, K={args.num_heldout}) : {_fmt_ms(oracle_m, oracle_s)}",
            f"Fresh i.i.d. Ref  (2D, K={args.num_heldout}) : {_fmt_ms(iid_m, iid_s)}",
        ]
        if math.isfinite(w2_ref):
            info_lines.append(f"2-sample Calib Ref (full dim) : {w2_ref:.4f} (1.5x = {threshold:.4f})")
        if is_highd and math.isfinite(tn_vr_m):
            info_lines.append(
                f"True 62D Noise Ref            : Var Ratio = {tn_vr_m:.3f} ± {tn_vr_s:.3f}, "
                f"Bures-W2 = {tn_bw_m:.4f} ± {tn_bw_s:.4f}"
            )

    term_table = _render_aligned_table(title, info_lines, headers, plain_rows)
    print(term_table, flush=True)

    md_lines = [f"## {title}", ""]
    for info in info_lines:
        md_lines.append(f"- {info}")
    md_lines.append("")
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in md_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_text = "\n".join(md_lines) + "\n"

    if to_eval or args.recompute or not csv_path.exists():
        md_path.write_text(md_text, encoding="utf-8")
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        if not used_fallback_refs:
            meta_payload = {
                "seed": args.seed,
                "num_heldout": args.num_heldout,
                "oracle_mean": oracle_m,
                "oracle_std": oracle_s if math.isfinite(oracle_s) else None,
                "iid_mean": iid_m if math.isfinite(iid_m) else None,
                "iid_std": iid_s if math.isfinite(iid_s) else None,
                "tn_vr_mean": tn_vr_m if math.isfinite(tn_vr_m) else None,
                "tn_vr_std": tn_vr_s if math.isfinite(tn_vr_s) else None,
                "tn_bw_mean": tn_bw_m if math.isfinite(tn_bw_m) else None,
                "tn_bw_std": tn_bw_s if math.isfinite(tn_bw_s) else None,
            }
            meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {md_path} and {csv_path}", flush=True)

    return {
        "exp": exp,
        "is_highd": is_highd,
        "oracle_mean": oracle_m,
        "tn_bw_mean": tn_bw_m,
        "records": records,
        "md_text": md_text,
    }


def _regret_metric(rec: dict[str, Any], is_highd: bool) -> float:
    """Return 2D Multi-H W2 for 2D exps, or product-measure sqrt(W2_2D^2 + Bures^2) for 64D."""
    w2 = float(rec["w2_mean"])
    if is_highd:
        bw = float(rec.get("noise_bw_mean", math.nan))
        if math.isfinite(bw):
            return math.hypot(w2, bw)
    return w2


def build_regret_table(
    exp_results: list[dict[str, Any]],
    args: argparse.Namespace,
) -> str:
    """Build cross-benchmark raw and oracle-normalized relative regret table."""
    exps = [r["exp"] for r in exp_results]
    best_w2: dict[str, float] = {}
    oracle_map: dict[str, float] = {}
    highd_map: dict[str, bool] = {}
    by_method: dict[str, dict[str, dict[str, Any]]] = {}

    for res in exp_results:
        e = res["exp"]
        is_hd = bool(res.get("is_highd", False))
        highd_map[e] = is_hd
        om = float(res["oracle_mean"])
        tbw = float(res.get("tn_bw_mean", math.nan))
        oracle_map[e] = math.hypot(om, tbw) if (is_hd and math.isfinite(tbw)) else om
        best_w2[e] = min(_regret_metric(rec, is_hd) for rec in res["records"])
        for rec in res["records"]:
            by_method.setdefault(rec["method"], {})[e] = rec

    regret_rows_data: list[dict[str, Any]] = []
    for method in args.methods:
        if method not in by_method:
            continue
        m_exps = by_method[method]
        present_exps = [e for e in exps if e in m_exps]
        if not present_exps:
            continue
        is_partial = len(present_exps) < len(exps)
        collapsed_any = any(m_exps[e]["collapsed"] for e in present_exps)
        raw_regs = [_regret_metric(m_exps[e], highd_map[e]) - best_w2[e] for e in present_exps]
        rel_regs = [
            (_regret_metric(m_exps[e], highd_map[e]) - best_w2[e]) / max(oracle_map[e], 1e-12)
            for e in present_exps
        ]
        per_exp: dict[str, str] = {}
        for e in exps:
            if e not in m_exps:
                per_exp[e] = "—"
            elif m_exps[e]["collapsed"]:
                per_exp[e] = "collapse"
            else:
                per_exp[e] = f"{_regret_metric(m_exps[e], highd_map[e]) - best_w2[e]:.4f}"
        regret_rows_data.append(
            {
                "short_name": short_name(method),
                "collapsed": collapsed_any,
                "is_partial": is_partial,
                "per_exp": per_exp,
                "total_regret": float("inf") if collapsed_any else sum(raw_regs),
                "mean_rel_pct": float("inf") if collapsed_any else 100.0 * statistics.fmean(rel_regs),
            }
        )

    regret_rows_data.sort(key=lambda r: (r["collapsed"], r["is_partial"], r["total_regret"]))

    headers = ["Method", *[f"Exp {e}" for e in exps], "Total Regret", "Mean Rel. Regret"]
    plain_rows: list[list[str]] = []
    md_rows: list[list[str]] = []
    for r in regret_rows_data:
        sfx = "*" if r["is_partial"] else ""
        tot_s = "collapse" if r["collapsed"] else f"{r['total_regret']:.4f}{sfx}"
        rel_s = "collapse" if r["collapsed"] else f"{r['mean_rel_pct']:.1f}%{sfx}"
        cells = [r["per_exp"][e] for e in exps] + [tot_s, rel_s]
        plain_rows.append([r["short_name"], *cells])
        md_rows.append([f"`{r['short_name']}`", *cells])

    title = "Cross-Benchmark Regret Summary (W2 - W2_best; Product-Measure sqrt(W2_2D^2 + Bures^2) for 64D)"
    term = _render_aligned_table(title, [], headers, plain_rows)
    print(term, flush=True)

    md_lines = [f"## {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in md_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    return "\n".join(md_lines) + "\n"


def main() -> None:
    args = parse_args()
    exp_results: list[dict[str, Any]] = []
    for exp in args.exps:
        res = evaluate_experiment(exp, args)
        if res is not None:
            exp_results.append(res)

    if not exp_results:
        raise RuntimeError(f"No completed experiments found in {args.output_dir}")

    md_sections: list[str] = ["# Consolidated Experiment Results", ""]
    if len(exp_results) >= 2:
        regret_md = build_regret_table(exp_results, args)
        md_sections.append(regret_md)
        for res in exp_results:
            md_sections.append(res["md_text"])
        combined_path = args.output_dir / "all_results.md"
        combined_path.write_text("\n".join(md_sections), encoding="utf-8")
        print(f"\nSaved combined Markdown report to: {combined_path}")


if __name__ == "__main__":
    main()
