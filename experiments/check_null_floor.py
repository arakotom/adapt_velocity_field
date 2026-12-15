#!/usr/bin/env python3
"""Run the 4 diagnostic checks + full 10-seed x 5-heldout evaluation (no retraining required).

Checks:
  1. Monte Carlo i.i.d. reference level: W2(fresh i.i.d. 2048, heldout_data) over R draws (mean + 5-95% band).
  2. Stratified oracle: exact round(N * w_k) samples per mode vs. heldout_data AND vs. K fresh heldouts.
  3. Break stratification: multinomial-resample saved generator outputs (samples_pct100.npy) by mode label.
  4. Vary heldout seed: evaluate saved generator outputs against K fresh heldout draws + Gap to Oracle.
"""

from __future__ import annotations

import argparse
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
        description="Run null-floor checks and multi-heldout evaluation on saved outputs."
    )
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=["A", "B", "C", "D", "E"],
        help="Experiment to check.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(CORE_METHODS),
        help="Methods to include in checks 3 & 4 (default: all 9 core methods).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--num-mc",
        type=int,
        default=100,
        help="Number of fresh i.i.d. draws for Check 1 (default: 100).",
    )
    parser.add_argument(
        "--num-oracle",
        type=int,
        default=50,
        help="Number of stratified oracle draws for Check 2 (default: 50).",
    )
    parser.add_argument(
        "--num-resamples",
        type=int,
        default=5,
        help="Multinomial resamples per seed for Check 3 (0 skips Check 3; default: 5).",
    )
    parser.add_argument(
        "--num-heldout",
        type=int,
        default=5,
        help="Number of fresh heldout draws for Check 4 (default: 5).",
    )
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def _exact_mode_counts(weights: torch.Tensor, n: int) -> list[int]:
    """Largest-remainder rounding so integer counts sum to exactly ``n``."""
    raw = [float(w) * n for w in weights.tolist()]
    floors = [int(math.floor(x)) for x in raw]
    rem = n - sum(floors)
    order = sorted(range(len(raw)), key=lambda i: raw[i] - floors[i], reverse=True)
    for i in order[:rem]:
        floors[i] += 1
    return floors


def sample_stratified(
    dist: GaussianMixtureDistribution,
    num_samples: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """Draw ``num_samples`` with exact deterministic counts per mode."""
    counts = _exact_mode_counts(dist.weights, num_samples)
    mode_ids = torch.cat(
        [torch.full((c,), k, dtype=torch.long) for k, c in enumerate(counts)]
    )
    centers = dist.centers[mode_ids]
    noise = torch.randn((num_samples, dist.dim), generator=generator, dtype=torch.float32)
    scales = torch.full((dist.dim,), dist.sigma_mode, dtype=torch.float32)
    if dist.dim > 2 and dist.extra_dim_std is not None:
        scales[2:] = dist.extra_dim_std
    return centers + noise * scales


def multinomial_resample_by_mode(
    samples: torch.Tensor,
    dist: GaussianMixtureDistribution,
    generator: torch.Generator,
) -> torch.Tensor:
    """Break generator stratification by resampling mode labels i.i.d. from ``dist.weights``."""
    n = samples.shape[0]
    mode_ids, _ = dist.nearest_mode(samples)
    pools = [torch.nonzero(mode_ids == k, as_tuple=False).squeeze(-1) for k in range(dist.num_modes)]

    drawn_modes = torch.multinomial(
        dist.weights.to(dtype=torch.float64),
        num_samples=n,
        replacement=True,
        generator=generator,
    )
    picked_indices: list[torch.Tensor] = []
    for k in range(dist.num_modes):
        c_k = int((drawn_modes == k).sum().item())
        if c_k == 0:
            continue
        pool = pools[k]
        if pool.numel() > 0:
            choice = torch.randint(0, pool.numel(), (c_k,), generator=generator)
            picked_indices.append(pool[choice])
        else:
            choice = torch.randint(0, n, (c_k,), generator=generator)
            picked_indices.append(choice)
    idx = torch.cat(picked_indices, dim=0)
    return samples[idx]


def _stats(vals: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    p5, p95 = np.percentile(arr, [5, 95])
    return {"mean": mean, "std": std, "p5": float(p5), "p95": float(p95)}


def _fmt_band(st: dict[str, float]) -> str:
    return f"{st['mean']:.4f} ± {st['std']:.4f}  [5-95%: {st['p5']:.4f}, {st['p95']:.4f}]"


def _load_method_samples(
    exp_dir: Path, method: str
) -> list[tuple[str, torch.Tensor]]:
    method_dir = exp_dir / method
    if not method_dir.exists():
        return []
    out: list[tuple[str, torch.Tensor]] = []
    for sdir in sorted(p for p in method_dir.iterdir() if p.is_dir() and p.name.startswith("seed")):
        npy_path = sdir / "samples_pct100.npy"
        ckpt_path = sdir / "checkpoint_final.pt"
        if npy_path.exists() and ckpt_path.exists():
            arr = np.load(npy_path)
            out.append((sdir.name, torch.from_numpy(arr).to(dtype=torch.float32)))
    return out


def main() -> None:
    args = parse_args()
    cfg_path = args.config or Path("configs") / f"exp_{args.exp.lower()}.json"
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = json.load(fh)

    dist = build_distribution(cfg["distribution"])
    eval_samples = int(cfg["training"]["eval_samples"])
    eval_seed = int(cfg["training"]["eval_seed"])

    heldout_gen = torch.Generator(device="cpu").manual_seed(eval_seed)
    heldout_data = dist.sample(eval_samples, generator=heldout_gen, device="cpu", dtype=torch.float32)
    heldout_metrics = compute_mode_metrics(heldout_data, dist)

    cal_path = args.output_dir / "calibration" / f"{args.exp}.json"
    cal_floor = float("nan")
    if cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        cal_floor = float(cal_data.get("w2_null_mean", float("nan")))

    rng = torch.Generator(device="cpu").manual_seed(args.seed)

    print(f"[Exp {args.exp}] Running Check 1 (MC i.i.d., R={args.num_mc})...", flush=True)
    mc_w2s = [
        compute_w2(
            dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32),
            heldout_data,
        )
        for _ in range(args.num_mc)
    ]
    mc_stats = _stats(mc_w2s)

    print(f"[Exp {args.exp}] Running Check 2 (Stratified oracle, R={args.num_oracle})...", flush=True)
    oracle_w2s = [
        compute_w2(sample_stratified(dist, eval_samples, generator=rng), heldout_data)
        for _ in range(args.num_oracle)
    ]
    oracle_stats = _stats(oracle_w2s)

    # Fresh alternative heldouts (Check 4) + matching i.i.d. and stratified oracle levels
    alt_heldouts = [
        dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32)
        for _ in range(args.num_heldout)
    ]
    alt_iid_w2s = [
        compute_w2(
            dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32),
            h,
        )
        for h in alt_heldouts
    ]
    alt_iid_stats = _stats(alt_iid_w2s)

    # Stratified oracle averaged over the exact same K fresh heldouts (5 draws per heldout)
    alt_oracle_per_h = [
        float(
            np.mean(
                [
                    compute_w2(sample_stratified(dist, eval_samples, generator=rng), h)
                    for _ in range(5)
                ]
            )
        )
        for h in alt_heldouts
    ]
    alt_oracle_stats = _stats(alt_oracle_per_h)

    exp_dir = args.output_dir / args.exp
    methods_payload: dict[str, Any] = {}

    lines: list[str] = []
    lines.append(f"# Experiment {args.exp} — Null Floor & Multi-Heldout Diagnostic Checks")
    lines.append("")
    lines.append(
        f"- **Calibration 2-sample i.i.d. floor**: `{cal_floor:.4f}`"
        if math.isfinite(cal_floor)
        else "- **Calibration 2-sample i.i.d. floor**: N/A"
    )
    sat_info = (
        f", `satellite_mass = {heldout_metrics['satellite_mass']:.4f}`"
        if math.isfinite(heldout_metrics["satellite_mass"])
        else ""
    )
    lines.append(
        f"- **Fixed `heldout_data` (`eval_seed={eval_seed}`, N={eval_samples})**: "
        f"`mode_kl = {heldout_metrics['mode_kl']:.5f}`{sat_info}"
    )
    lines.append("")
    lines.append(f"## Check 1: Monte Carlo i.i.d. Reference vs. Fixed `heldout_data` (R={args.num_mc})")
    lines.append(f"- `W2(fresh i.i.d., heldout_data)`: **{_fmt_band(mc_stats)}**")
    lines.append("")
    lines.append(f"## Check 2: Stratified Oracle (R={args.num_oracle} vs. fixed; K={args.num_heldout} vs. fresh)")
    lines.append(f"- `W2(stratified oracle, heldout_data)`: **{_fmt_band(oracle_stats)}**")
    lines.append(f"- `W2(stratified oracle, fresh heldouts)`: **{_fmt_band(alt_oracle_stats)}**")
    lines.append("")
    lines.append(
        f"## Check 3 (Break Stratification, {args.num_resamples} resamples/seed) & "
        f"Check 4 (Vary Heldout Seed, K={args.num_heldout} fresh heldout sets)"
    )
    lines.append(
        f"- Fresh i.i.d. baseline across the {args.num_heldout} alternative heldout sets: "
        f"**{_fmt_band(alt_iid_stats)}**"
    )
    lines.append("")
    lines.append(
        "| Method | Config | Seeds | Original W2 (12345) | Multinomial-Resampled W2 (Check 3) | "
        f"Multi-Heldout W2 (K={args.num_heldout}) | Gap to Stratified Oracle |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")

    for method in args.methods:
        seed_samples = _load_method_samples(exp_dir, method)
        if not seed_samples:
            continue
        print(
            f"[Exp {args.exp}] Evaluating {short_name(method)} ({method}, {len(seed_samples)} seeds)...",
            flush=True,
        )

        orig_w2s: list[float] = []
        resamp_seed_means: list[float] = []
        alt_seed_means: list[float] = []

        for _, q in seed_samples:
            orig_w2s.append(compute_w2(q, heldout_data))

            if args.num_resamples > 0:
                r_vals = [
                    compute_w2(multinomial_resample_by_mode(q, dist, rng), heldout_data)
                    for _ in range(args.num_resamples)
                ]
                resamp_seed_means.append(float(np.mean(r_vals)))

            a_vals = [compute_w2(q, h) for h in alt_heldouts]
            alt_seed_means.append(float(np.mean(a_vals)))

        orig_st = _stats(orig_w2s)
        alt_st = _stats(alt_seed_means)
        gap_mean = alt_st["mean"] - alt_oracle_stats["mean"]

        if resamp_seed_means:
            resamp_st: dict[str, float] | None = _stats(resamp_seed_means)
            resamp_str = f"{resamp_st['mean']:.4f} ± {resamp_st['std']:.4f}"
        else:
            resamp_st = None
            resamp_str = "—"

        methods_payload[method] = {
            "short_name": short_name(method),
            "n_seeds": len(seed_samples),
            "orig_w2": orig_st,
            "resamp_w2": resamp_st,
            "multi_heldout_w2": alt_st,
            "gap_to_oracle": gap_mean,
            "gap_to_oracle_fixed": orig_st["mean"] - oracle_stats["mean"],
        }

        lines.append(
            f"| `{short_name(method)}` | `{method}` | {len(seed_samples)} | "
            f"{orig_st['mean']:.4f} ± {orig_st['std']:.4f} | {resamp_str} | "
            f"{alt_st['mean']:.4f} ± {alt_st['std']:.4f} | {gap_mean:+.4f} |"
        )

    report = "\n".join(lines) + "\n"
    print("\n" + report, flush=True)

    if exp_dir.exists():
        md_path = exp_dir / "null_floor_checks.md"
        json_path = exp_dir / "null_floor_checks.json"
        md_path.write_text(report, encoding="utf-8")
        payload = {
            "exp": args.exp,
            "cal_floor": cal_floor,
            "eval_seed": eval_seed,
            "eval_samples": eval_samples,
            "heldout_metrics": heldout_metrics,
            "mc_iid_ref": mc_stats,
            "stratified_oracle_fixed": oracle_stats,
            "stratified_oracle_multi": alt_oracle_stats,
            "alt_iid_ref": alt_iid_stats,
            "num_heldout": args.num_heldout,
            "methods": methods_payload,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved report to: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
