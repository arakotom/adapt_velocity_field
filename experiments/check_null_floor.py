#!/usr/bin/env python3
"""Run the 4 diagnostic checks explaining why generator W2 can sit below the 2-sample i.i.d. floor.

Checks (no retraining required):
  1. Monte Carlo i.i.d. reference level: W2(fresh i.i.d. 2048, heldout_data) over R draws (mean + 5-95% band).
  2. Stratified oracle: exact round(N * w_k) samples per mode vs. heldout_data.
  3. Break stratification: multinomial-resample saved generator outputs (samples_pct100.npy) by mode label.
  4. Vary heldout seed: evaluate saved generator outputs against K fresh heldout draws.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.diagnostics import compute_mode_metrics, compute_w2
from src.distributions import GaussianMixtureDistribution, build_distribution


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the 4 null-floor diagnostic checks on saved experiment outputs."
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
        default=[
            "vsnr_schedule_nosinkhorn_wide",
            "vsnr_gated_drifting_centered",
            "vsnr_gated_drifting_anchored",
            "imq_wide",
        ],
        help="Methods to include in checks 3 & 4.",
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
        default=20,
        help="Multinomial resamples per seed for Check 3 (default: 20).",
    )
    parser.add_argument(
        "--num-heldout",
        type=int,
        default=5,
        help="Number of alternative heldout draws for Check 4 (default: 5).",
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


def _fmt_band(vals: list[float] | np.ndarray) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    p5, p95 = np.percentile(arr, [5, 95])
    return f"{mean:.4f} ± {std:.4f}  [5-95%: {p5:.4f}, {p95:.4f}]"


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

    # Exact heldout_data used during training evaluation (train.py lines 209-212).
    heldout_gen = torch.Generator(device="cpu").manual_seed(eval_seed)
    heldout_data = dist.sample(eval_samples, generator=heldout_gen, device="cpu", dtype=torch.float32)
    heldout_metrics = compute_mode_metrics(heldout_data, dist)

    cal_path = args.output_dir / "calibration" / f"{args.exp}.json"
    cal_floor = float("nan")
    if cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
        cal_floor = float(cal_data.get("w2_null_mean", float("nan")))

    rng = torch.Generator(device="cpu").manual_seed(args.seed)

    lines: list[str] = []
    lines.append(f"# Experiment {args.exp} — Null Floor Diagnostic Checks")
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

    # Check 1: MC i.i.d. reference level against heldout_data
    mc_w2s: list[float] = []
    for _ in range(args.num_mc):
        fresh = dist.sample(eval_samples, generator=rng, device="cpu", dtype=torch.float32)
        mc_w2s.append(compute_w2(fresh, heldout_data))

    lines.append(f"## Check 1: Monte Carlo i.i.d. Reference vs. Fixed `heldout_data` (R={args.num_mc})")
    lines.append(f"- `W2(fresh i.i.d., heldout_data)`: **{_fmt_band(mc_w2s)}**")
    lines.append("")

    # Check 2: Stratified oracle against heldout_data
    oracle_w2s: list[float] = []
    for _ in range(args.num_oracle):
        strat = sample_stratified(dist, eval_samples, generator=rng)
        oracle_w2s.append(compute_w2(strat, heldout_data))

    lines.append(f"## Check 2: Stratified Oracle vs. Fixed `heldout_data` (R={args.num_oracle})")
    lines.append(f"- `W2(stratified oracle, heldout_data)`: **{_fmt_band(oracle_w2s)}**")
    lines.append("")

    # Check 3 & 4: Method-level checks on saved samples_pct100.npy
    exp_dir = args.output_dir / args.exp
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

    lines.append(
        f"## Check 3 (Break Stratification, {args.num_resamples} resamples/seed) & "
        f"Check 4 (Vary Heldout Seed, K={args.num_heldout} fresh heldout sets)"
    )
    lines.append(
        f"- Fresh i.i.d. baseline across the {args.num_heldout} alternative heldout sets: "
        f"**{_fmt_band(alt_iid_w2s)}**"
    )
    lines.append("")
    lines.append(
        "| Method | Seeds | Original W2 (seed 12345) | Multinomial-Resampled W2 (Check 3) | "
        f"W2 across {args.num_heldout} Fresh Heldouts (Check 4) |"
    )
    lines.append("| --- | --- | --- | --- | --- |")

    for method in args.methods:
        seed_samples = _load_method_samples(exp_dir, method)
        if not seed_samples:
            continue

        orig_w2s: list[float] = []
        resamp_seed_means: list[float] = []
        alt_seed_means: list[float] = []

        for _, q in seed_samples:
            orig_w2s.append(compute_w2(q, heldout_data))

            r_vals = [
                compute_w2(multinomial_resample_by_mode(q, dist, rng), heldout_data)
                for _ in range(args.num_resamples)
            ]
            resamp_seed_means.append(float(np.mean(r_vals)))

            a_vals = [compute_w2(q, h) for h in alt_heldouts]
            alt_seed_means.append(float(np.mean(a_vals)))

        def _ms(v: list[float]) -> str:
            arr = np.asarray(v, dtype=np.float64)
            sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            return f"{float(arr.mean()):.4f} ± {sd:.4f}"

        lines.append(
            f"| `{method}` | {len(seed_samples)} | {_ms(orig_w2s)} | "
            f"{_ms(resamp_seed_means)} | {_ms(alt_seed_means)} |"
        )

    report = "\n".join(lines) + "\n"
    print("\n" + report)

    out_path = exp_dir / "null_floor_checks.md"
    if exp_dir.exists():
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
