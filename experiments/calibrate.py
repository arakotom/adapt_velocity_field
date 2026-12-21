"""Estimate and save null-floor calibration constants for an experiment (Spec §1.6, §2.3)."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.calibration import (
    ExperimentCalibration,
    FieldCalibration,
    calibrate_field,
    estimate_w2_null_floor,
    save_calibration,
)
from src.distributions import build_distribution
from src.fields import build_field


def resolve_device(device_str: str) -> torch.device:
    """Resolve ``auto``, ``cpu``, or ``cuda`` into a ``torch.device``."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility (Spec §2.7 rule 8)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_experiment_config(exp: str, config_path: Path | None) -> dict[str, Any]:
    """Load experiment JSON from ``--config`` or default ``configs/exp_<exp>.json``."""
    path = config_path or Path("configs") / f"exp_{exp.lower()}.json"
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate velocity noise floor, scalar null floor, potential scale, and W2 floor."
    )
    parser.add_argument("--exp", type=str, required=True, choices=["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"])
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--num_pairs", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--ms_extra_softmax",
        action="store_true",
        help="Enable extra softmax over generated samples for kernel mean-shift fields.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.exp, args.config)
    cal_cfg = dict(cfg["calibration"])
    if args.num_pairs is not None:
        cal_cfg["num_pairs"] = int(args.num_pairs)
    seed = int(cal_cfg["seed"])
    seed_everything(seed)

    device = resolve_device(args.device or str(cfg["training"]["device"]))
    dist = build_distribution(cfg["distribution"])

    fields_cfg = dict(cfg["fields"])
    if args.ms_extra_softmax:
        for fname, fcfg in fields_cfg.items():
            if fname.startswith("ms_"):
                fcfg = dict(fcfg)
                fcfg["extra_softmax"] = True
                fields_cfg[fname] = fcfg

    print(
        f"Calibrating Experiment {args.exp} ({dist.name}, dim={dist.dim}) on {device} "
        f"with R={cal_cfg['num_pairs']} pairs of batch_size={cal_cfg['batch_size']}."
    )
    print(f"Target mode std sigma_mode = {dist.sigma_mode:.4f}")
    for fname, fcfg in fields_cfg.items():
        if fname.startswith("sinkhorn"):
            eps = float(fcfg["eps"])
            print(f"  {fname}: eps={eps}, blur sqrt(eps)={math.sqrt(eps):.4f}")

    field_cals: dict[str, FieldCalibration] = {}
    for fname in fields_cfg:
        field_obj = build_field(fname, fields_cfg)
        # Use Common Random Numbers (identical null pairs across fields) to eliminate
        # between-field relative Monte Carlo bias in sigma_v and snr_null_std.
        fcal = calibrate_field(
            field_obj,
            dist,
            num_pairs=int(cal_cfg["num_pairs"]),
            batch_size=int(cal_cfg["batch_size"]),
            seed=seed,
            device=device,
            dtype=torch.float32,
        )
        field_cals[fname] = fcal
        print(
            f"  {fname:18s} | sigma_v={fcal.sigma_v:.6e} | "
            f"snr_null={fcal.snr_null_mean:.4f}+/-{fcal.snr_null_std:.4f} | "
            f"mu_null={fcal.mu_null} | sigma_null={fcal.sigma_null} | s_psi={fcal.s_psi}"
        )

    w2_mean, w2_std = estimate_w2_null_floor(
        dist,
        eval_samples=int(cal_cfg["eval_samples"]),
        eval_pairs=int(cal_cfg["eval_pairs"]),
        seed=seed,
    )
    print(
        f"  W2 eval null floor (N={cal_cfg['eval_samples']}, {cal_cfg['eval_pairs']} pairs): "
        f"{w2_mean:.6f} +/- {w2_std:.6f}"
    )

    record = ExperimentCalibration(
        experiment=args.exp,
        num_pairs=int(cal_cfg["num_pairs"]),
        batch_size=int(cal_cfg["batch_size"]),
        eval_samples=int(cal_cfg["eval_samples"]),
        eval_pairs=int(cal_cfg["eval_pairs"]),
        seed=seed,
        w2_null_mean=w2_mean,
        w2_null_std=w2_std,
        fields=field_cals,
    )
    out_path = args.output or Path("outputs") / "calibration" / f"{args.exp}.json"
    save_calibration(record, out_path)
    print(f"Saved calibration to {out_path}")


if __name__ == "__main__":
    main()
