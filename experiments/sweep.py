"""Sweep driver looping experiments/train.py over the method matrix and seeds (Spec §2.5)."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a sweep of experiments/train.py across methods and seeds."
    )
    parser.add_argument("--exp", type=str, required=True, choices=["A", "B", "C", "D", "E"])
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset of method names from configs/methods.json (default: all methods).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="Random seeds to run (default: seeds list from experiment JSON).",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--methods_config", type=Path, default=Path("configs/methods.json"))
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--drift_norm",
        type=str,
        default=None,
        choices=["calibrated", "rms", "raw"],
    )
    parser.add_argument("--ms_extra_softmax", action="store_true")
    parser.add_argument("--num_iterations", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing them.",
    )
    return parser.parse_args()


def build_commands(args: argparse.Namespace) -> list[list[str]]:
    """Construct the exact list of ``train.py`` CLI invocations for the sweep."""
    exp_cfg_path = args.config or Path("configs") / f"exp_{args.exp.lower()}.json"
    with exp_cfg_path.open("r", encoding="utf-8") as fh:
        exp_cfg: dict[str, Any] = json.load(fh)
    with args.methods_config.open("r", encoding="utf-8") as fh:
        methods_cfg: dict[str, Any] = json.load(fh)

    methods = list(args.methods) if args.methods is not None else list(methods_cfg.keys())
    unknown = [m for m in methods if m not in methods_cfg]
    if unknown:
        raise KeyError(
            f"Unknown methods {unknown}; available: {sorted(methods_cfg.keys())}"
        )

    seeds = list(args.seeds) if args.seeds is not None else [int(s) for s in exp_cfg["seeds"]]

    train_script = str(Path(__file__).resolve().parent / "train.py")
    commands: list[list[str]] = []
    for method in methods:
        for seed in seeds:
            cmd = [
                sys.executable,
                train_script,
                "--exp",
                args.exp,
                "--method",
                method,
                "--seed",
                str(seed),
                "--methods_config",
                str(args.methods_config),
                "--output_dir",
                str(args.output_dir),
            ]
            if args.config is not None:
                cmd.extend(["--config", str(args.config)])
            if args.calibration is not None:
                cmd.extend(["--calibration", str(args.calibration)])
            if args.drift_norm is not None:
                cmd.extend(["--drift_norm", args.drift_norm])
            if args.ms_extra_softmax:
                cmd.append("--ms_extra_softmax")
            if args.num_iterations is not None:
                cmd.extend(["--num_iterations", str(args.num_iterations)])
            if args.device is not None:
                cmd.extend(["--device", args.device])
            commands.append(cmd)
    return commands


def main() -> None:
    args = parse_args()
    commands = build_commands(args)

    print(f"Planned {len(commands)} runs for Experiment {args.exp}:")
    for idx, cmd in enumerate(commands, start=1):
        print(f"  [{idx:02d}/{len(commands):02d}] {shlex.join(cmd)}")

    if args.dry_run:
        return

    for idx, cmd in enumerate(commands, start=1):
        print(f"\n>>> Running [{idx:02d}/{len(commands):02d}]: {shlex.join(cmd)}")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
