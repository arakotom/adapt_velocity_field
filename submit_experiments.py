#!/usr/bin/env python3
"""Submit adaptive velocity field experiments to a SLURM cluster."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


class ExperimentManager:
    def __init__(self, base_dir: str | None = None):
        self.base_dir = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parent
        self.slurm_script = self.base_dir / "slurm_expe.slurm"
        self.logs_dir = self.base_dir / "logs"
        self.job_ids: list[str] = []
        self.experiment_log: list[dict[str, Any]] = []

    def load_configs(
        self,
        exp: str,
        config_path: Path | None,
        methods_config_path: Path,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        exp_cfg_path = config_path or (self.base_dir / "configs" / f"exp_{exp.lower()}.json")
        with exp_cfg_path.open("r", encoding="utf-8") as fh:
            exp_cfg: dict[str, Any] = json.load(fh)
        with methods_config_path.open("r", encoding="utf-8") as fh:
            methods_cfg: dict[str, Any] = json.load(fh)
        return exp_cfg, methods_cfg

    def build_calibration_args(self, args: argparse.Namespace) -> list[str]:
        cal_args = [
            "experiments/calibrate.py",
            "--exp",
            args.exp,
        ]
        if args.config is not None:
            cal_args.extend(["--config", str(args.config)])
        if args.calibration is not None:
            cal_args.extend(["--output", str(args.calibration)])
        if args.device is not None:
            cal_args.extend(["--device", args.device])
        if args.ms_extra_softmax:
            cal_args.append("--ms_extra_softmax")
        return cal_args

    def build_train_jobs(self, args: argparse.Namespace) -> list[dict[str, Any]]:
        exp_cfg, methods_cfg = self.load_configs(
            args.exp, args.config, args.methods_config
        )

        methods = list(args.methods) if args.methods is not None else list(methods_cfg.keys())
        unknown = [m for m in methods if m not in methods_cfg]
        if unknown:
            raise KeyError(
                f"Unknown methods {unknown}; available: {sorted(methods_cfg.keys())}"
            )

        seeds = (
            list(args.seeds)
            if args.seeds is not None
            else [int(s) for s in exp_cfg["seeds"]]
        )

        jobs: list[dict[str, Any]] = []
        for method in methods:
            for seed in seeds:
                cli_args = [
                    "experiments/train.py",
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
                    cli_args.extend(["--config", str(args.config)])
                if args.calibration is not None:
                    cli_args.extend(["--calibration", str(args.calibration)])
                if args.drift_norm is not None:
                    cli_args.extend(["--drift_norm", args.drift_norm])
                if args.ms_extra_softmax:
                    cli_args.append("--ms_extra_softmax")
                if args.num_iterations is not None:
                    cli_args.extend(["--num_iterations", str(args.num_iterations)])
                if args.device is not None:
                    cli_args.extend(["--device", args.device])

                job_name = f"exp{args.exp}_{method}_s{seed}"
                jobs.append(
                    {
                        "exp": args.exp,
                        "method": method,
                        "seed": seed,
                        "job_name": job_name,
                        "cli_args": cli_args,
                    }
                )
        return jobs

    def submit_job(
        self,
        cli_args: list[str],
        slurm_job_name: str,
        dependency_job_id: str | None = None,
        dependency_job_ids: list[str] | None = None,
    ) -> str | None:
        """Submit a single job to SLURM via sbatch."""
        cmd = ["sbatch", "--job-name", slurm_job_name]
        deps: list[str] = []
        if dependency_job_id is not None:
            deps.append(dependency_job_id)
        if dependency_job_ids:
            deps.extend(dependency_job_ids)
        if deps:
            cmd.extend(["--dependency", "afterok:" + ":".join(deps)])
        cmd.append(str(self.slurm_script))
        cmd.extend(cli_args)

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(self.base_dir),
        )
        if result.returncode != 0:
            print(f"Error submitting job {slurm_job_name}:")
            print(result.stderr)
            return None

        return result.stdout.strip().split()[-1]

    def run_experiments(self, args: argparse.Namespace) -> None:
        if args.test:
            if args.methods is None:
                args.methods = ["energy"]
            if args.seeds is None:
                args.seeds = [0]
            args.max_jobs = 1

        jobs = self.build_train_jobs(args)
        if args.skip_existing:
            out_root = (
                args.output_dir
                if args.output_dir.is_absolute()
                else self.base_dir / args.output_dir
            )
            before = len(jobs)
            jobs = [
                j
                for j in jobs
                if not (
                    out_root / j["exp"] / j["method"] / f"seed{j['seed']}" / "checkpoint_final.pt"
                ).exists()
            ]
            skipped = before - len(jobs)
            if skipped:
                print(f"Skipping {skipped} already-completed jobs (found checkpoint_final.pt).")
        if args.max_jobs is not None:
            jobs = jobs[: args.max_jobs]

        cal_path = (
            args.calibration
            if args.calibration is not None
            else self.base_dir / args.output_dir / "calibration" / f"{args.exp}.json"
        )
        missing_cal_fields: list[str] = []
        if cal_path.exists() and not args.skip_calibration:
            try:
                _, methods_cfg = self.load_configs(args.exp, args.config, args.methods_config)
                cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                existing_fields = set(cal_data.get("fields", {}).keys())
                req_fields = {
                    f
                    for j in jobs
                    for f in methods_cfg[j["method"]].get("fields", [])
                }
                missing_cal_fields = sorted(req_fields - existing_fields)
            except Exception:
                missing_cal_fields = []
        if missing_cal_fields:
            print(
                f"Calibration {cal_path} is missing fields {missing_cal_fields}; "
                f"auto-submitting calibration refresh."
            )
        need_calibration = args.with_calibration or (
            not args.skip_calibration and (not cal_path.exists() or bool(missing_cal_fields))
        )

        if not args.dry_run:
            self.logs_dir.mkdir(parents=True, exist_ok=True)

        cal_job_id: str | None = None
        if need_calibration:
            cal_args = self.build_calibration_args(args)
            cal_name = f"cal_exp{args.exp}"
            if args.dry_run:
                print(f"[Calibration] {cal_name}:")
                print(f"  sbatch --job-name {cal_name} {self.slurm_script.name} {shlex.join(cal_args)}")
                cal_job_id = "<CAL_JOB_ID>"
            else:
                cal_job_id = self.submit_job(cal_args, cal_name)
                if cal_job_id is None:
                    raise RuntimeError("Calibration job submission failed; aborting training jobs.")
                self.job_ids.append(cal_job_id)
                self.experiment_log.append(
                    {
                        "type": "calibration",
                        "exp": args.exp,
                        "job_name": cal_name,
                        "job_id": cal_job_id,
                        "cli_args": cal_args,
                        "submitted_at": datetime.now().isoformat(),
                    }
                )
                print(f"Calibration job: {cal_name} (ID: {cal_job_id})")

        print(f"Submitting {len(jobs)} training jobs for Experiment {args.exp}...")
        print("=" * 80)

        train_job_ids: list[str] = []
        for idx, job in enumerate(jobs, start=1):
            if args.dry_run:
                dep_str = f" --dependency afterok:{cal_job_id}" if cal_job_id else ""
                print(
                    f"[{idx:02d}/{len(jobs):02d}] sbatch --job-name {job['job_name']}{dep_str} "
                    f"{self.slurm_script.name} {shlex.join(job['cli_args'])}"
                )
            else:
                job_id = self.submit_job(
                    job["cli_args"],
                    job["job_name"],
                    dependency_job_id=cal_job_id,
                )
                if job_id is not None:
                    self.job_ids.append(job_id)
                    train_job_ids.append(job_id)
                    self.experiment_log.append(
                        {
                            "type": "train",
                            "idx": idx,
                            "exp": job["exp"],
                            "method": job["method"],
                            "seed": job["seed"],
                            "job_name": job["job_name"],
                            "job_id": job_id,
                            "dependency": cal_job_id,
                            "cli_args": job["cli_args"],
                            "submitted_at": datetime.now().isoformat(),
                        }
                    )
                    dep_note = f" (after {cal_job_id})" if cal_job_id else ""
                    print(
                        f"Job {idx:02d}/{len(jobs):02d}: {job['job_name']} "
                        f"(ID: {job_id}){dep_note}"
                    )

        if args.build_results:
            if args.exp in ("H", "I", "J"):
                res_script = "experiments/eval_mnist_pca.py"
            elif args.exp in ("K", "L"):
                res_script = "experiments/ffhq_alae/eval_ffhq_alae.py"
            elif args.exp == "M":
                res_script = "experiments/aldp/eval_aldp.py"
            else:
                res_script = "experiments/build_results.py"
            res_args = [
                res_script,
                "--exps",
                args.exp,
                "--output-dir",
                str(args.output_dir),
            ]
            res_name = f"res_exp{args.exp}"
            if args.dry_run:
                dep_str = " --dependency afterok:<TRAIN_JOB_IDS>" if jobs else ""
                print(
                    f"[Results] sbatch --job-name {res_name}{dep_str} "
                    f"{self.slurm_script.name} {shlex.join(res_args)}"
                )
            else:
                res_id = self.submit_job(
                    res_args,
                    res_name,
                    dependency_job_ids=train_job_ids or None,
                )
                if res_id is not None:
                    self.job_ids.append(res_id)
                    self.experiment_log.append(
                        {
                            "type": "build_results",
                            "exp": args.exp,
                            "job_name": res_name,
                            "job_id": res_id,
                            "dependencies": train_job_ids,
                            "cli_args": res_args,
                            "submitted_at": datetime.now().isoformat(),
                        }
                    )
                    dep_note = f" (after {len(train_job_ids)} train jobs)" if train_job_ids else ""
                    print(f"Results job: {res_name} (ID: {res_id}){dep_note}")

        if not args.dry_run:
            self.save_experiment_log(args.exp)
            self.print_summary()

    def save_experiment_log(self, exp: str) -> None:
        log_path = self.base_dir / f"experiment_log_exp_{exp.lower()}.json"
        with log_path.open("w", encoding="utf-8") as fh:
            json.dump(self.experiment_log, fh, indent=2)
        print(f"\nExperiment log saved to {log_path}")

    def print_summary(self) -> None:
        print("\n" + "=" * 80)
        print(f"Submitted {len(self.job_ids)} jobs")
        print("=" * 80)
        print("\nMonitor jobs:")
        print("  squeue -u $USER")
        print("\nCancel all jobs:")
        print("  scancel -u $USER")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Submit adaptive velocity field experiments to SLURM (defaults to Exp B).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Preview Experiment B submission:
    python submit_experiments.py --dry-run

  Submit a single cluster test job (1 method, 1 seed):
    python submit_experiments.py --test

  Submit all methods & seeds for Experiment B (auto-submits calibration if missing):
    python submit_experiments.py

  Submit a subset of methods on Experiment B:
    python submit_experiments.py --methods energy imq sinkhorn_eps0.25 additive_sum snr_global_vel_tau3

  Submit only seed 0 for quick testing:
    python submit_experiments.py --seeds 0 --max-jobs 5
        """,
    )
    parser.add_argument(
        "--exp",
        type=str,
        default="B",
        choices=["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"],
        help="Experiment to run (default: B).",
    )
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
    parser.add_argument(
        "--methods-config",
        type=Path,
        default=Path("configs/methods.json"),
    )
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--drift-norm",
        type=str,
        default=None,
        choices=["calibrated", "rms", "raw"],
    )
    parser.add_argument("--ms-extra-softmax", action="store_true")
    parser.add_argument("--num-iterations", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--with-calibration",
        action="store_true",
        help="Force submitting calibration job even if calibration JSON already exists.",
    )
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="Never submit a calibration job (assume calibration JSON already exists).",
    )
    parser.add_argument(
        "--build-results",
        action="store_true",
        help="Chain a final experiments/build_results.py job via afterok once all training jobs finish.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip (method, seed) pairs that already have checkpoint_final.pt.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Cluster smoke test: submit only 1 training job (defaults to method 'energy', seed 0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print sbatch commands without submitting.",
    )
    parser.add_argument(
        "--max-jobs",
        type=int,
        default=None,
        help="Maximum number of training jobs to submit.",
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=None,
        help="Base directory (default: script directory).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manager = ExperimentManager(base_dir=args.base_dir)
    manager.run_experiments(args)


if __name__ == "__main__":
    main()
