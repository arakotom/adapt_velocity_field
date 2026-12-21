"""Train one one-step generator with a drifting field or combiner (Spec §2.3, §2.5)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from src.calibration import load_calibration
from src.combiners import (
    ConflictGuardCombiner,
    PotentialLSECombiner,
    SNRGlobalCombiner,
    VSNRHandoffCombiner,
    VSNRScheduleCombiner,
    build_combiner,
)
from src.diagnostics import (
    compute_calibrated_discrepancies,
    compute_curl_2d,
    compute_mode_metrics,
    compute_w2,
)
from src.distributions import build_distribution
from src.drifting import drifting_train_step
from src.fields import build_field
from src.generator import EMAGenerator, ResidualMLPGenerator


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


def _combiner_state(combiner: Any) -> dict[str, Any]:
    """Extract internal EMA state of a combiner for snapshot reproducibility."""
    target = combiner.base if isinstance(combiner, ConflictGuardCombiner) else combiner
    state: dict[str, Any] = {}
    if isinstance(target, SNRGlobalCombiner) and target._ema_weights is not None:
        state["ema_weights"] = list(target._ema_weights)
    elif isinstance(target, (VSNRScheduleCombiner, VSNRHandoffCombiner)) and target._ema_snrs is not None:
        state["ema_snrs"] = list(target._ema_snrs)
    elif isinstance(target, PotentialLSECombiner) and target._ema_prior is not None:
        state["ema_prior"] = list(target._ema_prior)
    return state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a one-step generator via multi-discrepancy drifting (v3 spec)."
    )
    parser.add_argument("--exp", type=str, required=True, choices=["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"])
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--methods_config", type=Path, default=Path("configs/methods.json"))
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--drift_norm",
        type=str,
        default=None,
        choices=["calibrated", "rms", "raw"],
        help="Override training.drift_norm from config JSON.",
    )
    parser.add_argument(
        "--ms_extra_softmax",
        action="store_true",
        help="Enable extra softmax normalization over generated samples for ms_* fields.",
    )
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--eta", type=float, default=None)
    parser.add_argument("--num_iterations", type=int, default=None)
    parser.add_argument("--compute_curl_2d", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


@torch.no_grad()
def _sample_ema_generator(
    ema: EMAGenerator,
    noise: Tensor,
    device: torch.device,
) -> Tensor:
    """Generate samples from the EMA generator in eval mode."""
    ema.model.eval()
    return ema.model(noise.to(device=device, dtype=torch.float32))


def main() -> None:
    args = parse_args()

    exp_cfg_path = args.config or Path("configs") / f"exp_{args.exp.lower()}.json"
    with exp_cfg_path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = json.load(fh)
    with args.methods_config.open("r", encoding="utf-8") as fh:
        methods_cfg: dict[str, Any] = json.load(fh)

    if args.method not in methods_cfg:
        raise KeyError(
            f"Unknown method {args.method!r}; available: {sorted(methods_cfg)}"
        )
    method_cfg = dict(methods_cfg[args.method])

    # Apply explicit CLI overrides to resolved config before saving.
    train_cfg = dict(cfg["training"])
    if args.drift_norm is not None:
        train_cfg["drift_norm"] = args.drift_norm
    if args.lr is not None:
        train_cfg["lr"] = float(args.lr)
    if args.eta is not None:
        train_cfg["eta"] = float(args.eta)
    if args.num_iterations is not None:
        train_cfg["num_iterations"] = int(args.num_iterations)
    if args.compute_curl_2d:
        train_cfg["compute_curl_2d"] = True
    if args.wandb:
        train_cfg["wandb_enabled"] = True
    if args.device is not None:
        train_cfg["device"] = args.device
    cfg["training"] = train_cfg

    fields_cfg = {k: dict(v) for k, v in cfg["fields"].items()}
    if args.ms_extra_softmax:
        for fname, fcfg in fields_cfg.items():
            if fname.startswith("ms_"):
                fcfg["extra_softmax"] = True
    cfg["fields"] = fields_cfg

    cal_path = args.calibration or (args.output_dir / "calibration" / f"{args.exp}.json")
    if not cal_path.exists():
        raise FileNotFoundError(
            f"Calibration file not found at {cal_path}. Run experiments/calibrate.py --exp {args.exp} first."
        )
    calibration = load_calibration(cal_path)

    device = resolve_device(str(train_cfg["device"]))
    dist = build_distribution(cfg["distribution"])

    # Seed before model creation so every method starts from identical generator weights for a seed.
    seed_everything(int(args.seed))
    gen_cfg = cfg["generator"]
    generator = ResidualMLPGenerator(
        noise_dim=int(gen_cfg["noise_dim"]),
        data_dim=int(gen_cfg["data_dim"]),
        num_blocks=int(gen_cfg["num_blocks"]),
        width=int(gen_cfg["width"]),
    ).to(device=device, dtype=torch.float32)
    ema = EMAGenerator(generator, decay=float(gen_cfg["ema_decay"]))
    optimizer = torch.optim.Adam(generator.parameters(), lr=float(train_cfg["lr"]))

    method_field_names: list[str] = list(method_cfg["fields"])
    method_fields = [build_field(name, fields_cfg) for name in method_field_names]
    combiner = build_combiner(method_cfg, method_fields, calibration.fields)

    # Discrepancy fields evaluated every eval_every iterations (for H4).
    eval_disc_names: list[str] = list(cfg["eval_discrepancy_fields"])
    for fname in method_field_names:
        if fname not in eval_disc_names:
            eval_disc_names.append(fname)
    eval_disc_fields = [build_field(name, fields_cfg) for name in eval_disc_names]

    # Prepare output directory and save resolved configuration (Spec §2.3, §2.7 rule 8).
    run_dir = args.output_dir / args.exp / args.method / f"seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_cfg = {
        "experiment": args.exp,
        "method": args.method,
        "seed": int(args.seed),
        "calibration_path": str(cal_path),
        "method_config": method_cfg,
        "config": cfg,
    }
    with (run_dir / "config_resolved.json").open("w", encoding="utf-8") as fh:
        json.dump(resolved_cfg, fh, indent=2)

    wandb_run = None
    if bool(train_cfg["wandb_enabled"]):
        import wandb  # optional dependency, off by default

        wandb_run = wandb.init(
            project=str(train_cfg["wandb_project"]),
            name=f"{args.exp}_{args.method}_seed{args.seed}",
            config=resolved_cfg,
        )

    # Dedicated RNGs guarantee identical held-out data and training batches across all methods.
    eval_samples = int(train_cfg["eval_samples"])
    eval_seed = int(train_cfg["eval_seed"])
    eval_data_gen = torch.Generator(device="cpu").manual_seed(eval_seed)
    sample_eval_fn = getattr(dist, "sample_eval", dist.sample)
    heldout_data = sample_eval_fn(
        eval_samples, generator=eval_data_gen, device=device, dtype=torch.float32
    )
    eval_noise_gen = torch.Generator(device="cpu").manual_seed(eval_seed + 1)
    eval_noise = torch.randn(
        (eval_samples, int(gen_cfg["noise_dim"])),
        generator=eval_noise_gen,
        dtype=torch.float32,
    )

    batch_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 100_000)

    num_iterations = int(train_cfg["num_iterations"])
    batch_size_model = int(train_cfg["batch_size_model"])
    batch_size_data = int(train_cfg["batch_size_data"])
    eval_every = int(train_cfg["eval_every"])
    eta = float(train_cfg["eta"])
    drift_norm = str(train_cfg["drift_norm"])
    grad_clip_norm = train_cfg["grad_clip_norm"]
    compute_curl = bool(train_cfg["compute_curl_2d"]) and (dist.dim == 2)

    sample_save_iters = {
        int(round(frac * num_iterations)): int(round(frac * 100))
        for frac in train_cfg["save_sample_fracs"]
    }
    ckpt_save_iters = {
        int(round(frac * num_iterations)): int(round(frac * 100))
        for frac in train_cfg["save_checkpoint_fracs"]
    }

    # CSV headers.
    train_fieldnames = [
        "iteration",
        "wall_clock_sec",
        "loss",
        "drift_rms",
        "conflict_guard_fired",
        "sinkhorn_iters",
        "sinkhorn_marginal_err",
    ]
    for fname in method_field_names:
        train_fieldnames.extend(
            [f"weight_{fname}", f"Z_{fname}", f"SNR_{fname}", f"share_{fname}"]
        )

    eval_fieldnames = [
        "iteration",
        "wall_clock_sec",
        "w2",
        "mode_kl",
        "within_3sigma_frac",
        "satellite_mass",
        "variance_ratio",
        "curl_2d",
    ]
    for fname in eval_disc_names:
        eval_fieldnames.extend([f"D_eval_{fname}", f"Z_eval_{fname}"])

    start_time = time.perf_counter()

    def run_evaluation(iteration: int, eval_writer: csv.DictWriter[str]) -> None:
        elapsed = time.perf_counter() - start_time
        samples_q = _sample_ema_generator(ema, eval_noise, device)
        w2_val = compute_w2(samples_q, heldout_data)
        mode_metrics = compute_mode_metrics(samples_q, dist)
        disc_metrics = compute_calibrated_discrepancies(
            samples_q,
            heldout_data,
            eval_disc_fields,
            calibration.fields,
            block_size=int(cfg["calibration"]["batch_size"]),
        )

        curl_val = float("nan")
        if compute_curl and all(f.has_potential for f in method_fields):
            # Evaluate exact 2D curl ratio on a 64-point subset at frozen combiner weights.
            q_sub = samples_q[:64].detach()
            m_sub = samples_q[:batch_size_model].detach()
            d_sub = heldout_data[:batch_size_data].detach()

            def _drift_fn(q_in: torch.Tensor) -> torch.Tensor:
                res = combiner.combine(
                    q_in,
                    m_sub,
                    d_sub,
                    iteration=iteration,
                    total_iterations=num_iterations,
                    query_is_model=False,
                    update_state=False,
                )
                return res.velocity

            curl_val = compute_curl_2d(_drift_fn, q_sub)

        row: dict[str, Any] = {
            "iteration": iteration,
            "wall_clock_sec": elapsed,
            "w2": w2_val,
            "mode_kl": mode_metrics["mode_kl"],
            "within_3sigma_frac": mode_metrics["within_3sigma_frac"],
            "satellite_mass": mode_metrics["satellite_mass"],
            "variance_ratio": mode_metrics["variance_ratio"],
            "curl_2d": curl_val,
        }
        row.update(disc_metrics)
        eval_writer.writerow(row)
        if wandb_run is not None:
            wandb_run.log({f"eval/{k}": v for k, v in row.items()}, step=iteration)

    def maybe_save_artifacts(iteration: int) -> None:
        if iteration in sample_save_iters:
            pct = sample_save_iters[iteration]
            samples_q = _sample_ema_generator(ema, eval_noise, device).cpu().numpy()
            np.save(run_dir / f"samples_pct{pct:03d}.npy", samples_q)
        if iteration in ckpt_save_iters:
            pct = ckpt_save_iters[iteration]
            torch.save(
                {
                    "iteration": iteration,
                    "ema_state_dict": ema.state_dict(),
                    "combiner_state": _combiner_state(combiner),
                },
                run_dir / f"heatmap_snapshot_pct{pct:03d}.pt",
            )

    with (
        (run_dir / "train_log.csv").open("w", newline="", encoding="utf-8") as train_fh,
        (run_dir / "eval_log.csv").open("w", newline="", encoding="utf-8") as eval_fh,
    ):
        train_writer = csv.DictWriter(train_fh, fieldnames=train_fieldnames)
        eval_writer = csv.DictWriter(eval_fh, fieldnames=eval_fieldnames)
        train_writer.writeheader()
        eval_writer.writeheader()

        # Initial evaluation & 0% sample snapshot.
        run_evaluation(0, eval_writer)
        eval_fh.flush()
        maybe_save_artifacts(0)

        for it in range(1, num_iterations + 1):
            noise_batch = torch.randn(
                (batch_size_model, int(gen_cfg["noise_dim"])),
                generator=batch_gen,
                dtype=torch.float32,
            ).to(device=device)
            data_batch = dist.sample(
                batch_size_data,
                generator=batch_gen,
                device=device,
                dtype=torch.float32,
            )

            step_out = drifting_train_step(
                generator,
                ema,
                optimizer,
                combiner,
                noise_batch,
                data_batch,
                eta=eta,
                drift_norm=drift_norm,  # type: ignore[arg-type]
                grad_clip_norm=grad_clip_norm,
                iteration=it - 1,
                total_iterations=num_iterations,
            )

            elapsed = time.perf_counter() - start_time
            comb = step_out.combiner_result
            row: dict[str, Any] = {
                "iteration": it,
                "wall_clock_sec": elapsed,
                "loss": step_out.loss,
                "drift_rms": step_out.drift_rms,
                "conflict_guard_fired": comb.conflict_guard_fired,
                "sinkhorn_iters": comb.field_info.get("sinkhorn_iters", float("nan")),
                "sinkhorn_marginal_err": comb.field_info.get(
                    "sinkhorn_marginal_err", float("nan")
                ),
            }
            for fname in method_field_names:
                row[f"weight_{fname}"] = comb.weights.get(fname, float("nan"))
                row[f"Z_{fname}"] = comb.z_scores.get(fname, float("nan"))
                row[f"SNR_{fname}"] = comb.snrs.get(fname, float("nan"))
                row[f"share_{fname}"] = comb.effective_shares.get(fname, float("nan"))
            train_writer.writerow(row)

            if it % eval_every == 0 or it == num_iterations:
                run_evaluation(it, eval_writer)
                train_fh.flush()
                eval_fh.flush()

            maybe_save_artifacts(it)

    torch.save(
        {
            "iteration": num_iterations,
            "generator_state_dict": generator.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "combiner_state": _combiner_state(combiner),
            "resolved_config": resolved_cfg,
        },
        run_dir / "checkpoint_final.pt",
    )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
