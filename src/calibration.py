"""Null-floor calibration of velocity scale, scalar discrepancy, and potential scale (Spec §1.6)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from src.diagnostics import compute_w2
from src.distributions import GaussianMixtureDistribution
from src.fields.base import Field


@dataclass(frozen=True)
class FieldCalibration:
    """Calibration statistics for a single drift field at ``q = p`` (Spec §1.6)."""

    sigma_v: float  # Primary velocity noise floor: sqrt(E[||v_k||_{L2(q)}^2])
    mu_null: float | None = None  # Scalar discrepancy null mean (for snr_global)
    sigma_null: float | None = None  # Scalar discrepancy null std (for snr_global)
    s_psi: float | None = None  # Null std of target-anchored potential (for potential_lse)
    snr_null_mean: float | None = None  # Null mean of batch RMS / sigma_v across calibration pairs
    snr_null_std: float | None = None  # Null std of batch RMS / sigma_v across calibration pairs


@dataclass(frozen=True)
class ExperimentCalibration:
    """Full calibration record written to ``outputs/calibration/<exp>.json`` (Spec §1.6, §2.3)."""

    experiment: str
    num_pairs: int
    batch_size: int
    eval_samples: int
    eval_pairs: int
    seed: int
    w2_null_mean: float
    w2_null_std: float
    fields: dict[str, FieldCalibration]

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration record to a JSON-compatible dictionary."""
        return {
            "experiment": self.experiment,
            "num_pairs": self.num_pairs,
            "batch_size": self.batch_size,
            "eval_samples": self.eval_samples,
            "eval_pairs": self.eval_pairs,
            "seed": self.seed,
            "w2_null_mean": self.w2_null_mean,
            "w2_null_std": self.w2_null_std,
            "fields": {name: asdict(cal) for name, cal in self.fields.items()},
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExperimentCalibration:
        """Deserialize calibration record from JSON."""
        fields = {
            name: FieldCalibration(**vals) for name, vals in payload["fields"].items()
        }
        return cls(
            experiment=str(payload["experiment"]),
            num_pairs=int(payload["num_pairs"]),
            batch_size=int(payload["batch_size"]),
            eval_samples=int(payload["eval_samples"]),
            eval_pairs=int(payload["eval_pairs"]),
            seed=int(payload["seed"]),
            w2_null_mean=float(payload["w2_null_mean"]),
            w2_null_std=float(payload["w2_null_std"]),
            fields=fields,
        )


def save_calibration(calibration: ExperimentCalibration, path: Path) -> None:
    """Write calibration JSON to disk, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(calibration.to_dict(), fh, indent=2)


def load_calibration(path: Path) -> ExperimentCalibration:
    """Load calibration JSON from disk."""
    with path.open("r", encoding="utf-8") as fh:
        return ExperimentCalibration.from_dict(json.load(fh))


@torch.no_grad()
def calibrate_field(
    field: Field,
    dist: GaussianMixtureDistribution,
    *,
    num_pairs: int = 32,
    batch_size: int = 512,
    seed: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> FieldCalibration:
    """Estimate velocity noise floor, scalar null floor, and potential scale at ``q = p`` (Spec §1.6).

    Draws ``num_pairs`` independent pairs of batches ``(x, y)`` from ``dist``, with ``x``
    playing the model batch and ``y`` playing the data batch.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    vel_msq_list: list[float] = []
    disc_vals: list[float] = []
    anchored_potentials: list[torch.Tensor] = []

    for _ in range(num_pairs):
        x = dist.sample(batch_size, generator=gen, device=device, dtype=dtype)
        y = dist.sample(batch_size, generator=gen, device=device, dtype=dtype)

        ev = field.evaluate_all(
            x,
            x,
            y,
            query_is_model=True,
            need_potential=field.has_potential,
            extra_query=y if field.has_potential else None,
            need_value=field.has_discrepancy,
        )

        # sigma_{v,k}^2 = E[(1/N) sum_i ||v_k(x_i)||^2] (Spec §1.6).
        vel_msq = float((ev.velocity * ev.velocity).sum(dim=-1).mean().item())
        vel_msq_list.append(vel_msq)

        if field.has_discrepancy and ev.value is not None:
            disc_vals.append(float(ev.value.item()))

        if field.has_potential and ev.potential is not None and ev.extra_potential is not None:
            # Target-anchored potential: tilde_psi(x) = psi(x) - E_{y~p}[psi(y)] (Spec §1.6).
            anchor_val = ev.extra_potential.mean()
            anchored_potentials.append((ev.potential - anchor_val).detach().cpu())

    sigma_v = math.sqrt(max(sum(vel_msq_list) / float(len(vel_msq_list)), 1e-24))
    snr_null_vals = torch.tensor(
        [math.sqrt(max(m, 1e-24)) / sigma_v for m in vel_msq_list],
        dtype=torch.float64,
    )
    snr_null_mean = float(snr_null_vals.mean().item())
    snr_null_std = max(
        float(snr_null_vals.std(unbiased=len(vel_msq_list) > 1).item()),
        1e-6,
    )

    mu_null: float | None = None
    sigma_null: float | None = None
    if disc_vals:
        vals_t = torch.tensor(disc_vals, dtype=torch.float64)
        mu_null = float(vals_t.mean().item())
        std_val = float(vals_t.std(unbiased=len(disc_vals) > 1).item())
        sigma_null = max(std_val, 1e-12)

    s_psi: float | None = None
    if anchored_potentials:
        pooled = torch.cat(anchored_potentials, dim=0).to(dtype=torch.float64)
        s_psi = max(float(pooled.std(unbiased=True).item()), 1e-12)

    return FieldCalibration(
        sigma_v=sigma_v,
        mu_null=mu_null,
        sigma_null=sigma_null,
        s_psi=s_psi,
        snr_null_mean=snr_null_mean,
        snr_null_std=snr_null_std,
    )


@torch.no_grad()
def estimate_w2_null_floor(
    dist: GaussianMixtureDistribution,
    *,
    eval_samples: int = 2048,
    eval_pairs: int = 16,
    seed: int = 0,
) -> tuple[float, float]:
    """Estimate null floor of ``W_2`` between independent ``eval_samples`` data draws (Spec §2.3)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 10_000)

    w2_vals: list[float] = []
    for _ in range(eval_pairs):
        y1 = dist.sample(eval_samples, generator=gen, device="cpu", dtype=torch.float32)
        y2 = dist.sample(eval_samples, generator=gen, device="cpu", dtype=torch.float32)
        w2_vals.append(compute_w2(y1, y2))

    vals_t = torch.tensor(w2_vals, dtype=torch.float64)
    mean_w2 = float(vals_t.mean().item())
    std_w2 = float(vals_t.std(unbiased=len(w2_vals) > 1).item()) if len(w2_vals) > 1 else 0.0
    return mean_w2, std_w2
