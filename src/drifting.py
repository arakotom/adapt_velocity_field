"""Drifting loss, global drift normalization, and single training step (Spec §1.2, §1.6, §2.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from src.combiners import Combiner, CombinerResult
from src.generator import EMAGenerator


def normalize_drift(
    drift: Tensor,
    mode: Literal["calibrated", "rms", "raw"],
    *,
    raw_drift: Tensor | None = None,
) -> Tensor:
    """Apply global drift normalization before the drifting loss (Spec §1.6, §2.3).

    - ``calibrated``: keep the combiner output in noise-floor units.
    - ``rms``: divide the combined drift by its batch RMS (direction kept, magnitude = 1).
    - ``raw``: use physical unscaled units (when ``raw_drift`` is provided by a single field).
    """
    if mode == "calibrated":
        return drift
    if mode == "rms":
        rms = torch.sqrt((drift * drift).sum(dim=-1).mean().clamp_min(0.0)) + 1e-12
        return drift / rms
    if mode == "raw":
        return raw_drift if raw_drift is not None else drift
    raise ValueError(f"Unknown drift_norm mode: {mode!r}")


def drifting_loss(x: Tensor, drift: Tensor, eta: float) -> Tensor:
    """Drifting regression loss with frozen target ``sg(x + eta * V)`` (Spec §1.2, §2.3).

    Equation (Spec §1.2):
        ``L(theta) = E_eps[ || f_theta(eps) - sg(f_theta(eps) + eta * V(f_theta(eps))) ||_2^2 ]``.
    Gradient (Spec §1.3):
        ``grad_theta L = -(2 * eta / N) * sum_i J_i^T V(x_i)``.
    """
    target = (x + eta * drift).detach()
    return ((x - target) ** 2).sum(dim=-1).mean()


@dataclass
class StepOutput:
    """Per-iteration outputs returned by ``drifting_train_step`` for logging."""

    loss: float
    drift_rms: float
    combiner_result: CombinerResult


def drifting_train_step(
    generator: nn.Module,
    ema: EMAGenerator,
    optimizer: torch.optim.Optimizer,
    combiner: Combiner,
    noise_batch: Tensor,
    data_batch: Tensor,
    *,
    eta: float,
    drift_norm: Literal["calibrated", "rms", "raw"],
    grad_clip_norm: float | None,
    iteration: int,
    total_iterations: int,
) -> StepOutput:
    """Execute one drifting training step (Spec §1.2, §2.3)."""
    generator.train()
    optimizer.zero_grad(set_to_none=True)

    x = generator(noise_batch)
    with torch.no_grad():
        comb = combiner.combine(
            x.detach(),
            x.detach(),
            data_batch.detach(),
            iteration=iteration,
            total_iterations=total_iterations,
            query_is_model=True,
            update_state=True,
        )
        drift = normalize_drift(
            comb.velocity,
            mode=drift_norm,
            raw_drift=comb.raw_velocity,
        )
        drift_rms = float(
            torch.sqrt((drift * drift).sum(dim=-1).mean().clamp_min(0.0)).item()
        )

    loss = drifting_loss(x, drift, eta=eta)
    loss.backward()
    if grad_clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=float(grad_clip_norm))
    optimizer.step()
    ema.update(generator)

    return StepOutput(
        loss=float(loss.item()),
        drift_rms=drift_rms,
        combiner_result=comb,
    )
