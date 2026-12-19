"""Evaluation metrics and diagnostics for drifting models (Spec §2.2, §2.3, §2.7)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import numpy as np
import ot
import torch
from torch import Tensor

from src.distributions import GaussianMixtureDistribution
from src.fields.base import Field, pairwise_sq_dist

if TYPE_CHECKING:
    from src.calibration import FieldCalibration


def compute_w2(
    samples_q: Tensor,
    samples_p: Tensor,
    *,
    num_iter_max: int = 1_000_000,
) -> float:
    """Compute exact 2-Wasserstein distance ``W_2(q, p)`` via ``ot.emd2`` (Spec §2.2, §2.3).

    Uses squared Euclidean cost ``||x_i - y_j||_2^2`` and returns ``sqrt(max(0, W_2^2))``.
    """
    q_det = samples_q.detach()
    p_det = samples_p.detach()
    n, m = q_det.shape[0], p_det.shape[0]

    cost_sq = pairwise_sq_dist(q_det, p_det).cpu().numpy().astype(np.float64, copy=False)
    a = np.full(n, 1.0 / n, dtype=np.float64)
    b = np.full(m, 1.0 / m, dtype=np.float64)

    w2_sq = float(ot.emd2(a, b, cost_sq, numItermax=num_iter_max))
    return math.sqrt(max(0.0, w2_sq))


def compute_mode_metrics(
    samples: Tensor,
    dist: GaussianMixtureDistribution,
) -> dict[str, float]:
    """Compute mode mass KL, 3-sigma coverage, satellite mass, and variance ratio (Spec §2.3).

    - Mode assignment: nearest mode center in the 2D circle plane ``(x_1, x_2)``.
    - Mode mass KL: ``D_KL(hat_p_mode || p_mode^*)`` with ``0 log 0 = 0``.
    - Within-mode variance ratio: average per-coordinate empirical variance in ``(x_1, x_2)``
      around each populated mode's sample mean, divided by ``sigma_mode^2`` (target = 1.0).
    - Satellite mass: fraction of samples assigned to satellite modes (NaN if no satellite).
    """
    x_det = samples.detach()
    n = x_det.shape[0]
    mode_ids, dists_2d = dist.nearest_mode(x_det)

    # Empirical mode probabilities.
    counts = torch.bincount(mode_ids, minlength=dist.num_modes).to(dtype=torch.float64)
    p_hat = counts / float(n)
    p_true = dist.weights.to(device=p_hat.device, dtype=torch.float64)

    nonzero = p_hat > 0
    mode_kl = float(
        (p_hat[nonzero] * torch.log(p_hat[nonzero] / p_true[nonzero])).sum().item()
    )

    within_3sigma = float((dists_2d <= (3.0 * dist.sigma_mode)).to(torch.float64).mean().item())

    if dist.has_satellite:
        sat_mask = torch.zeros(n, dtype=torch.bool, device=x_det.device)
        for idx in dist.satellite_indices:
            sat_mask |= mode_ids == idx
        satellite_mass = float(sat_mask.to(torch.float64).mean().item())
    else:
        satellite_mass = float("nan")

    # Within-mode variance ratio: 2D circle plane for Gaussian mixtures, full dim for empirical PCA.
    is_empirical = bool(getattr(dist, "is_empirical", False))
    samples_var = x_det.to(dtype=torch.float64) if is_empirical else x_det[:, :2].to(dtype=torch.float64)
    var_dim = float(samples_var.shape[1])
    mode_vars: list[float] = []
    for k in range(dist.num_modes):
        mask = mode_ids == k
        count_k = int(mask.sum().item())
        if count_k >= 2:
            pts = samples_var[mask]
            centered = pts - pts.mean(dim=0, keepdim=True)
            var_k = float((centered * centered).sum().item() / (var_dim * (count_k - 1)))
            mode_vars.append(var_k)

    target_var = dist.sigma_mode * dist.sigma_mode
    if mode_vars:
        variance_ratio = float(sum(mode_vars) / len(mode_vars)) / target_var
    else:
        variance_ratio = float("nan")

    return {
        "mode_kl": mode_kl,
        "within_3sigma_frac": within_3sigma,
        "satellite_mass": satellite_mass,
        "variance_ratio": variance_ratio,
    }


@torch.no_grad()
def compute_calibrated_discrepancies(
    samples_q: Tensor,
    samples_p: Tensor,
    fields: list[Field],
    calibrations: dict[str, FieldCalibration],
    *,
    block_size: int = 512,
) -> dict[str, float]:
    """Evaluate raw and null-calibrated discrepancies ``Z_k`` on matched-size blocks (Spec §2.3, H4).

    Evaluates each field over non-overlapping blocks of size ``block_size`` (matching the
    calibration batch size so ``mu_null`` and ``sigma_null`` stay statistically consistent).
    """
    q_det = samples_q.detach()
    p_det = samples_p.detach()
    n_total = min(q_det.shape[0], p_det.shape[0])
    num_blocks = max(1, n_total // block_size)

    metrics: dict[str, float] = {}
    for field in fields:
        if not field.has_discrepancy:
            metrics[f"D_eval_{field.name}"] = float("nan")
            metrics[f"Z_eval_{field.name}"] = float("nan")
            continue

        vals: list[float] = []
        for b in range(num_blocks):
            start = b * block_size
            end = min(start + block_size, n_total)
            vals.append(float(field.value(q_det[start:end], p_det[start:end]).item()))

        mean_val = float(sum(vals) / len(vals))
        metrics[f"D_eval_{field.name}"] = mean_val

        cal = calibrations.get(field.name)
        if cal is not None and cal.mu_null is not None and cal.sigma_null is not None:
            metrics[f"Z_eval_{field.name}"] = (mean_val - cal.mu_null) / max(
                cal.sigma_null, 1e-12
            )
        else:
            metrics[f"Z_eval_{field.name}"] = float("nan")
    return metrics


def compute_curl_2d(
    drift_fn: Callable[[Tensor], Tensor],
    query: Tensor,
) -> float:
    """Compute exact 2D curl-to-gradient energy ratio via ``torch.func.jacrev`` (Spec §2.2).

    Formula:
        ``rho_curl = E[||J - J^T||_F^2] / (E[||J + J^T||_F^2] + 1e-12)``.
    For conservative gradient fields ``J = J^T``, so ``rho_curl == 0``.
    """
    if query.shape[1] != 2:
        raise ValueError(f"compute_curl_2d requires 2D inputs, got dim={query.shape[1]}")

    def single_point_fn(x_single: Tensor) -> Tensor:
        return drift_fn(x_single.unsqueeze(0)).squeeze(0)

    jac = torch.func.vmap(torch.func.jacrev(single_point_fn))(query.detach())  # [Q, 2, 2]
    antisym = jac - jac.transpose(-1, -2)
    sym = jac + jac.transpose(-1, -2)
    curl_energy = (antisym * antisym).sum(dim=(-1, -2)).mean()
    grad_energy = (sym * sym).sum(dim=(-1, -2)).mean()
    return float((curl_energy / (grad_energy + 1e-12)).item())
