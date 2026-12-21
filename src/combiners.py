"""Drift-field combination operators (Spec §1.7, §2.2, §2.5)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor

from src.calibration import FieldCalibration
from src.fields.base import Field


@dataclass
class CombinerResult:
    """Output and per-step telemetry of a drift-field combiner (Spec §1.6, §1.7, §2.3)."""

    velocity: Tensor  # [Q, d], combined drift in calibrated units (before global drift_norm)
    raw_velocity: Tensor | None  # [Q, d], unscaled physical drift (defined for single fields)
    weights: dict[str, float]  # scalar/mean mixture weights alpha_k or mean w_k
    z_scores: dict[str, float]  # scalar discrepancy Z_k (NaN if not computed/applicable)
    snrs: dict[str, float]  # velocity SNR_k = ||v_k||_{L2} / sigma_{v,k}
    effective_shares: dict[str, float]  # E_x[||c_k(x)|| / sum_j ||c_j(x)||]
    pointwise_weights: Tensor  # [Q, K] mixture weights per query (for Exp C heatmaps)
    pointwise_shares: Tensor  # [Q, K] effective shares per query (for Exp C heatmaps)
    conflict_guard_fired: int = 0
    field_info: dict[str, float] = field(default_factory=dict)
    field_velocities: dict[str, Tensor] = field(default_factory=dict)


def _rms_norm(v: Tensor) -> float:
    """Compute batch L2 RMS ``sqrt((1/Q) sum_i ||v_i||_2^2)``."""
    return float(torch.sqrt((v * v).sum(dim=-1).mean().clamp_min(0.0)).item())


def _compute_effective_shares(
    contributions: list[Tensor],
    field_names: list[str],
) -> tuple[dict[str, float], Tensor]:
    """Compute per-point and batch-mean effective shares (Spec §1.6).

    ``s_k(x) = ||c_k(x)||_2 / (sum_j ||c_j(x)||_2 + 1e-12)`` where ``c_k(x)`` is
    field ``k``'s additive vector contribution to the combined drift before global
    drift normalization.
    """
    norms = torch.stack(
        [torch.linalg.vector_norm(c.detach(), dim=-1) for c in contributions],
        dim=-1,
    )  # [Q, K]
    denom = norms.sum(dim=-1, keepdim=True) + 1e-12
    pointwise = norms / denom  # [Q, K]
    mean_shares = pointwise.mean(dim=0)
    shares_dict = {
        name: float(mean_shares[i].item()) for i, name in enumerate(field_names)
    }
    return shares_dict, pointwise


def _merge_field_info(fields: list[Field]) -> dict[str, float]:
    """Collect diagnostic metadata (e.g. Sinkhorn iterations and error) from fields."""
    merged: dict[str, float] = {}
    for f in fields:
        for k, v in f.last_info.items():
            merged[k] = v
    return merged


class Combiner(ABC):
    """Abstract base class for drift-field combiners (Spec §1.7)."""

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
    ) -> None:
        self.fields = fields
        self.calibrations = calibrations

    @property
    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]

    @abstractmethod
    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        """Compute combined drift and telemetry (Spec §1.6, §1.7)."""

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Evaluate the combined scalar potential ``Psi(query)`` for conservative combiners."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not define a combined scalar potential."
        )


class SingleFieldCombiner(Combiner):
    """Single-field passthrough calibrated by ``sigma_v`` (Spec §1.6, §2.5)."""

    def __init__(
        self,
        field_obj: Field,
        calibrations: dict[str, FieldCalibration],
    ) -> None:
        super().__init__([field_obj], calibrations)
        self.field = field_obj

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del iteration, total_iterations, update_state
        cal = self.calibrations[self.field.name]
        ev = self.field.evaluate_all(
            query,
            model_samples,
            data_samples,
            query_is_model=query_is_model,
            need_potential=False,
            need_value=self.field.has_discrepancy,
        )
        v_raw = ev.velocity
        v_cal = v_raw / cal.sigma_v
        snr = _rms_norm(v_raw) / cal.sigma_v

        if (
            self.field.has_discrepancy
            and ev.value is not None
            and cal.mu_null is not None
            and cal.sigma_null is not None
        ):
            z_val = (float(ev.value.item()) - cal.mu_null) / max(cal.sigma_null, 1e-12)
        else:
            z_val = float("nan")

        ones = torch.ones((query.shape[0], 1), device=query.device, dtype=query.dtype)
        return CombinerResult(
            velocity=v_cal,
            raw_velocity=v_raw,
            weights={self.field.name: 1.0},
            z_scores={self.field.name: z_val},
            snrs={self.field.name: snr},
            effective_shares={self.field.name: 1.0},
            pointwise_weights=ones,
            pointwise_shares=ones,
            field_info=_merge_field_info(self.fields),
        )

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        cal = self.calibrations[self.field.name]
        return (
            self.field.potential(
                query, model_samples, data_samples, query_is_model=query_is_model
            )
            / cal.sigma_v
        )


class AdditiveSumCombiner(Combiner):
    """O3. Fixed calibrated sum ``V = (1/K) sum_k v_k / sigma_{v,k}`` (Spec §1.7)."""

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
    ) -> None:
        super().__init__(fields, calibrations)
        self.lam = 1.0 / float(len(fields))

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del iteration, total_iterations, update_state
        contributions: list[Tensor] = []
        field_vels: dict[str, Tensor] = {}
        z_scores: dict[str, float] = {}
        snrs: dict[str, float] = {}

        for f in self.fields:
            cal = self.calibrations[f.name]
            ev = f.evaluate_all(
                query,
                model_samples,
                data_samples,
                query_is_model=query_is_model,
                need_potential=False,
                need_value=f.has_discrepancy,
            )
            field_vels[f.name] = ev.velocity
            v_tilde = ev.velocity / cal.sigma_v
            contributions.append(self.lam * v_tilde)
            snrs[f.name] = _rms_norm(ev.velocity) / cal.sigma_v
            if (
                f.has_discrepancy
                and ev.value is not None
                and cal.mu_null is not None
                and cal.sigma_null is not None
            ):
                z_scores[f.name] = (float(ev.value.item()) - cal.mu_null) / max(
                    cal.sigma_null, 1e-12
                )
            else:
                z_scores[f.name] = float("nan")

        total_v = sum(contributions[1:], contributions[0])
        shares_dict, pw_shares = _compute_effective_shares(contributions, self.field_names)
        pw_weights = torch.full(
            (query.shape[0], len(self.fields)),
            self.lam,
            device=query.device,
            dtype=query.dtype,
        )
        return CombinerResult(
            velocity=total_v,
            raw_velocity=None,
            weights={name: self.lam for name in self.field_names},
            z_scores=z_scores,
            snrs=snrs,
            effective_shares=shares_dict,
            pointwise_weights=pw_weights,
            pointwise_shares=pw_shares,
            field_info=_merge_field_info(self.fields),
            field_velocities=field_vels,
        )

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Combined potential ``sum_k (1/K) * psi_k(x) / sigma_{v,k}`` (Spec §1.7 O3, Test 6)."""
        total = torch.zeros(query.shape[0], device=query.device, dtype=query.dtype)
        for f in self.fields:
            cal = self.calibrations[f.name]
            psi = f.potential(
                query, model_samples, data_samples, query_is_model=query_is_model
            )
            total = total + self.lam * (psi / cal.sigma_v)
        return total


class SNRGlobalCombiner(Combiner):
    """O1. Global SNR-softmax ``V = sum_k alpha_k v_k / s_k`` with ``alpha = softmax(Z / tau)`` (Spec §1.7)."""

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
        *,
        scale_mode: Literal["null", "vel"] = "null",
        tau: float = 1.0,
        ema_decay: float = 0.9,
    ) -> None:
        super().__init__(fields, calibrations)
        if scale_mode not in ("null", "vel"):
            raise ValueError(f"scale_mode must be 'null' or 'vel', got {scale_mode!r}")
        self.scale_mode = scale_mode
        self.tau = float(tau)
        self.ema_decay = float(ema_decay)
        self._ema_weights: list[float] | None = None

    def _scale_for(self, field_name: str) -> float:
        cal = self.calibrations[field_name]
        if self.scale_mode == "vel":
            return cal.sigma_v
        if cal.sigma_null is None:
            raise ValueError(f"Field {field_name!r} has no sigma_null calibration.")
        return max(cal.sigma_null, 1e-12)

    @property
    def current_weights(self) -> list[float]:
        """Current EMA-smoothed simplex weights ``alpha_k`` (uniform before first update)."""
        if self._ema_weights is None:
            k = len(self.fields)
            return [1.0 / float(k)] * k
        return list(self._ema_weights)

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del iteration, total_iterations
        evals = []
        z_list: list[float] = []
        z_scores: dict[str, float] = {}
        snrs: dict[str, float] = {}

        for f in self.fields:
            cal = self.calibrations[f.name]
            ev = f.evaluate_all(
                query,
                model_samples,
                data_samples,
                query_is_model=query_is_model,
                need_potential=False,
                need_value=True,
            )
            evals.append(ev)
            snrs[f.name] = _rms_norm(ev.velocity) / cal.sigma_v
            assert ev.value is not None and cal.mu_null is not None and cal.sigma_null is not None
            z_k = (float(ev.value.item()) - cal.mu_null) / max(cal.sigma_null, 1e-12)
            z_list.append(z_k)
            z_scores[f.name] = z_k

        if update_state or self._ema_weights is None:
            logits = torch.tensor(z_list, dtype=torch.float64) / self.tau
            raw_alpha = torch.softmax(logits, dim=0).tolist()
            if self._ema_weights is None:
                weights = [float(a) for a in raw_alpha]
            else:
                weights = [
                    self.ema_decay * prev + (1.0 - self.ema_decay) * float(curr)
                    for prev, curr in zip(self._ema_weights, raw_alpha)
                ]
            if update_state:
                self._ema_weights = weights
        else:
            weights = list(self._ema_weights)

        contributions: list[Tensor] = []
        for f, ev, alpha_k in zip(self.fields, evals, weights):
            s_k = self._scale_for(f.name)
            contributions.append(alpha_k * (ev.velocity / s_k))

        total_v = sum(contributions[1:], contributions[0])
        shares_dict, pw_shares = _compute_effective_shares(contributions, self.field_names)
        pw_weights = torch.tensor(
            weights, device=query.device, dtype=query.dtype
        ).unsqueeze(0).expand(query.shape[0], -1)

        return CombinerResult(
            velocity=total_v,
            raw_velocity=None,
            weights={name: w for name, w in zip(self.field_names, weights)},
            z_scores=z_scores,
            snrs=snrs,
            effective_shares=shares_dict,
            pointwise_weights=pw_weights,
            pointwise_shares=pw_shares,
            field_info=_merge_field_info(self.fields),
            field_velocities={f.name: ev.velocity for f, ev in zip(self.fields, evals)},
        )

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Frozen-weight potential ``sum_k alpha_k * psi_k(x) / s_k`` (Spec §1.7 O1, Test 6)."""
        weights = self.current_weights
        total = torch.zeros(query.shape[0], device=query.device, dtype=query.dtype)
        for f, alpha_k in zip(self.fields, weights):
            s_k = self._scale_for(f.name)
            psi = f.potential(
                query, model_samples, data_samples, query_is_model=query_is_model
            )
            total = total + alpha_k * (psi / s_k)
        return total


class VSNRScheduleCombiner(Combiner):
    """O2. Excess velocity-SNR schedule with optional variance-calibrated threshold and convex fallback.

    Default (Spec §1.7):
        ``e_k = max(EMA[SNR_k] - 1 - delta, 0)``, ``alpha_k = e_k / sum_j e_j``,
        ``V = sum_k alpha_k tilde_v_k`` (and ``V = 0`` if ``sum_j e_j == 0``).

    Variance-calibrated mode (``use_null_variance=True``):
        Uses the empirical null-floor mean ``mu_snr,k`` and std ``tau_null,k`` from calibration
        to compute the EMA null std ``sigma_ema,k = sqrt((1 - beta) / (1 + beta)) * tau_null,k``,
        standardized score ``z_k = (EMA[SNR_k] - mu_snr,k) / sigma_ema,k``, and
        ``e_k = max(z_k - z_threshold, 0)``.

    Fallback when ``sum_j e_j == 0`` (all fields inside the null band):
        - ``"zero"`` (default): exact shut-off ``V = 0``.
        - ``"uniform"``: uniform convex weights ``alpha_k = 1 / K``.
        - ``"softmax"``: convex softmax weights ``softmax(score / fallback_temp)``.
    """

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
        *,
        delta: float = 0.1,
        ema_decay: float = 0.9,
        use_null_variance: bool = False,
        z_threshold: float = 2.0,
        zero_fallback: Literal["zero", "uniform", "softmax"] = "zero",
        fallback_temp: float = 1.0,
        gated_fields: list[str] | None = None,
        gate_snr_threshold: float = 1.6,
        anchor_fields: list[str] | None = None,
        max_gated_weight: float = 1.0,
        center_gated: bool = False,
    ) -> None:
        super().__init__(fields, calibrations)
        if zero_fallback not in ("zero", "uniform", "softmax"):
            raise ValueError(
                f"zero_fallback must be 'zero', 'uniform', or 'softmax', got {zero_fallback!r}"
            )
        self.delta = float(delta)
        self.ema_decay = float(ema_decay)
        self.use_null_variance = bool(use_null_variance)
        self.z_threshold = float(z_threshold)
        self.zero_fallback: Literal["zero", "uniform", "softmax"] = zero_fallback
        self.fallback_temp = max(float(fallback_temp), 1e-6)
        self.gated_fields: set[str] = set(gated_fields or [])
        self.gate_snr_threshold = float(gate_snr_threshold)
        self.anchor_fields: set[str] = set(anchor_fields or [])
        self.max_gated_weight = float(max_gated_weight)
        self.center_gated = bool(center_gated)
        self._ema_snrs: list[float] | None = None

        if self.use_null_variance:
            for f in self.fields:
                cal = self.calibrations[f.name]
                if cal.snr_null_std is None:
                    raise ValueError(
                        f"Field {f.name!r} calibration is missing 'snr_null_std' required by "
                        f"use_null_variance=True. Re-run experiments/calibrate.py for this experiment."
                    )

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del iteration, total_iterations
        evals = []
        velocities: list[Tensor] = []
        snr_list: list[float] = []
        snrs: dict[str, float] = {}
        z_scores: dict[str, float] = {}

        for f in self.fields:
            cal = self.calibrations[f.name]
            ev = f.evaluate_all(
                query,
                model_samples,
                data_samples,
                query_is_model=query_is_model,
                need_potential=False,
                need_value=f.has_discrepancy,
            )
            evals.append(ev)
            vel = ev.velocity
            if self.center_gated and f.name in self.gated_fields and query_is_model:
                # Remove spurious net global drift from non-conservative local refiners.
                vel = vel - vel.mean(dim=0, keepdim=True)
            velocities.append(vel)
            snr_k = _rms_norm(vel) / cal.sigma_v
            snr_list.append(snr_k)
            snrs[f.name] = snr_k
            if (
                f.has_discrepancy
                and ev.value is not None
                and cal.mu_null is not None
                and cal.sigma_null is not None
            ):
                z_scores[f.name] = (float(ev.value.item()) - cal.mu_null) / max(
                    cal.sigma_null, 1e-12
                )
            else:
                z_scores[f.name] = float("nan")

        if update_state or self._ema_snrs is None:
            if self._ema_snrs is None:
                ema_snrs = list(snr_list)
            else:
                ema_snrs = [
                    self.ema_decay * prev + (1.0 - self.ema_decay) * curr
                    for prev, curr in zip(self._ema_snrs, snr_list)
                ]
            if update_state:
                self._ema_snrs = ema_snrs
        else:
            ema_snrs = list(self._ema_snrs)

        if self.use_null_variance:
            ema_factor = (
                math.sqrt((1.0 - self.ema_decay) / (1.0 + self.ema_decay))
                if self.ema_decay < 1.0
                else 1.0
            )
            fallback_scores: list[float] = []
            excess: list[float] = []
            for f, s in zip(self.fields, ema_snrs):
                cal = self.calibrations[f.name]
                mu_k = cal.snr_null_mean if cal.snr_null_mean is not None else 1.0
                assert cal.snr_null_std is not None
                sigma_ema_k = max(ema_factor * cal.snr_null_std, 1e-6)
                z_ema_k = (s - mu_k) / sigma_ema_k
                fallback_scores.append(z_ema_k)
                excess.append(max(z_ema_k - self.z_threshold, 0.0))
        else:
            fallback_scores = list(ema_snrs)
            excess = [max(s - 1.0 - self.delta, 0.0) for s in ema_snrs]

        if self.gated_fields:
            ungated_snrs = [
                s
                for f, s in zip(self.fields, ema_snrs)
                if f.name not in self.gated_fields
            ]
            if ungated_snrs:
                global_max_snr = max(ungated_snrs)
                lo = 1.0 + self.delta
                hi = max(self.gate_snr_threshold, lo + 1e-6)
                # Smooth gate: 0 while global transport SNR >= hi, ramps to 1 as it approaches lo.
                gate = min(max((hi - global_max_snr) / (hi - lo), 0.0), 1.0)
                excess = [
                    e * gate if f.name in self.gated_fields else e
                    for f, e in zip(self.fields, excess)
                ]
        total_excess = sum(excess)

        if total_excess <= 0.0:
            if self.zero_fallback == "zero":
                weights = [0.0] * len(self.fields)
                total_v = torch.zeros_like(query)
                zeros = torch.zeros(
                    (query.shape[0], len(self.fields)),
                    device=query.device,
                    dtype=query.dtype,
                )
                return CombinerResult(
                    velocity=total_v,
                    raw_velocity=None,
                    weights={name: 0.0 for name in self.field_names},
                    z_scores=z_scores,
                    snrs=snrs,
                    effective_shares={name: 0.0 for name in self.field_names},
                    pointwise_weights=zeros,
                    pointwise_shares=zeros,
                    field_info=_merge_field_info(self.fields),
                )
            if self.zero_fallback == "uniform":
                weights = [1.0 / float(len(self.fields))] * len(self.fields)
            else:
                # Numerically stable convex softmax over null-band scores.
                scaled = [sc / self.fallback_temp for sc in fallback_scores]
                m_sc = max(scaled)
                exps = [math.exp(sc - m_sc) for sc in scaled]
                z_sum = sum(exps)
                weights = [e / z_sum for e in exps]
        else:
            weights = [e / total_excess for e in excess]
        if self.gated_fields and self.anchor_fields and self.max_gated_weight < 1.0:
            gated_sum = sum(
                w for f, w in zip(self.fields, weights) if f.name in self.gated_fields
            )
            if gated_sum > self.max_gated_weight:
                scale = self.max_gated_weight / gated_sum
                redistributed = gated_sum - self.max_gated_weight
                anchor_indices = [
                    i for i, f in enumerate(self.fields) if f.name in self.anchor_fields
                ]
                if anchor_indices:
                    weights = [
                        w * scale if f.name in self.gated_fields else w
                        for f, w in zip(self.fields, weights)
                    ]
                    anchor_excess = [excess[i] for i in anchor_indices]
                    anchor_excess_sum = sum(anchor_excess)
                    if anchor_excess_sum > 0.0:
                        for i, ae in zip(anchor_indices, anchor_excess):
                            weights[i] += redistributed * (ae / anchor_excess_sum)
                    else:
                        share = redistributed / float(len(anchor_indices))
                        for i in anchor_indices:
                            weights[i] += share
        contributions = [
            alpha_k * (vel / self.calibrations[f.name].sigma_v)
            for f, vel, alpha_k in zip(self.fields, velocities, weights)
        ]
        total_v = sum(contributions[1:], contributions[0])
        shares_dict, pw_shares = _compute_effective_shares(contributions, self.field_names)
        pw_weights = torch.tensor(
            weights, device=query.device, dtype=query.dtype
        ).unsqueeze(0).expand(query.shape[0], -1)

        return CombinerResult(
            velocity=total_v,
            raw_velocity=None,
            weights={name: w for name, w in zip(self.field_names, weights)},
            z_scores=z_scores,
            snrs=snrs,
            effective_shares=shares_dict,
            pointwise_weights=pw_weights,
            pointwise_shares=pw_shares,
            field_info=_merge_field_info(self.fields),
            field_velocities={f.name: ev.velocity for f, ev in zip(self.fields, evals)},
        )


class VSNRHandoffCombiner(Combiner):
    """Closed-loop SNR-controlled convex handoff from a conservative global anchor to a local refiner.

    Expects exactly two fields ``[anchor, local]`` (e.g. ``["energy", "ms_wide5_doubly"]``).
    Uses the anchor's variance-calibrated null floor ``lo = mu_snr + z_lo * sigma_ema`` and
    global-transport threshold ``hi = snr_hi``:
        ``w_anchor = clip((EMA[SNR_anchor] - lo) / (hi - lo), 0, 1)``,
        ``w_local  = 1 - w_anchor``,
        ``V = w_anchor * tilde_v_anchor + w_local * tilde_v_local``.

    While global separation is large (``EMA[SNR_anchor] >= hi``), the conservative scale-free
    anchor drives transport with zero exponential cliff. Once global mass is placed
    (``EMA[SNR_anchor] <= lo``), control smoothly hands off to the local field (``w_local = 1``),
    while keeping the anchor monitored at every step as a closed-loop safeguard against drift.
    """

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
        *,
        ema_decay: float = 0.9,
        use_null_variance: bool = True,
        z_lo: float = 2.0,
        delta_lo: float = 0.1,
        snr_hi: float = 2.0,
    ) -> None:
        if len(fields) != 2:
            raise ValueError(f"VSNRHandoffCombiner expects 2 fields [anchor, local], got {len(fields)}")
        super().__init__(fields, calibrations)
        self.ema_decay = float(ema_decay)
        self.use_null_variance = bool(use_null_variance)
        self.z_lo = float(z_lo)
        self.delta_lo = float(delta_lo)
        self.snr_hi = float(snr_hi)
        self._ema_snrs: list[float] | None = None

        anchor_cal = self.calibrations[self.fields[0].name]
        if self.use_null_variance and anchor_cal.snr_null_std is None:
            raise ValueError(
                f"Anchor field {self.fields[0].name!r} is missing 'snr_null_std' required by "
                f"use_null_variance=True. Re-run experiments/calibrate.py for this experiment."
            )

    def _anchor_lo(self) -> float:
        anchor_cal = self.calibrations[self.fields[0].name]
        if self.use_null_variance and anchor_cal.snr_null_std is not None:
            ema_factor = (
                math.sqrt((1.0 - self.ema_decay) / (1.0 + self.ema_decay))
                if self.ema_decay < 1.0
                else 1.0
            )
            mu_k = anchor_cal.snr_null_mean if anchor_cal.snr_null_mean is not None else 1.0
            return mu_k + self.z_lo * ema_factor * anchor_cal.snr_null_std
        return 1.0 + self.delta_lo

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del iteration, total_iterations
        evals = []
        velocities: list[Tensor] = []
        snr_list: list[float] = []
        snrs: dict[str, float] = {}
        z_scores: dict[str, float] = {}

        for f in self.fields:
            cal = self.calibrations[f.name]
            ev = f.evaluate_all(
                query,
                model_samples,
                data_samples,
                query_is_model=query_is_model,
                need_potential=False,
                need_value=f.has_discrepancy,
            )
            evals.append(ev)
            velocities.append(ev.velocity)
            snr_k = _rms_norm(ev.velocity) / cal.sigma_v
            snr_list.append(snr_k)
            snrs[f.name] = snr_k
            if (
                f.has_discrepancy
                and ev.value is not None
                and cal.mu_null is not None
                and cal.sigma_null is not None
            ):
                z_scores[f.name] = (float(ev.value.item()) - cal.mu_null) / max(
                    cal.sigma_null, 1e-12
                )
            else:
                z_scores[f.name] = float("nan")

        if update_state or self._ema_snrs is None:
            if self._ema_snrs is None:
                ema_snrs = list(snr_list)
            else:
                ema_snrs = [
                    self.ema_decay * prev + (1.0 - self.ema_decay) * curr
                    for prev, curr in zip(self._ema_snrs, snr_list)
                ]
            if update_state:
                self._ema_snrs = ema_snrs
        else:
            ema_snrs = list(self._ema_snrs)

        lo = self._anchor_lo()
        hi = max(self.snr_hi, lo + 1e-3)
        w_anchor = min(max((ema_snrs[0] - lo) / (hi - lo), 0.0), 1.0)
        w_local = 1.0 - w_anchor
        weights = [w_anchor, w_local]

        contributions = [
            alpha_k * (vel / self.calibrations[f.name].sigma_v)
            for f, vel, alpha_k in zip(self.fields, velocities, weights)
        ]
        total_v = contributions[0] + contributions[1]
        shares_dict, pw_shares = _compute_effective_shares(contributions, self.field_names)
        pw_weights = torch.tensor(
            weights, device=query.device, dtype=query.dtype
        ).unsqueeze(0).expand(query.shape[0], -1)

        return CombinerResult(
            velocity=total_v,
            raw_velocity=None,
            weights={name: w for name, w in zip(self.field_names, weights)},
            z_scores=z_scores,
            snrs=snrs,
            effective_shares=shares_dict,
            pointwise_weights=pw_weights,
            pointwise_shares=pw_shares,
            field_info=_merge_field_info(self.fields),
            field_velocities={f.name: ev.velocity for f, ev in zip(self.fields, evals)},
        )


class PotentialLSECombiner(Combiner):
    """O4. Spatially adaptive LogSumExp potential aggregation (Spec §1.7).

    ``Psi(x) = (1/beta) log sum_k alpha_k exp(beta hat_psi_k(x))``
    ``V(x) = -grad_x Psi(x) = sum_k w_k(x) v_k(x) / s_{psi,k}``
    where ``w_k(x) = softmax_k(log alpha_k + beta hat_psi_k(x))`` and
    ``hat_psi_k(x) = (psi_k(x) - sg(E_anchor[psi_k])) / s_{psi,k}``.
    """

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
        *,
        beta: float = 1.0,
        anchor: Literal["p", "q"] = "p",
        prior_mode: Literal["uniform", "snr"] = "uniform",
        ema_decay: float = 0.9,
        prior_tau: float = 3.0,
    ) -> None:
        super().__init__(fields, calibrations)
        if anchor not in ("p", "q"):
            raise ValueError(f"anchor must be 'p' or 'q', got {anchor!r}")
        if prior_mode not in ("uniform", "snr"):
            raise ValueError(f"prior_mode must be 'uniform' or 'snr', got {prior_mode!r}")
        self.beta = float(beta)
        self.anchor = anchor
        self.prior_mode = prior_mode
        self.ema_decay = float(ema_decay)
        self.prior_tau = float(prior_tau)
        self._ema_prior: list[float] | None = None

    @property
    def current_prior(self) -> list[float]:
        """Prior weights ``alpha_k`` used inside ``log alpha_k + beta hat_psi_k(x)``."""
        k = len(self.fields)
        if self.prior_mode == "uniform" or self._ema_prior is None:
            return [1.0 / float(k)] * k
        return list(self._ema_prior)

    def _s_psi_for(self, field_name: str) -> float:
        cal = self.calibrations[field_name]
        if cal.s_psi is None:
            raise ValueError(f"Field {field_name!r} has no s_psi potential calibration.")
        return max(cal.s_psi, 1e-12)

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del iteration, total_iterations
        evals = []
        hat_psis: list[Tensor] = []
        z_list: list[float] = []
        z_scores: dict[str, float] = {}
        snrs: dict[str, float] = {}

        # Determine extra query needed for anchoring (avoid extra call when anchor == 'q' and query is model).
        for f in self.fields:
            cal = self.calibrations[f.name]
            extra_q = data_samples if self.anchor == "p" else None

            ev = f.evaluate_all(
                query,
                model_samples,
                data_samples,
                query_is_model=query_is_model,
                need_potential=True,
                extra_query=extra_q,
                need_value=f.has_discrepancy,
            )
            evals.append(ev)
            assert ev.potential is not None

            if self.anchor == "p":
                assert ev.extra_potential is not None
                anchor_mean = ev.extra_potential.detach().mean()
            elif query_is_model:
                anchor_mean = ev.potential.detach().mean()
            else:
                # Re-evaluate model_samples with query_is_model=True for exact anchor on q.
                anchor_pot = f.potential(
                    model_samples.detach(),
                    model_samples.detach(),
                    data_samples.detach(),
                    query_is_model=True,
                )
                anchor_mean = anchor_pot.detach().mean()

            s_psi = self._s_psi_for(f.name)
            hat_psis.append((ev.potential - anchor_mean) / s_psi)

            snrs[f.name] = _rms_norm(ev.velocity) / cal.sigma_v
            if (
                f.has_discrepancy
                and ev.value is not None
                and cal.mu_null is not None
                and cal.sigma_null is not None
            ):
                z_k = (float(ev.value.item()) - cal.mu_null) / max(cal.sigma_null, 1e-12)
            else:
                z_k = float("nan")
            z_list.append(z_k)
            z_scores[f.name] = z_k

        if self.prior_mode == "snr" and (update_state or self._ema_prior is None):
            logits_prior = torch.tensor(z_list, dtype=torch.float64) / self.prior_tau
            raw_prior = torch.softmax(logits_prior, dim=0).tolist()
            if self._ema_prior is None:
                prior = [float(a) for a in raw_prior]
            else:
                prior = [
                    self.ema_decay * prev + (1.0 - self.ema_decay) * float(curr)
                    for prev, curr in zip(self._ema_prior, raw_prior)
                ]
            if update_state:
                self._ema_prior = prior
        else:
            prior = self.current_prior

        log_alpha = torch.tensor(
            [math.log(max(a, 1e-12)) for a in prior],
            device=query.device,
            dtype=query.dtype,
        )  # [K]
        psi_stack = torch.stack(hat_psis, dim=-1)  # [Q, K]
        pw_weights = torch.softmax(log_alpha[None, :] + self.beta * psi_stack, dim=-1)  # [Q, K]

        contributions: list[Tensor] = []
        for idx, (f, ev) in enumerate(zip(self.fields, evals)):
            s_psi = self._s_psi_for(f.name)
            contributions.append(pw_weights[:, idx : idx + 1] * (ev.velocity / s_psi))

        total_v = sum(contributions[1:], contributions[0])
        shares_dict, pw_shares = _compute_effective_shares(contributions, self.field_names)
        mean_w = pw_weights.mean(dim=0)
        weights_dict = {name: float(mean_w[i].item()) for i, name in enumerate(self.field_names)}

        return CombinerResult(
            velocity=total_v,
            raw_velocity=None,
            weights=weights_dict,
            z_scores=z_scores,
            snrs=snrs,
            effective_shares=shares_dict,
            pointwise_weights=pw_weights,
            pointwise_shares=pw_shares,
            field_info=_merge_field_info(self.fields),
        )

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Combined LSE potential ``(1/beta) logsumexp_k(log alpha_k + beta hat_psi_k(x))`` (Test 6)."""
        prior = self.current_prior
        log_alpha = torch.tensor(
            [math.log(max(a, 1e-12)) for a in prior],
            device=query.device,
            dtype=query.dtype,
        )

        hat_psis: list[Tensor] = []
        x_det = model_samples.detach()
        y_det = data_samples.detach()

        for f in self.fields:
            psi_q = f.potential(query, x_det, y_det, query_is_model=query_is_model)
            with torch.no_grad():
                if self.anchor == "p":
                    anchor_mean = f.potential(
                        y_det, x_det, y_det, query_is_model=False
                    ).mean()
                else:
                    anchor_mean = f.potential(
                        x_det, x_det, y_det, query_is_model=True
                    ).mean()
            s_psi = self._s_psi_for(f.name)
            hat_psis.append((psi_q - anchor_mean) / s_psi)

        psi_stack = torch.stack(hat_psis, dim=-1)  # [Q, K]
        return torch.logsumexp(log_alpha[None, :] + self.beta * psi_stack, dim=-1) / self.beta


class ConflictGuardCombiner(Combiner):
    """O5. PCGrad-style conflict safeguard wrapping O1 (`snr_global`) or O3 (`additive_sum`) (Spec §1.7).

    For each field ``k`` whose ``L^2(q)`` cosine similarity with the combined drift ``V``
    satisfies ``cosine(V, tilde_v_k) < -2 / sqrt(N)``, projects out the conflicting
    component of ``V`` along ``tilde_v_k`` and logs whether the guard fired.
    """

    def __init__(self, base: Combiner) -> None:
        super().__init__(base.fields, base.calibrations)
        self.base = base

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        res = self.base.combine(
            query,
            model_samples,
            data_samples,
            iteration,
            total_iterations,
            query_is_model=query_is_model,
            update_state=update_state,
        )
        n = query.shape[0]
        threshold = -2.0 / math.sqrt(float(max(n, 1)))
        v = res.velocity.clone()
        fired = 0

        for f in self.fields:
            cal = self.calibrations[f.name]
            raw_v_k = res.field_velocities.get(f.name)
            if raw_v_k is None:
                raw_v_k = f.velocity(
                    query, model_samples, data_samples, query_is_model=query_is_model
                )
            v_k_tilde = raw_v_k / cal.sigma_v
            inner = (v * v_k_tilde).sum(dim=-1).mean()
            norm_v = torch.sqrt((v * v).sum(dim=-1).mean().clamp_min(0.0))
            norm_k = torch.sqrt((v_k_tilde * v_k_tilde).sum(dim=-1).mean().clamp_min(0.0))
            cos_sim = float((inner / (norm_v * norm_k + 1e-12)).item())
            if cos_sim < threshold:
                v_k_sq = (v_k_tilde * v_k_tilde).sum(dim=-1).mean() + 1e-12
                v = v - (inner / v_k_sq) * v_k_tilde
                fired = 1

        res.velocity = v
        res.conflict_guard_fired = fired
        return res


class HandScheduleCombiner(Combiner):
    """Hand-written cosine iteration schedule from energy distance to IMQ (Spec §1.7).

    Moves weight smoothly from field 0 (``energy``) to field 1 (``imq``) over the first
    ``schedule_frac`` (default 0.6) fraction of total iterations.
    """

    def __init__(
        self,
        fields: list[Field],
        calibrations: dict[str, FieldCalibration],
        *,
        schedule_frac: float = 0.6,
    ) -> None:
        if len(fields) != 2:
            raise ValueError(f"HandScheduleCombiner expects 2 fields, got {len(fields)}")
        super().__init__(fields, calibrations)
        self.schedule_frac = float(schedule_frac)

    def _schedule_weights(self, iteration: int, total_iterations: int) -> tuple[float, float]:
        horizon = max(1.0, self.schedule_frac * float(total_iterations))
        progress = min(1.0, float(iteration) / horizon)
        w0 = 0.5 * (1.0 + math.cos(math.pi * progress))
        w1 = 1.0 - w0
        return w0, w1

    def combine(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        iteration: int,
        total_iterations: int,
        *,
        query_is_model: bool = True,
        update_state: bool = True,
    ) -> CombinerResult:
        del update_state
        w0, w1 = self._schedule_weights(iteration, total_iterations)
        weights = [w0, w1]

        contributions: list[Tensor] = []
        evals = []
        snrs: dict[str, float] = {}
        z_scores: dict[str, float] = {}

        for f, alpha_k in zip(self.fields, weights):
            cal = self.calibrations[f.name]
            ev = f.evaluate_all(
                query,
                model_samples,
                data_samples,
                query_is_model=query_is_model,
                need_potential=False,
                need_value=f.has_discrepancy,
            )
            evals.append(ev)
            contributions.append(alpha_k * (ev.velocity / cal.sigma_v))
            snrs[f.name] = _rms_norm(ev.velocity) / cal.sigma_v
            if (
                f.has_discrepancy
                and ev.value is not None
                and cal.mu_null is not None
                and cal.sigma_null is not None
            ):
                z_scores[f.name] = (float(ev.value.item()) - cal.mu_null) / max(
                    cal.sigma_null, 1e-12
                )
            else:
                z_scores[f.name] = float("nan")

        total_v = contributions[0] + contributions[1]
        shares_dict, pw_shares = _compute_effective_shares(contributions, self.field_names)
        pw_weights = torch.tensor(
            weights, device=query.device, dtype=query.dtype
        ).unsqueeze(0).expand(query.shape[0], -1)

        return CombinerResult(
            velocity=total_v,
            raw_velocity=None,
            weights={name: w for name, w in zip(self.field_names, weights)},
            z_scores=z_scores,
            snrs=snrs,
            effective_shares=shares_dict,
            pointwise_weights=pw_weights,
            pointwise_shares=pw_shares,
            field_info=_merge_field_info(self.fields),
            field_velocities={f.name: ev.velocity for f, ev in zip(self.fields, evals)},
        )


def build_combiner(
    method_cfg: dict[str, Any],
    fields: list[Field],
    calibrations: dict[str, FieldCalibration],
) -> Combiner:
    """Instantiate a combiner from a method preset in ``configs/methods.json`` (Spec §1.7, §2.5)."""
    kind = str(method_cfg["combiner"])
    if kind == "single":
        if len(fields) != 1:
            raise ValueError(f"Single-field combiner requires 1 field, got {len(fields)}")
        return SingleFieldCombiner(fields[0], calibrations)
    if kind == "additive_sum":
        return AdditiveSumCombiner(fields, calibrations)
    if kind == "snr_global":
        return SNRGlobalCombiner(
            fields,
            calibrations,
            scale_mode=method_cfg["scale_mode"],
            tau=float(method_cfg["tau"]),
            ema_decay=float(method_cfg["ema_decay"]),
        )
    if kind == "vsnr_schedule":
        return VSNRScheduleCombiner(
            fields,
            calibrations,
            delta=float(method_cfg.get("delta", 0.1)),
            ema_decay=float(method_cfg["ema_decay"]),
            use_null_variance=bool(method_cfg.get("use_null_variance", False)),
            z_threshold=float(method_cfg.get("z_threshold", 2.0)),
            zero_fallback=method_cfg.get("zero_fallback", "zero"),
            fallback_temp=float(method_cfg.get("fallback_temp", 1.0)),
            gated_fields=method_cfg.get("gated_fields"),
            gate_snr_threshold=float(method_cfg.get("gate_snr_threshold", 1.6)),
            anchor_fields=method_cfg.get("anchor_fields"),
            max_gated_weight=float(method_cfg.get("max_gated_weight", 1.0)),
            center_gated=bool(method_cfg.get("center_gated", False)),
        )
    if kind == "vsnr_handoff":
        return VSNRHandoffCombiner(
            fields,
            calibrations,
            ema_decay=float(method_cfg.get("ema_decay", 0.9)),
            use_null_variance=bool(method_cfg.get("use_null_variance", True)),
            z_lo=float(method_cfg.get("z_lo", 2.0)),
            delta_lo=float(method_cfg.get("delta_lo", 0.1)),
            snr_hi=float(method_cfg.get("snr_hi", 2.0)),
        )
    if kind == "potential_lse":
        return PotentialLSECombiner(
            fields,
            calibrations,
            beta=float(method_cfg["beta"]),
            anchor=method_cfg["anchor"],
            prior_mode=method_cfg["prior_mode"],
            ema_decay=float(method_cfg["ema_decay"]),
        )
    if kind == "hand_schedule":
        return HandScheduleCombiner(
            fields,
            calibrations,
            schedule_frac=float(method_cfg["schedule_frac"]),
        )
    if kind == "conflict_guard":
        base_cfg = dict(method_cfg)
        base_cfg["combiner"] = str(method_cfg["base_combiner"])
        base = build_combiner(base_cfg, fields, calibrations)
        return ConflictGuardCombiner(base)
    raise ValueError(f"Unknown combiner kind: {kind!r}")
