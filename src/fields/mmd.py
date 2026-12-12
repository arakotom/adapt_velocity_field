"""U-statistic Energy Distance and Multi-Scale IMQ-MMD drift fields (Spec §1.4)."""

from __future__ import annotations

from abc import abstractmethod
from typing import Literal

import torch
from torch import Tensor

from src.fields.base import Field, pairwise_sq_dist


class _KernelMMDField(Field):
    """Base class for radial-kernel MMD gradient-flow fields ``k(x, y) = phi(||x - y||^2)``.

    Implements Spec §1.4:
      - ``psi(x) = E_{X'~q}[k(x, X')] - E_{Y~p}[k(x, Y)]``
      - ``v(x) = -grad_x psi(x) = E_{Y~p}[grad_1 k(x, Y)] - E_{X'~q}[grad_1 k(x, X')]``
      - ``D(q, p) = 0.5 E_{q,q}[k] - E_{q,p}[k] + 0.5 E_{p,p}[k]``

    When ``statistic == "u"`` and ``query_is_model=True``, the diagonal self-term
    ``i == j`` is masked in the model-model repulsion term and the average divides
    by ``N - 1`` instead of ``N`` (unbiased U-statistic).
    """

    def __init__(self, name: str, statistic: Literal["u", "v"] = "u") -> None:
        super().__init__(name=name)
        if statistic not in ("u", "v"):
            raise ValueError(f"statistic must be 'u' or 'v', got {statistic!r}")
        self.statistic: Literal["u", "v"] = statistic

    @abstractmethod
    def _kernel_from_sq_dist(self, sq_dist: Tensor) -> Tensor:
        """Evaluate scalar kernel ``k(x, y)`` from squared distance ``||x - y||^2``."""

    @abstractmethod
    def _grad_coeff_from_sq_dist(self, sq_dist: Tensor) -> Tensor:
        """Evaluate scalar ``c(r^2)`` such that ``grad_1 k(x, y) = c(||x - y||^2) * (x - y)``."""

    def _apply_self_mask_weight(
        self,
        mat: Tensor,
        *,
        query_is_model: bool,
    ) -> Tensor:
        """Average ``mat`` of shape ``[Q, N]`` over ``N``, applying U-stat self-mask if needed."""
        q_len, n = mat.shape
        if query_is_model and self.statistic == "u":
            if q_len > n:
                raise ValueError(
                    f"query_is_model=True requires Q <= N, got Q={q_len}, N={n}"
                )
            if n < 2:
                raise ValueError("U-statistic requires at least N >= 2 model samples.")
            eye = torch.eye(q_len, n, dtype=torch.bool, device=mat.device)
            masked = mat.masked_fill(eye, 0.0)
            return masked.sum(dim=1) / float(n - 1)
        return mat.mean(dim=1)

    def _weighted_diff_sum(
        self,
        query: Tensor,
        other: Tensor,
        coeff: Tensor,
        *,
        denom: float,
    ) -> Tensor:
        """Compute ``(1/denom) * sum_j coeff[i, j] * (query[i] - other[j])`` in O(Q*M) memory.

        Uses the identity:
            ``sum_j c_{ij} (x_i - y_j) = (sum_j c_{ij}) x_i - sum_j c_{ij} y_j``.
        """
        row_sum = coeff.sum(dim=1, keepdim=True)  # [Q, 1]
        return (row_sum * query - coeff @ other) / denom

    def velocity(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute ``v(x) = E_p[grad_1 k(x, Y)] - E_q[grad_1 k(x, X')]`` (Spec §1.4)."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()
        q_len = query.shape[0]
        n = x_det.shape[0]
        m = y_det.shape[0]

        sq_qy = pairwise_sq_dist(query, y_det)
        sq_qx = pairwise_sq_dist(query, x_det)

        coeff_qy = self._grad_coeff_from_sq_dist(sq_qy)  # [Q, M]
        coeff_qx = self._grad_coeff_from_sq_dist(sq_qx)  # [Q, N]

        if query_is_model and self.statistic == "u":
            if q_len > n:
                raise ValueError(
                    f"query_is_model=True requires Q <= N, got Q={q_len}, N={n}"
                )
            if n < 2:
                raise ValueError("U-statistic requires at least N >= 2 model samples.")
            eye = torch.eye(q_len, n, dtype=torch.bool, device=query.device)
            coeff_qx = coeff_qx.masked_fill(eye, 0.0)
            denom_x = float(n - 1)
        else:
            denom_x = float(n)

        attr = self._weighted_diff_sum(query, y_det, coeff_qy, denom=float(m))
        repul = self._weighted_diff_sum(query, x_det, coeff_qx, denom=denom_x)
        return attr - repul

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute ``psi(x) = E_{X'~q}[k(x, X')] - E_{Y~p}[k(x, Y)]`` (Spec §1.4)."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()

        k_qx = self._kernel_from_sq_dist(pairwise_sq_dist(query, x_det))
        k_qy = self._kernel_from_sq_dist(pairwise_sq_dist(query, y_det))

        term_q = self._apply_self_mask_weight(k_qx, query_is_model=query_is_model)
        term_p = k_qy.mean(dim=1)
        return term_q - term_p

    def value(self, model_samples: Tensor, data_samples: Tensor) -> Tensor:
        """Compute scalar ``0.5 * MMD_k^2(q, p)`` (U-stat or V-stat) (Spec §1.4)."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()
        n = x_det.shape[0]
        m = y_det.shape[0]

        k_xx = self._kernel_from_sq_dist(pairwise_sq_dist(x_det, x_det))
        k_xy = self._kernel_from_sq_dist(pairwise_sq_dist(x_det, y_det))
        k_yy = self._kernel_from_sq_dist(pairwise_sq_dist(y_det, y_det))

        if self.statistic == "u":
            if n < 2 or m < 2:
                raise ValueError("U-statistic requires N >= 2 and M >= 2.")
            eye_n = torch.eye(n, dtype=torch.bool, device=x_det.device)
            eye_m = torch.eye(m, dtype=torch.bool, device=y_det.device)
            mean_xx = k_xx.masked_fill(eye_n, 0.0).sum() / float(n * (n - 1))
            mean_yy = k_yy.masked_fill(eye_m, 0.0).sum() / float(m * (m - 1))
        else:
            mean_xx = k_xx.mean()
            mean_yy = k_yy.mean()

        mean_xy = k_xy.mean()
        return 0.5 * mean_xx - mean_xy + 0.5 * mean_yy


class EnergyDistanceField(_KernelMMDField):
    """Smoothed Energy Distance field ``k_ED(x, y) = -sqrt(||x - y||^2 + delta)`` (Spec §1.4)."""

    def __init__(
        self,
        name: str = "energy",
        delta: float = 1e-6,
        statistic: Literal["u", "v"] = "u",
    ) -> None:
        super().__init__(name=name, statistic=statistic)
        self.delta = float(delta)

    def _kernel_from_sq_dist(self, sq_dist: Tensor) -> Tensor:
        return -torch.sqrt(sq_dist + self.delta)

    def _grad_coeff_from_sq_dist(self, sq_dist: Tensor) -> Tensor:
        # grad_1 (-sqrt(r^2 + delta)) = -(x - y) / sqrt(r^2 + delta).
        return -torch.rsqrt(sq_dist + self.delta)


class IMQMMDField(_KernelMMDField):
    """Multi-scale Inverse Multi-Quadric MMD field (Spec §1.4).

    Kernel:
        ``k_IMQ(x, y) = (1/|S|) sum_{sigma in S} (1 + ||x - y||^2 / sigma^2)^{-1/2}``.
    """

    def __init__(
        self,
        name: str = "imq",
        sigmas: list[float] | tuple[float, ...] = (0.15, 0.5, 1.5),
        statistic: Literal["u", "v"] = "u",
    ) -> None:
        super().__init__(name=name, statistic=statistic)
        self.sigmas = tuple(float(s) for s in sigmas)

    def _kernel_from_sq_dist(self, sq_dist: Tensor) -> Tensor:
        total = torch.zeros_like(sq_dist)
        for sigma in self.sigmas:
            inv_s2 = 1.0 / (sigma * sigma)
            total = total + torch.rsqrt(1.0 + sq_dist * inv_s2)
        return total / float(len(self.sigmas))

    def _grad_coeff_from_sq_dist(self, sq_dist: Tensor) -> Tensor:
        # grad_1 (1 + r^2 / sigma^2)^{-1/2} = -(1 / sigma^2) (1 + r^2 / sigma^2)^{-3/2} (x - y).
        total = torch.zeros_like(sq_dist)
        for sigma in self.sigmas:
            inv_s2 = 1.0 / (sigma * sigma)
            base = 1.0 + sq_dist * inv_s2
            total = total - inv_s2 * (base ** (-1.5))
        return total / float(len(self.sigmas))
