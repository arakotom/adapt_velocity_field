"""Exact 1/2 W_2^2 reference drift field via POT linear programming (Spec §1.4)."""

from __future__ import annotations

import numpy as np
import ot
import torch
from torch import Tensor

from src.fields.base import Field, FieldEvaluation, pairwise_sq_dist


class ExactW2Field(Field):
    """Exact discrete Wasserstein-2 gradient-flow velocity ``v(x) = T_{q->p}(x) - x``.

    Implements the reference row of the drift-field basis table (Spec §1.4) using
    ``ot.emd`` on the quadratic cost ``c(x, y) = 0.5 * ||x - y||_2^2``.
    """

    def __init__(self, name: str = "w2_exact", num_iter_max: int = 1_000_000) -> None:
        super().__init__(name=name)
        self.num_iter_max = int(num_iter_max)

    def _solve_emd(
        self, model_samples: Tensor, data_samples: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Solve discrete OT between uniform empirical measures on CPU float64.

        Returns:
            plan: ``[N, M]`` optimal coupling on ``model_samples.device`` / ``dtype``.
            dual_v: ``[M]`` dual potential on the data support (for off-sample c-transform).
            cost_val: scalar ``0.5 * W_2^2(q, p)``.
        """
        x_det = model_samples.detach()
        y_det = data_samples.detach()
        n, m = x_det.shape[0], y_det.shape[0]

        # Cost matrix c(x, y) = 0.5 * ||x - y||^2 so first variation gradient is x - T(x).
        cost_t = 0.5 * pairwise_sq_dist(x_det, y_det)
        cost_np = cost_t.detach().cpu().numpy().astype(np.float64, copy=False)
        a = np.full(n, 1.0 / n, dtype=np.float64)
        b = np.full(m, 1.0 / m, dtype=np.float64)

        plan_np, log = ot.emd(a, b, cost_np, numItermax=self.num_iter_max, log=True)
        cost_val = float(log["cost"])
        dual_v_np = np.asarray(log["v"], dtype=np.float64)

        plan = torch.from_numpy(plan_np).to(device=x_det.device, dtype=x_det.dtype)
        dual_v = torch.from_numpy(dual_v_np).to(device=x_det.device, dtype=x_det.dtype)
        val_t = torch.tensor(cost_val, device=x_det.device, dtype=x_det.dtype)
        return plan, dual_v, val_t

    def _velocity_from_solution(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        plan: Tensor,
        dual_v: Tensor,
        *,
        query_is_model: bool,
    ) -> Tensor:
        """Evaluate ``T_{q->p}(query) - query`` using primal plan or dual c-transform."""
        y_det = data_samples.detach()
        if query_is_model and query.shape[0] == model_samples.shape[0]:
            n = model_samples.shape[0]
            # Barycentric projection T(x_i) = N * sum_j Pi_{ij} y_j.
            barycenter = (n * plan) @ y_det
            return barycenter - query

        # Off-sample extension via c-transform: argmin_j (0.5 ||q - y_j||^2 - v_j).
        # Break numerical LP-degeneracy ties (within 1e-12) in favor of nearest y_j.
        cost_qy = 0.5 * pairwise_sq_dist(query.detach(), y_det)
        obj = cost_qy - dual_v[None, :]
        min_obj = obj.min(dim=1, keepdim=True).values
        tied = obj <= (min_obj + 1e-12)
        tie_cost = torch.where(
            tied,
            cost_qy,
            torch.full_like(cost_qy, float("inf")),
        )
        best_j = tie_cost.argmin(dim=1)
        return y_det[best_j] - query

    def velocity(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute exact W_2 drift ``T_{q->p}(query) - query`` (Spec §1.4)."""
        plan, dual_v, _ = self._solve_emd(model_samples, data_samples)
        return self._velocity_from_solution(
            query, model_samples, data_samples, plan, dual_v, query_is_model=query_is_model
        )

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute Kantorovich potential ``psi(x) = min_j (0.5 ||x - y_j||^2 - v_j)`` (Spec §1.4)."""
        del query_is_model
        _, dual_v, _ = self._solve_emd(model_samples, data_samples)
        y_det = data_samples.detach()
        cost_qy = 0.5 * pairwise_sq_dist(query, y_det)
        return (cost_qy - dual_v[None, :]).min(dim=1).values

    def value(self, model_samples: Tensor, data_samples: Tensor) -> Tensor:
        """Compute exact ``0.5 * W_2^2(q, p)`` via ``ot.emd`` (Spec §1.4)."""
        _, _, val_t = self._solve_emd(model_samples, data_samples)
        return val_t

    def evaluate_all(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
        need_potential: bool = False,
        extra_query: Tensor | None = None,
        need_value: bool = False,
    ) -> FieldEvaluation:
        """Solve ``ot.emd`` once and return velocity, optional potentials, and optional value."""
        plan, dual_v, val_t = self._solve_emd(model_samples, data_samples)
        vel = self._velocity_from_solution(
            query, model_samples, data_samples, plan, dual_v, query_is_model=query_is_model
        )
        y_det = data_samples.detach()
        pot = None
        if need_potential:
            cost_qy = 0.5 * pairwise_sq_dist(query, y_det)
            pot = (cost_qy - dual_v[None, :]).min(dim=1).values
        extra_pot = None
        if extra_query is not None:
            cost_ey = 0.5 * pairwise_sq_dist(extra_query, y_det)
            extra_pot = (cost_ey - dual_v[None, :]).min(dim=1).values
        return FieldEvaluation(
            velocity=vel,
            potential=pot,
            extra_potential=extra_pot,
            value=val_t if need_value else None,
        )
