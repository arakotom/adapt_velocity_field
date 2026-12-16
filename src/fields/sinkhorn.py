"""Debiased Sinkhorn divergence field with log-domain eps-scaling and envelope potential (Spec §1.4)."""

from __future__ import annotations

import math

import torch
from torch import Tensor

from src.fields.base import Field, FieldEvaluation, pairwise_sq_dist


def _build_eps_schedule(c_max: float, target_eps: float, scaling_ratio: float) -> list[float]:
    """Build geometric annealing schedule from ``max(c_max, target_eps)`` down to ``target_eps``."""
    if c_max <= target_eps:
        return [target_eps]
    schedule: list[float] = []
    eps_curr = float(c_max)
    while eps_curr > target_eps * (1.0 + 1e-12):
        schedule.append(eps_curr)
        eps_curr = max(target_eps, eps_curr * scaling_ratio)
    schedule.append(target_eps)
    return schedule


@torch.no_grad()
def _solve_sinkhorn_qp(
    cost_qp: Tensor,
    eps: float,
    tol: float,
    scaling_ratio: float,
    iters_per_scale: int,
    max_iters_final: int,
    use_eps_scaling: bool = True,
) -> tuple[Tensor, Tensor, int, float]:
    """Solve log-domain Sinkhorn duals ``(f, g)`` for ``(q, p)`` using eps-scaling (Spec §1.4).

    Returns:
        f: ``[N]`` dual potential on model samples.
        g: ``[M]`` dual potential on data samples.
        total_iters: total Sinkhorn iterations performed across all scales.
        marginal_err: final L1 marginal violation ``||hat_b - b||_1``.
    """
    n, m = cost_qp.shape
    device, dtype = cost_qp.device, cost_qp.dtype
    log_a = torch.full((n,), -math.log(n), device=device, dtype=dtype)
    log_b = torch.full((m,), -math.log(m), device=device, dtype=dtype)
    b_unif = 1.0 / float(m)

    # Shift cost by row/column minima to eliminate far-field float32 cancellation:
    # solving Sinkhorn on tilde_C = C - r_i - c_j >= 0 yields exact duals
    # f = tilde_f + r and g = tilde_g + c with identical exponents (f + g - C) / eps.
    row_min = cost_qp.min(dim=1).values
    cost_reduced = cost_qp - row_min[:, None]
    col_min = cost_reduced.min(dim=0).values
    cost_reduced = cost_reduced - col_min[None, :]

    c_max = float(cost_reduced.max().item()) if cost_reduced.numel() > 0 else eps
    schedule = _build_eps_schedule(c_max, eps, scaling_ratio) if use_eps_scaling else [eps]

    f = torch.zeros(n, device=device, dtype=dtype)
    g = torch.zeros(m, device=device, dtype=dtype)
    total_iters = 0
    marginal_err = float("inf")

    for stage_idx, eps_s in enumerate(schedule):
        is_final = stage_idx == len(schedule) - 1
        max_it = max_iters_final if is_final else iters_per_scale
        stage_tol = tol if is_final else max(tol, 1e-2)

        for _ in range(max_it):
            # Log-domain soft c-transforms on reduced cost.
            g = -eps_s * torch.logsumexp(
                log_a[:, None] + (f[:, None] - cost_reduced) / eps_s, dim=0
            )
            f = -eps_s * torch.logsumexp(
                log_b[None, :] + (g[None, :] - cost_reduced) / eps_s, dim=1
            )
            total_iters += 1

            # Row marginals are exact after updating f; check column L1 error.
            log_b_hat = log_b + torch.logsumexp(
                log_a[:, None] + (f[:, None] + g[None, :] - cost_reduced) / eps_s, dim=0
            )
            marginal_err = float((log_b_hat.exp() - b_unif).abs().sum().item())
            if marginal_err < stage_tol:
                break

    return f + row_min, g + col_min, total_iters, marginal_err


@torch.no_grad()
def _solve_sinkhorn_sym(
    cost_xx: Tensor,
    eps: float,
    tol: float,
    scaling_ratio: float,
    iters_per_scale: int,
    max_iters_final: int,
    use_eps_scaling: bool = True,
) -> tuple[Tensor, int, float]:
    """Solve symmetric log-domain Sinkhorn dual ``p`` for ``(q, q)`` with damped updates (Spec §1.4).

    Uses Feydy et al. (2019) symmetric averaging ``p <- 0.5 * (p + T(p))`` for fast,
    oscillation-free convergence.
    """
    n = cost_xx.shape[0]
    device, dtype = cost_xx.device, cost_xx.dtype
    log_a = torch.full((n,), -math.log(n), device=device, dtype=dtype)
    a_unif = 1.0 / float(n)

    c_max = float(cost_xx.max().item()) if cost_xx.numel() > 0 else eps
    schedule = _build_eps_schedule(c_max, eps, scaling_ratio) if use_eps_scaling else [eps]

    p = torch.zeros(n, device=device, dtype=dtype)
    total_iters = 0
    marginal_err = float("inf")

    for stage_idx, eps_s in enumerate(schedule):
        is_final = stage_idx == len(schedule) - 1
        max_it = max_iters_final if is_final else iters_per_scale
        stage_tol = tol if is_final else max(tol, 1e-2)

        for _ in range(max_it):
            p_new = -eps_s * torch.logsumexp(
                log_a[None, :] + (p[None, :] - cost_xx) / eps_s, dim=1
            )
            p = 0.5 * (p + p_new)
            total_iters += 1

            log_a_hat = log_a + torch.logsumexp(
                log_a[None, :] + (p[:, None] + p[None, :] - cost_xx) / eps_s, dim=1
            )
            marginal_err = float((log_a_hat.exp() - a_unif).abs().sum().item())
            if marginal_err < stage_tol:
                break

    return p, total_iters, marginal_err


def unrolled_sinkhorn_divergence(
    model_samples: Tensor,
    data_samples: Tensor,
    *,
    eps: float,
    num_iters: int = 300,
    tol: float = 1e-10,
) -> Tensor:
    """Differentiable unrolled Sinkhorn divergence ``S_eps(q, p)`` (used in Test 1, Spec §2.6).

    Computes ``OT_eps(q, p) - 0.5 * OT_eps(q, q) - 0.5 * OT_eps(p, p)`` with autograd
    flowing through the unrolled Sinkhorn iterations. Recall that at symmetry
    ``OT_eps(q, q) = 2 * <a, f_qq>``, so ``0.5 * OT_eps(q, q) = <a, f_qq>``.
    """
    n = model_samples.shape[0]
    m = data_samples.shape[0]
    device, dtype = model_samples.device, model_samples.dtype
    log_a = torch.full((n,), -math.log(n), device=device, dtype=dtype)
    log_b = torch.full((m,), -math.log(m), device=device, dtype=dtype)

    cost_qp = 0.5 * pairwise_sq_dist(model_samples, data_samples)
    cost_qq = 0.5 * pairwise_sq_dist(model_samples, model_samples)
    cost_pp = 0.5 * pairwise_sq_dist(data_samples, data_samples)

    # Unrolled (q, p) duals.
    f = torch.zeros(n, device=device, dtype=dtype)
    g = torch.zeros(m, device=device, dtype=dtype)
    for _ in range(num_iters):
        g = -eps * torch.logsumexp(log_a[:, None] + (f[:, None] - cost_qp) / eps, dim=0)
        f = -eps * torch.logsumexp(log_b[None, :] + (g[None, :] - cost_qp) / eps, dim=1)
        with torch.no_grad():
            log_b_hat = log_b + torch.logsumexp(
                log_a[:, None] + (f[:, None] + g[None, :] - cost_qp) / eps, dim=0
            )
            if float((log_b_hat.exp() - 1.0 / m).abs().sum().item()) < tol:
                break

    # Unrolled (q, q) symmetric dual.
    f_qq = torch.zeros(n, device=device, dtype=dtype)
    for _ in range(num_iters):
        f_new = -eps * torch.logsumexp(
            log_a[None, :] + (f_qq[None, :] - cost_qq) / eps, dim=1
        )
        f_qq = 0.5 * (f_qq + f_new)
        with torch.no_grad():
            log_a_hat = log_a + torch.logsumexp(
                log_a[None, :] + (f_qq[:, None] + f_qq[None, :] - cost_qq) / eps, dim=1
            )
            if float((log_a_hat.exp() - 1.0 / n).abs().sum().item()) < tol:
                break

    # Unrolled (p, p) symmetric dual (constant wrt model_samples, included for exact S_eps).
    f_pp = torch.zeros(m, device=device, dtype=dtype)
    for _ in range(num_iters):
        f_new = -eps * torch.logsumexp(
            log_b[None, :] + (f_pp[None, :] - cost_pp) / eps, dim=1
        )
        f_pp = 0.5 * (f_pp + f_new)
        with torch.no_grad():
            log_b_hat = log_b + torch.logsumexp(
                log_b[None, :] + (f_pp[:, None] + f_pp[None, :] - cost_pp) / eps, dim=1
            )
            if float((log_b_hat.exp() - 1.0 / m).abs().sum().item()) < tol:
                break

    # S_eps(q, p) = <a, f> + <b, g> - <a, f_qq> - <b, f_pp>.
    return f.mean() + g.mean() - f_qq.mean() - f_pp.mean()


class SinkhornField(Field):
    """Debiased Sinkhorn divergence drift field ``S_eps`` via Danskin's envelope theorem (Spec §1.4).

    Potential:
        ``psi(x) = f(x) - p(x)`` via soft c-transforms with duals ``g`` and ``p`` detached.
    Velocity:
        ``v(x) = -grad_x psi(x) = T_{eps, q->p}(x) - T_{eps, q->q}(x)``.
    """

    def __init__(
        self,
        name: str = "sinkhorn_eps0.25",
        eps: float = 0.25,
        tol: float = 1e-4,
        scaling_ratio: float = 0.5,
        iters_per_scale: int = 10,
        max_iters_final: int = 2000,
        use_eps_scaling: bool = True,
    ) -> None:
        super().__init__(name=name)
        self.eps = float(eps)
        self.tol = float(tol)
        self.scaling_ratio = float(scaling_ratio)
        self.iters_per_scale = int(iters_per_scale)
        self.max_iters_final = int(max_iters_final)
        self.use_eps_scaling = bool(use_eps_scaling)

    def _solve_duals(
        self,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        need_pp: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        """Solve ``(f, g)``, ``f_qq``, and optionally ``f_pp``, updating ``self.last_info``."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()

        cost_qp = 0.5 * pairwise_sq_dist(x_det, y_det)
        cost_qq = 0.5 * pairwise_sq_dist(x_det, x_det)

        f, g, iters_qp, err_qp = _solve_sinkhorn_qp(
            cost_qp,
            self.eps,
            self.tol,
            self.scaling_ratio,
            self.iters_per_scale,
            self.max_iters_final,
            use_eps_scaling=self.use_eps_scaling,
        )
        f_qq, iters_qq, err_qq = _solve_sinkhorn_sym(
            cost_qq,
            self.eps,
            self.tol,
            self.scaling_ratio,
            self.iters_per_scale,
            self.max_iters_final,
            use_eps_scaling=self.use_eps_scaling,
        )

        f_pp: Tensor | None = None
        iters_pp = 0
        err_pp = 0.0
        if need_pp:
            cost_pp = 0.5 * pairwise_sq_dist(y_det, y_det)
            f_pp, iters_pp, err_pp = _solve_sinkhorn_sym(
                cost_pp,
                self.eps,
                self.tol,
                self.scaling_ratio,
                self.iters_per_scale,
                self.max_iters_final,
                use_eps_scaling=self.use_eps_scaling,
            )

        self.last_info = {
            "sinkhorn_iters": float(iters_qp + iters_qq + iters_pp),
            "sinkhorn_iters_qp": float(iters_qp),
            "sinkhorn_iters_qq": float(iters_qq),
            "sinkhorn_marginal_err": float(max(err_qp, err_qq, err_pp)),
            "sinkhorn_marginal_err_qp": float(err_qp),
            "sinkhorn_marginal_err_qq": float(err_qq),
        }
        return f, g, f_qq, f_pp

    def _velocity_from_duals(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        g: Tensor,
        f_qq: Tensor,
    ) -> Tensor:
        """Compute ``T_{eps, q->p}(query) - T_{eps, q->q}(query)`` from detached duals (Spec §1.4)."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()
        n = x_det.shape[0]
        m = y_det.shape[0]
        log_a = torch.full((n,), -math.log(n), device=query.device, dtype=query.dtype)
        log_b = torch.full((m,), -math.log(m), device=query.device, dtype=query.dtype)

        cost_qy = 0.5 * pairwise_sq_dist(query, y_det)
        cost_qx = 0.5 * pairwise_sq_dist(query, x_det)

        weights_qp = torch.softmax(log_b[None, :] + (g[None, :] - cost_qy) / self.eps, dim=1)
        weights_qq = torch.softmax(log_a[None, :] + (f_qq[None, :] - cost_qx) / self.eps, dim=1)
        return (weights_qp @ y_det) - (weights_qq @ x_det)

    def _potential_from_duals(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        g: Tensor,
        f_qq: Tensor,
    ) -> Tensor:
        """Evaluate envelope potential ``psi(query) = f(query) - p(query)`` (Spec §1.4)."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()
        n = x_det.shape[0]
        m = y_det.shape[0]
        log_a = torch.full((n,), -math.log(n), device=query.device, dtype=query.dtype)
        log_b = torch.full((m,), -math.log(m), device=query.device, dtype=query.dtype)

        cost_qy = 0.5 * pairwise_sq_dist(query, y_det)
        cost_qx = 0.5 * pairwise_sq_dist(query, x_det)

        f_q = -self.eps * torch.logsumexp(
            log_b[None, :] + (g[None, :] - cost_qy) / self.eps, dim=1
        )
        p_q = -self.eps * torch.logsumexp(
            log_a[None, :] + (f_qq[None, :] - cost_qx) / self.eps, dim=1
        )
        return f_q - p_q

    def velocity(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute debiased Sinkhorn velocity ``T_{eps, q->p}(x) - T_{eps, q->q}(x)`` (Spec §1.4)."""
        del query_is_model
        _, g, f_qq, _ = self._solve_duals(model_samples, data_samples, need_pp=False)
        return self._velocity_from_duals(query, model_samples, data_samples, g, f_qq)

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute debiased Sinkhorn envelope potential ``f(x) - p(x)`` (Spec §1.4)."""
        del query_is_model
        _, g, f_qq, _ = self._solve_duals(model_samples, data_samples, need_pp=False)
        return self._potential_from_duals(query, model_samples, data_samples, g, f_qq)

    def value(self, model_samples: Tensor, data_samples: Tensor) -> Tensor:
        """Compute scalar debiased Sinkhorn divergence ``S_eps(q, p)`` (Spec §1.4)."""
        f, g, f_qq, f_pp = self._solve_duals(model_samples, data_samples, need_pp=True)
        assert f_pp is not None
        return f.mean() + g.mean() - f_qq.mean() - f_pp.mean()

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
        """Solve Sinkhorn duals once and compute velocity, optional potentials, and optional value."""
        del query_is_model
        f, g, f_qq, f_pp = self._solve_duals(model_samples, data_samples, need_pp=need_value)
        vel = self._velocity_from_duals(query, model_samples, data_samples, g, f_qq)
        pot = (
            self._potential_from_duals(query, model_samples, data_samples, g, f_qq)
            if need_potential
            else None
        )
        extra_pot = (
            self._potential_from_duals(extra_query, model_samples, data_samples, g, f_qq)
            if extra_query is not None
            else None
        )
        val = (
            (f.mean() + g.mean() - f_qq.mean() - f_pp.mean())
            if (need_value and f_pp is not None)
            else None
        )
        return FieldEvaluation(
            velocity=vel,
            potential=pot,
            extra_potential=extra_pot,
            value=val,
        )
