"""Sliced Wasserstein drift field with closed-form off-sample potential (Spec §1.4)."""

from __future__ import annotations

import torch
from torch import Tensor

from src.fields.base import Field, FieldEvaluation


class SlicedWassersteinField(Field):
    """Sliced Wasserstein-2 gradient-flow velocity and exact C^1 potential (Spec §1.4).

    For each unit projection ``theta_l ~ Unif(S^{d-1})``:
      1. Build piecewise-linear empirical CDF ``F_q`` and quantile ``F_p^{-1}``
         (supporting ``N != M``).
      2. Define the continuous piecewise-linear 1D map ``T_l = F_p^{-1} o F_q``
         on ``[a_0, a_{N-1}]``, extended constantly outside the sample range
         (yielding linear pull ``-(s - T_l(s))`` and convex quadratic potential).
      3. Integrate ``phi_l(s) = int_{a_0}^s (u - T_l(u)) du`` in closed form on
         every piece so ``-grad_x psi_SW(x) = v_SW(x)`` holds everywhere.
    """

    def __init__(
        self,
        name: str = "swd_128",
        num_projections: int = 128,
        fixed_projections: Tensor | None = None,
    ) -> None:
        super().__init__(name=name)
        self.num_projections = int(num_projections)
        self.fixed_projections = fixed_projections

    def sample_projections(
        self,
        dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return ``[L, d]`` unit projection vectors on ``S^{d-1}``."""
        if self.fixed_projections is not None:
            proj = self.fixed_projections.detach().to(device=device, dtype=dtype)
            return proj / torch.linalg.vector_norm(proj, dim=-1, keepdim=True).clamp_min(1e-12)

        raw = torch.randn((self.num_projections, dim), device=device, dtype=dtype)
        norms = torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp_min(1e-12)
        return raw / norms

    @staticmethod
    def _fit_1d_maps(
        model_samples: Tensor,
        data_samples: Tensor,
        theta: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Build 1D piecewise-linear maps ``T_l`` and knot potentials ``phi_knots``.

        Args:
            model_samples: ``[N, d]`` detached model batch.
            data_samples: ``[M, d]`` detached data batch.
            theta: ``[L, d]`` detached unit projection directions.

        Returns:
            a: ``[L, N]`` sorted model projections.
            b: ``[L, N]`` matched target quantile values ``T_l(a)``.
            slopes: ``[L, max(N - 1, 1)]`` piecewise slopes ``(b_{k+1} - b_k) / (a_{k+1} - a_k)``.
            phi_knots: ``[L, N]`` cumulative integrals ``phi_l(a_k)`` with ``phi_l(a_0) = 0``.
        """
        x_det = model_samples.detach()
        y_det = data_samples.detach()
        n = x_det.shape[0]
        m = y_det.shape[0]

        # Project along each direction: [L, N] and [L, M].
        a, _ = torch.sort((x_det @ theta.T).T.contiguous(), dim=1)
        r, _ = torch.sort((y_det @ theta.T).T.contiguous(), dim=1)

        if n == m:
            b = r
        elif n == 1:
            # Map single model point to the median of the data projection.
            mid = 0.5 * (m - 1)
            j0 = int(mid)
            j1 = min(j0 + 1, m - 1)
            frac = mid - j0
            b = ((1.0 - frac) * r[:, j0 : j0 + 1] + frac * r[:, j1 : j1 + 1]).contiguous()
        else:
            # Uniform quantile grid p_i = i / (N - 1) evaluated on linear quantile F_p^{-1}.
            u = torch.linspace(0.0, float(m - 1), steps=n, device=a.device, dtype=a.dtype)
            j0 = torch.floor(u).to(torch.long)
            j1 = torch.clamp(j0 + 1, max=m - 1)
            frac = (u - j0.to(a.dtype))[None, :]  # [1, N]
            b = (1.0 - frac) * r[:, j0] + frac * r[:, j1]

        if n == 1:
            slopes = torch.zeros((theta.shape[0], 1), device=a.device, dtype=a.dtype)
            phi_knots = torch.zeros_like(a)
            return a, b, slopes, phi_knots

        da = a[:, 1:] - a[:, :-1]  # [L, N - 1]
        db = b[:, 1:] - b[:, :-1]  # [L, N - 1]
        slopes = torch.where(da > 0.0, db / da.clamp_min(1e-30), torch.zeros_like(da))

        # Exact integral of linear function u - T_l(u) on each segment [a_k, a_{k+1}].
        seg_integral = 0.5 * ((a[:, :-1] - b[:, :-1]) + (a[:, 1:] - b[:, 1:])) * da
        phi_knots = torch.zeros_like(a)
        phi_knots[:, 1:] = torch.cumsum(seg_integral, dim=1)
        return a, b, slopes, phi_knots

    @staticmethod
    def _eval_1d_map_and_potential(
        s: Tensor,
        a: Tensor,
        b: Tensor,
        slopes: Tensor,
        phi_knots: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate ``T_l(s)`` and ``phi_l(s)`` for query projections ``s`` of shape ``[L, Q]``.

        Outside ``[a_0, a_{N-1}]``, ``T_l`` is held constant at ``b_0`` / ``b_{N-1}``, so
        ``u - T_l(u)`` grows linearly and ``phi_l(s)`` grows quadratically.
        """
        n = a.shape[1]
        if n == 1:
            a0 = a[:, 0:1]
            b0 = b[:, 0:1]
            delta = s - a0
            t_s = b0.expand_as(s)
            phi_s = (a0 - b0) * delta + 0.5 * (delta * delta)
            return t_s, phi_s

        # searchsorted locates the first knot >= s (detached index; phi_l is C^1 at knots).
        idx = torch.searchsorted(a, s.detach(), right=False)  # [L, Q] in 0..N

        left_mask = idx == 0
        right_mask = idx == n

        # Interior segment index k in 0..N-2 for knots a_k < s <= a_{k+1}.
        seg_k = (idx - 1).clamp(min=0, max=n - 2)
        ak = a.gather(1, seg_k)
        bk = b.gather(1, seg_k)
        mk = slopes.gather(1, seg_k)
        phik = phi_knots.gather(1, seg_k)

        delta_mid = s - ak
        t_mid = bk + mk * delta_mid
        phi_mid = phik + (ak - bk) * delta_mid + 0.5 * (1.0 - mk) * (delta_mid * delta_mid)

        # Left tail (s <= a_0): T(u) = b_0, phi'(u) = u - b_0.
        a0 = a[:, 0:1]
        b0 = b[:, 0:1]
        delta_left = s - a0
        t_left = b0.expand_as(s)
        phi_left = phi_knots[:, 0:1] + (a0 - b0) * delta_left + 0.5 * (delta_left * delta_left)

        # Right tail (s > a_{N-1}): T(u) = b_{N-1}, phi'(u) = u - b_{N-1}.
        a_last = a[:, -1:]
        b_last = b[:, -1:]
        delta_right = s - a_last
        t_right = b_last.expand_as(s)
        phi_right = (
            phi_knots[:, -1:]
            + (a_last - b_last) * delta_right
            + 0.5 * (delta_right * delta_right)
        )

        t_s = torch.where(left_mask, t_left, torch.where(right_mask, t_right, t_mid))
        phi_s = torch.where(left_mask, phi_left, torch.where(right_mask, phi_right, phi_mid))
        return t_s, phi_s

    def velocity(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute ``v_SW(x) = -(1/L) sum_l (<theta_l, x> - T_l(<theta_l, x>)) theta_l`` (Spec §1.4)."""
        del query_is_model
        theta = self.sample_projections(query.shape[1], query.device, query.dtype)
        a, b, slopes, phi_knots = self._fit_1d_maps(model_samples, data_samples, theta)
        s = (query @ theta.T).T.contiguous()  # [L, Q]
        t_s, _ = self._eval_1d_map_and_potential(s, a, b, slopes, phi_knots)
        # -(s - T(s))^T @ theta / L has shape [Q, d].
        return -((s - t_s).T @ theta) / float(theta.shape[0])

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute closed-form C^1 potential ``psi_SW(x) = (1/L) sum_l phi_l(<theta_l, x>)`` (Spec §1.4)."""
        del query_is_model
        theta = self.sample_projections(query.shape[1], query.device, query.dtype)
        a, b, slopes, phi_knots = self._fit_1d_maps(model_samples, data_samples, theta)
        s = (query @ theta.T).T.contiguous()  # [L, Q]
        _, phi_s = self._eval_1d_map_and_potential(s, a, b, slopes, phi_knots)
        return phi_s.mean(dim=0)

    def value(self, model_samples: Tensor, data_samples: Tensor) -> Tensor:
        """Compute ``0.5 * SW_2^2(q, p)`` averaged over ``L`` projections (Spec §1.4)."""
        theta = self.sample_projections(
            model_samples.shape[1], model_samples.device, model_samples.dtype
        )
        a, b, _, _ = self._fit_1d_maps(model_samples, data_samples, theta)
        return 0.5 * ((a - b) ** 2).mean()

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
        """Share one set of random projections across velocity, potentials, and value."""
        del query_is_model
        theta = self.sample_projections(query.shape[1], query.device, query.dtype)
        a, b, slopes, phi_knots = self._fit_1d_maps(model_samples, data_samples, theta)
        s = (query @ theta.T).T.contiguous()  # [L, Q]
        t_s, phi_s = self._eval_1d_map_and_potential(s, a, b, slopes, phi_knots)
        vel = -((s - t_s).T @ theta) / float(theta.shape[0])
        pot = phi_s.mean(dim=0) if need_potential else None
        extra_pot = None
        if extra_query is not None:
            s_extra = (extra_query @ theta.T).T.contiguous()
            _, phi_extra = self._eval_1d_map_and_potential(
                s_extra, a, b, slopes, phi_knots
            )
            extra_pot = phi_extra.mean(dim=0)
        val = 0.5 * ((a - b) ** 2).mean() if need_value else None
        return FieldEvaluation(
            velocity=vel,
            potential=pot,
            extra_potential=extra_pot,
            value=val,
        )
