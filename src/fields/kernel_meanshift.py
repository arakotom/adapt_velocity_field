"""Kernel mean-shift drifting baseline from Deng et al. (2026) (Spec §1.2, §1.4)."""

from __future__ import annotations

import torch
from torch import Tensor

from src.fields.base import Field, pairwise_sq_dist


class KernelMeanShiftField(Field):
    """Non-conservative kernel mean-shift drift field (Spec §1.2 & §1.4).

    Single temperature ``tau`` with kernel ``k(x, y) = exp(-||x - y||_2 / tau)``:
        ``V^{ms}_tau(x) = E_p[k(x, y^+)(y^+ - x)] / E_p[k(x, y^+)]``
                        ``- E_q[k(x, y^-)(y^- - x)] / E_q[k(x, y^-)]``.
    Multi-temperature ``ms_multi`` sums ``V^{ms}_tau`` across all ``taus``.
    """

    has_potential: bool = False
    has_discrepancy: bool = False

    def __init__(
        self,
        name: str = "ms_tau0.5",
        taus: list[float] | tuple[float, ...] = (0.5,),
        extra_softmax: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.taus = tuple(float(t) for t in taus)
        self.extra_softmax = bool(extra_softmax)

    def _single_tau_velocity(
        self,
        query: Tensor,
        x_det: Tensor,
        y_det: Tensor,
        dist_pos: Tensor,
        dist_neg: Tensor,
        tau: float,
        *,
        query_is_model: bool,
    ) -> Tensor:
        """Compute kernel mean-shift drift for a single temperature ``tau``."""
        q_len = query.shape[0]
        n = x_det.shape[0]
        m = y_det.shape[0]

        logits_pos = -dist_pos / tau  # [Q, M]
        logits_neg = -dist_neg / tau  # [Q, N]

        if query_is_model:
            if q_len > n:
                raise ValueError(
                    f"query_is_model=True requires Q <= N, got Q={q_len}, N={n}"
                )
            if n < 2:
                raise ValueError("Self-masked mean-shift requires N >= 2 model samples.")
            eye = torch.eye(q_len, n, dtype=torch.bool, device=query.device)
            logits_neg = logits_neg.masked_fill(eye, float("-inf"))

        if not self.extra_softmax:
            # Standard row-softmax normalization (Spec §1.2):
            # sum_j w_pos (y_j - x) - sum_k w_neg (x_k - x) = w_pos @ y - w_neg @ x_model.
            w_pos = torch.softmax(logits_pos, dim=1)
            w_neg = torch.softmax(logits_neg, dim=1)
            return (w_pos @ y_det) - (w_neg @ x_det)

        # Doubly-normalized variant (Deng et al. 2026 Appendix A.1; see NOTES.md):
        # geometric mean of row softmax (over y^+, y^-) and column softmax (over queries x).
        logits_all = torch.cat([logits_pos, logits_neg], dim=1)  # [Q, M + N]
        a_row = torch.softmax(logits_all, dim=1)
        a_col = torch.softmax(logits_all, dim=0)
        aff = torch.sqrt((a_row * a_col).clamp_min(0.0))

        aff_pos = aff[:, :m]
        aff_neg = aff[:, m:]
        # Cross-scale so attraction and repulsion weights sum identically per query,
        # ensuring the -x terms cancel and V = 0 on identical batches.
        w_pos = aff_pos * aff_neg.sum(dim=1, keepdim=True)
        w_neg = aff_neg * aff_pos.sum(dim=1, keepdim=True)
        return (w_pos @ y_det) - (w_neg @ x_det)

    def velocity(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute kernel mean-shift drift summed over configured temperatures (Spec §1.2, §1.4)."""
        x_det = model_samples.detach()
        y_det = data_samples.detach()

        # Clamp squared distance to 0 before sqrt; add 0 so identical points have exact dist 0.
        dist_pos = torch.sqrt(pairwise_sq_dist(query, y_det).clamp_min(0.0))
        dist_neg = torch.sqrt(pairwise_sq_dist(query, x_det).clamp_min(0.0))

        total = torch.zeros_like(query)
        for tau in self.taus:
            total = total + self._single_tau_velocity(
                query,
                x_det,
                y_det,
                dist_pos,
                dist_neg,
                tau,
                query_is_model=query_is_model,
            )
        return total

    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Kernel mean-shift is non-conservative and has no scalar potential (Spec §1.3, §2.2)."""
        raise NotImplementedError(
            f"Field {self.name!r} (kernel mean-shift) is non-conservative and has no potential."
        )

    def value(self, model_samples: Tensor, data_samples: Tensor) -> Tensor:
        """Kernel mean-shift has no associated discrepancy functional; returns NaN."""
        return torch.tensor(
            float("nan"), device=model_samples.device, dtype=model_samples.dtype
        )
