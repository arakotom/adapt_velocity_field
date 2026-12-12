"""Base interface and shared math helpers for drift fields (Spec §1.1, §1.4, §2.2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import Tensor


# Threshold on Q * M * d above which pairwise squared distances chunk over rows
# to keep peak memory bounded (e.g., 2048 x 2048 x 32 evaluation in Exp D).
_PAIRWISE_CHUNK_ELEMENTS = 16_777_216


def pairwise_sq_dist(a: Tensor, b: Tensor) -> Tensor:
    """Compute exact pairwise squared Euclidean distances ``||a_i - b_j||_2^2``.

    Uses explicit differences ``(a_i - b_j)^2`` rather than ``||a||^2 + ||b||^2 - 2 a.b``
    to avoid catastrophic cancellation near zero distance and to keep autograd
    well-defined at ``a_i == b_j``.
    """
    num_a, dim = a.shape
    num_b = b.shape[0]
    if num_a * num_b * dim <= _PAIRWISE_CHUNK_ELEMENTS:
        diff = a[:, None, :] - b[None, :, :]
        return (diff * diff).sum(dim=-1)

    chunk_size = max(1, _PAIRWISE_CHUNK_ELEMENTS // max(1, num_b * dim))
    chunks: list[Tensor] = []
    for start in range(0, num_a, chunk_size):
        end = min(start + chunk_size, num_a)
        diff = a[start:end, None, :] - b[None, :, :]
        chunks.append((diff * diff).sum(dim=-1))
    return torch.cat(chunks, dim=0)


@dataclass
class FieldEvaluation:
    """Bundled output of a single field evaluation so shared work (e.g. Sinkhorn
    duals or SWD projections) is computed once per iteration."""

    velocity: Tensor  # [Q, d]
    potential: Tensor | None = None  # [Q]
    extra_potential: Tensor | None = None  # [Q_extra]
    value: Tensor | None = None  # scalar


class Field(ABC):
    """Abstract drift field implementing Spec §2.2 interface.

    Convention (Spec §1.1):
        ``v[q](x)`` and ``psi[q](x)`` are functions of the query point ``x``,
        with the empirical measures (``model_samples``, ``data_samples``),
        duals, and random projections held fixed and detached.
    """

    name: str
    has_potential: bool = True
    has_discrepancy: bool = True

    def __init__(self, name: str) -> None:
        self.name = name
        self.last_info: dict[str, float] = {}

    @abstractmethod
    def velocity(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute drift velocity ``v(query)`` of shape ``[Q, d]`` (Spec §2.2)."""

    @abstractmethod
    def potential(
        self,
        query: Tensor,
        model_samples: Tensor,
        data_samples: Tensor,
        *,
        query_is_model: bool = False,
    ) -> Tensor:
        """Compute scalar first-variation potential ``psi(query)`` of shape ``[Q]`` (Spec §2.2)."""

    @abstractmethod
    def value(
        self,
        model_samples: Tensor,
        data_samples: Tensor,
    ) -> Tensor:
        """Compute scalar discrepancy estimate ``D_k(q, p)`` (Spec §2.2)."""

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
        """Compute velocity and optionally potential, extra-query potential, and value.

        Subclasses with expensive measure-level solves (Sinkhorn) or stochastic
        projections (SWD) override this to share state across all outputs.
        """
        vel = self.velocity(
            query, model_samples, data_samples, query_is_model=query_is_model
        )
        pot = (
            self.potential(
                query, model_samples, data_samples, query_is_model=query_is_model
            )
            if (need_potential and self.has_potential)
            else None
        )
        extra_pot = (
            self.potential(
                extra_query, model_samples, data_samples, query_is_model=False
            )
            if (extra_query is not None and self.has_potential)
            else None
        )
        val = (
            self.value(model_samples, data_samples)
            if (need_value and self.has_discrepancy)
            else None
        )
        return FieldEvaluation(
            velocity=vel,
            potential=pot,
            extra_potential=extra_pot,
            value=val,
        )
