"""Drift field implementations and factory (Spec §1.4, §2.2)."""

from __future__ import annotations

from typing import Any

from src.fields.base import Field, FieldEvaluation, pairwise_sq_dist
from src.fields.kernel_meanshift import KernelMeanShiftField
from src.fields.mmd import EnergyDistanceField, IMQMMDField
from src.fields.sinkhorn import SinkhornField, unrolled_sinkhorn_divergence
from src.fields.sliced_wasserstein import SlicedWassersteinField
from src.fields.w2_exact import ExactW2Field


def build_field(field_name: str, fields_cfg: dict[str, Any]) -> Field:
    """Instantiate a named drift field from the ``fields`` block of an experiment JSON."""
    if field_name not in fields_cfg:
        raise KeyError(f"Unknown field {field_name!r}; available: {sorted(fields_cfg)}")
    cfg = fields_cfg[field_name]

    if field_name == "w2_exact":
        return ExactW2Field(
            name=field_name,
            num_iter_max=int(cfg["num_iter_max"]),
        )
    if field_name.startswith("swd"):
        return SlicedWassersteinField(
            name=field_name,
            num_projections=int(cfg["num_projections"]),
        )
    if field_name.startswith("sinkhorn"):
        return SinkhornField(
            name=field_name,
            eps=float(cfg["eps"]),
            tol=float(cfg["tol"]),
            scaling_ratio=float(cfg["scaling_ratio"]),
            iters_per_scale=int(cfg["iters_per_scale"]),
            max_iters_final=int(cfg["max_iters_final"]),
            use_eps_scaling=bool(cfg.get("use_eps_scaling", True)),
        )
    if field_name == "energy":
        return EnergyDistanceField(
            name=field_name,
            delta=float(cfg["delta"]),
            statistic=str(cfg["statistic"]),  # type: ignore[arg-type]
        )
    if field_name.startswith("imq"):
        return IMQMMDField(
            name=field_name,
            sigmas=[float(s) for s in cfg["sigmas"]],
            statistic=str(cfg["statistic"]),  # type: ignore[arg-type]
        )
    if field_name.startswith("ms_"):
        return KernelMeanShiftField(
            name=field_name,
            taus=[float(t) for t in cfg["taus"]],
            extra_softmax=bool(cfg["extra_softmax"]),
            scale_mode=str(cfg.get("scale_mode", "fixed")),
            knn_k=cfg.get("knn_k"),
        )
    raise ValueError(f"Unsupported field name pattern: {field_name!r}")


__all__ = [
    "ExactW2Field",
    "Field",
    "FieldEvaluation",
    "EnergyDistanceField",
    "IMQMMDField",
    "KernelMeanShiftField",
    "SinkhornField",
    "SlicedWassersteinField",
    "build_field",
    "pairwise_sq_dist",
    "unrolled_sinkhorn_divergence",
]
