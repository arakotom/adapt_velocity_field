"""Canonical short display names and core method ordering shared across tables and plots."""

from __future__ import annotations

CORE_METHODS: list[str] = [
    "vsnr_schedule_nosinkhorn_wide",
    "vsnr_calibrated_convex",
    "vsnr_handoff_wide",
    "vsnr_handoff_multi",
    "additive_sum_handoff_wide",
    "additive_sum_handoff_multi",
    "hand_schedule_handoff_wide",
    "hand_schedule_handoff_multi",
    "vsnr_convex",
    "vsnr_gated_drifting_centered",
    "vsnr_gated_drifting_anchored",
    "vsnr_gated_drifting_2x",
    "vsnr_with_drifting_2x",
    "vsnr_drifting_multi_2x",
    "vsnr_drifting_wide_2x",
    "additive_sum_nosinkhorn_wide",
    "imq_wide",
    "energy",
    "swd_128",
    "ms_tau0.5",
    "ms_multi",
    "ms_wide",
    "ms_wide_doubly",
    "ms_multi_doubly",
    "ms_wide5_doubly",
    "sinkhorn_eps0.01_100",
]

SHORT_NAMES: dict[str, str] = {
    "vsnr_schedule_nosinkhorn_wide": "VSNR",
    "vsnr_calibrated_convex": "VSNR-Cal",
    "vsnr_handoff_wide": "VSNR-Handoff",
    "vsnr_handoff_multi": "VSNR-Handoff-3",
    "additive_sum_handoff_wide": "FixedSum-Handoff",
    "additive_sum_handoff_multi": "FixedSum-Handoff-3",
    "hand_schedule_handoff_wide": "OpenLoop-Handoff",
    "hand_schedule_handoff_multi": "OpenLoop-Handoff-3",
    "vsnr_convex": "VSNR-Convex",
    "vsnr_gated_drifting_centered": "VSNR-Gated",
    "vsnr_gated_drifting_anchored": "VSNR-Anchored",
    "vsnr_gated_drifting_2x": "VSNR-Gated-2x",
    "vsnr_with_drifting_2x": "VSNR-2x",
    "vsnr_drifting_multi_2x": "VSNR-Drift-3",
    "vsnr_drifting_wide_2x": "VSNR-Drift-5",
    "additive_sum_nosinkhorn_wide": "FixedSum",
    "imq_wide": "IMQ-wide",
    "imq": "IMQ",
    "energy": "Energy",
    "swd_128": "SWD",
    "ms_tau0.5": "Drifting-0.5",
    "ms_multi": "Drifting-multi",
    "ms_wide": "Drifting-wide",
    "ms_wide_doubly": "Drifting-wide-2x",
    "ms_multi_doubly": "Drifting-multi-2x",
    "ms_wide5_doubly": "Drifting-5-2x",
    "ms_tau0.1": "Drifting-0.1",
    "ms_tau2.0": "Drifting-2.0",
    "sinkhorn_eps0.25": "Sinkhorn",
    "sinkhorn_eps0.01_100": "Sinkhorn-100",
    "sinkhorn_eps1.0_30": "Sinkhorn-1.0-30",
    "sinkhorn_eps0.05": "Sinkhorn-0.05",
    "sinkhorn_eps2.0": "Sinkhorn-2.0",
    "w2_exact": "W2-exact",
    "vsnr_schedule_4field": "VSNR-4field",
    "vsnr_schedule": "VSNR-Sinkhorn",
    "vsnr_schedule_nosinkhorn": "VSNR-narrow",
    "vsnr_gated_drifting": "VSNR-Gated-unanchored",
    "additive_sum": "FixedSum-Sinkhorn",
    "additive_sum_4field": "FixedSum-4field",
    "hand_schedule": "HandSchedule",
}


def short_name(method: str) -> str:
    """Return the canonical short display name for a config method key."""
    if method in SHORT_NAMES:
        return SHORT_NAMES[method]
    if method.startswith("ms_"):
        return "Drifting-" + method[3:]
    return method
