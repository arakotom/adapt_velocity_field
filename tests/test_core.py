"""Core mathematical invariant unit tests (Spec Section 2.6).

Written according to Spec §2.6 without loosened thresholds or skipped assertions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from src.calibration import FieldCalibration, calibrate_field
from src.combiners import AdditiveSumCombiner, PotentialLSECombiner, SNRGlobalCombiner
from src.distributions import build_distribution
from src.drifting import drifting_loss
from src.fields import (
    EnergyDistanceField,
    ExactW2Field,
    IMQMMDField,
    KernelMeanShiftField,
    SinkhornField,
    SlicedWassersteinField,
    unrolled_sinkhorn_divergence,
)
from src.generator import ResidualMLPGenerator


def test_1_sinkhorn_envelope_exactness() -> None:
    """Test 1 (Spec §2.6): detached-dual velocity matches -N * grad_x S_eps from unrolled autograd."""
    gen = torch.Generator(device="cpu").manual_seed(11)
    n, m, d = 64, 64, 2
    eps = 0.5
    x = torch.randn((n, d), generator=gen, dtype=torch.float64)
    y = torch.randn((m, d), generator=gen, dtype=torch.float64) + torch.tensor(
        [1.5, -0.5], dtype=torch.float64
    )

    field = SinkhornField(
        name="sinkhorn_test",
        eps=eps,
        tol=1e-8,
        scaling_ratio=0.5,
        iters_per_scale=10,
        max_iters_final=5000,
    )
    v_env = field.velocity(x.detach(), x.detach(), y.detach(), query_is_model=True)

    x_var = x.detach().clone().requires_grad_(True)
    s_eps = unrolled_sinkhorn_divergence(
        x_var, y.detach(), eps=eps, num_iters=500, tol=1e-10
    )
    (grad_x,) = torch.autograd.grad(s_eps, x_var)
    v_unrolled = -float(n) * grad_x

    rel_err = float(
        (torch.linalg.norm(v_env - v_unrolled) / torch.linalg.norm(v_unrolled)).item()
    )
    assert rel_err < 1e-4


def test_2_sinkhorn_far_field_convergence() -> None:
    """Test 2 (Spec §2.6): eps=0.05 with eps-scaling converges to <1e-4 on Exp B far-field."""
    exp_b_path = Path(__file__).resolve().parent.parent / "configs" / "exp_b.json"
    with exp_b_path.open("r", encoding="utf-8") as fh:
        exp_b_cfg = json.load(fh)
    dist_b = build_distribution(exp_b_cfg["distribution"])

    gen = torch.Generator(device="cpu").manual_seed(22)
    x = torch.randn((128, 2), generator=gen, dtype=torch.float32)
    y = dist_b.sample(128, generator=gen, device="cpu", dtype=torch.float32)

    field = SinkhornField(
        name="sinkhorn_eps0.05",
        eps=0.05,
        tol=1e-4,
        scaling_ratio=0.5,
        iters_per_scale=10,
        max_iters_final=2000,
    )
    vel = field.velocity(x, x, y, query_is_model=True)

    assert torch.isfinite(vel).all()
    assert "sinkhorn_iters" in field.last_info
    assert field.last_info["sinkhorn_iters"] > 0
    assert "sinkhorn_marginal_err" in field.last_info
    assert field.last_info["sinkhorn_marginal_err"] < 1e-4


def test_3_swd_gradient_consistency() -> None:
    """Test 3 (Spec §2.6): autograd -grad psi_SW matches sorted-matching velocity to 1e-6."""
    gen = torch.Generator(device="cpu").manual_seed(33)
    n, d, num_proj = 64, 2, 32
    x = torch.randn((n, d), generator=gen, dtype=torch.float64)
    y = torch.randn((n, d), generator=gen, dtype=torch.float64) + torch.tensor(
        [2.0, -1.0], dtype=torch.float64
    )

    raw_theta = torch.randn((num_proj, d), generator=gen, dtype=torch.float64)
    theta = raw_theta / torch.linalg.vector_norm(raw_theta, dim=-1, keepdim=True)

    field = SlicedWassersteinField(
        name="swd_test",
        num_projections=num_proj,
        fixed_projections=theta,
    )

    # Analytic sorted-matching velocity for N == M with the same projections theta.
    proj_x = x @ theta.T  # [N, L]
    proj_y = y @ theta.T  # [N, L]
    _, order_x = torch.sort(proj_x, dim=0)
    sorted_y, _ = torch.sort(proj_y, dim=0)
    matched_y = torch.empty_like(proj_x)
    matched_y.scatter_(0, order_x, sorted_y)
    v_sorted = -((proj_x - matched_y) @ theta) / float(num_proj)

    x_var = x.detach().clone().requires_grad_(True)
    psi = field.potential(x_var, x.detach(), y.detach())
    (grad_x,) = torch.autograd.grad(psi.sum(), x_var)
    v_autograd = -grad_x
    v_direct = field.velocity(x.detach(), x.detach(), y.detach())

    assert float(torch.max(torch.abs(v_autograd - v_sorted)).item()) < 1e-6
    assert float(torch.max(torch.abs(v_direct - v_sorted)).item()) < 1e-6


@pytest.mark.parametrize("field_kind", ["imq", "energy"])
def test_4_u_stat_conditional_equilibrium(field_kind: str) -> None:
    """Test 4 (Spec §2.6): U-stat conditional equilibrium vs. biased V-stat over 5000 draws."""
    if field_kind == "imq":
        u_field = IMQMMDField(name="imq_u", sigmas=(0.15, 0.5, 1.5), statistic="u")
        v_field = IMQMMDField(name="imq_v", sigmas=(0.15, 0.5, 1.5), statistic="v")
    else:
        u_field = EnergyDistanceField(name="energy_u", delta=1e-6, statistic="u")
        v_field = EnergyDistanceField(name="energy_v", delta=1e-6, statistic="v")

    # 16 fixed non-origin query points on two concentric rings (r = 0.8 and r = 1.6).
    queries_list: list[list[float]] = []
    for radius in (0.8, 1.6):
        for k in range(8):
            angle = 2.0 * math.pi * k / 8.0
            queries_list.append([radius * math.cos(angle), radius * math.sin(angle)])
    queries = torch.tensor(queries_list, dtype=torch.float64)  # [16, 2]

    batch_size = 8
    num_draws = 5000
    gen = torch.Generator(device="cpu").manual_seed(44 if field_kind == "imq" else 45)

    # Pre-sample independent (B - 1) other model particles (query not in set) and B data particles.
    other_models = torch.randn((num_draws, batch_size - 1, 2), generator=gen, dtype=torch.float64)
    data_batches = torch.randn((num_draws, batch_size, 2), generator=gen, dtype=torch.float64)

    u_drifts = torch.empty((num_draws, 16, 2), dtype=torch.float64)
    v_drifts = torch.empty((num_draws, 16, 2), dtype=torch.float64)

    for r in range(num_draws):
        other_m = other_models[r]
        data_b = data_batches[r]
        for q_idx in range(16):
            q_pt = queries[q_idx : q_idx + 1]  # [1, 2]
            model_b = torch.cat([q_pt, other_m], dim=0)  # [B, 2]
            u_drifts[r, q_idx] = u_field.velocity(
                q_pt, model_b, data_b, query_is_model=True
            )[0]
            v_drifts[r, q_idx] = v_field.velocity(
                q_pt, model_b, data_b, query_is_model=True
            )[0]

    # Exact 99% chi-square critical value for 2D mean vector: -2 * ln(0.01) ~= 9.21034.
    chi2_99 = -2.0 * math.log(0.01)

    v_sig_nonzero = 0
    for q_idx in range(16):
        # U-statistic: must lie within 99% confidence ellipse of 0 at every query.
        u_samples = u_drifts[:, q_idx, :]  # [R, 2]
        u_mean = u_samples.mean(dim=0)
        u_centered = u_samples - u_mean
        u_cov = (u_centered.T @ u_centered) / float(num_draws - 1)
        u_t2 = float(num_draws * (u_mean @ torch.linalg.solve(u_cov, u_mean)).item())
        assert u_t2 <= chi2_99, f"{field_kind} U-stat failed 99% CI at query {q_idx}: T^2={u_t2:.3f}"

        # V-statistic: check significance outside 99% confidence ellipse.
        v_samples = v_drifts[:, q_idx, :]
        v_mean = v_samples.mean(dim=0)
        v_centered = v_samples - v_mean
        v_cov = (v_centered.T @ v_centered) / float(num_draws - 1)
        v_t2 = float(num_draws * (v_mean @ torch.linalg.solve(v_cov, v_mean)).item())
        if v_t2 > chi2_99:
            v_sig_nonzero += 1

    # V-statistic must be significantly nonzero at most queries.
    assert v_sig_nonzero >= 12, (
        f"{field_kind} V-stat only significant at {v_sig_nonzero}/16 queries"
    )


def test_5_zero_drift_identical_batches() -> None:
    """Test 5 (Spec §2.6): ||V||_inf < 1e-6 on identical batches (Sinkhorn < 1e-3)."""
    gen = torch.Generator(device="cpu").manual_seed(55)
    x = torch.randn((32, 2), generator=gen, dtype=torch.float64)

    raw_theta = torch.randn((32, 2), generator=gen, dtype=torch.float64)
    theta = raw_theta / torch.linalg.vector_norm(raw_theta, dim=-1, keepdim=True)

    fields = [
        ExactW2Field(),
        SlicedWassersteinField(num_projections=32, fixed_projections=theta),
        SinkhornField(eps=0.25, tol=1e-5),
        EnergyDistanceField(delta=1e-6, statistic="u"),
        IMQMMDField(sigmas=(0.15, 0.5, 1.5), statistic="u"),
        IMQMMDField(name="imq_wide", sigmas=(0.15, 0.5, 1.5, 5.0, 20.0), statistic="u"),
        KernelMeanShiftField(name="ms_tau0.5", taus=(0.5,), extra_softmax=False),
        KernelMeanShiftField(name="ms_multi", taus=(0.1, 0.5, 2.0), extra_softmax=False),
        KernelMeanShiftField(name="ms_extra", taus=(0.5,), extra_softmax=True),
    ]

    for field in fields:
        # Evaluate field operator symmetrically on identical empirical measures (see NOTES.md).
        v = field.velocity(x, x, x, query_is_model=False)
        max_abs = float(v.abs().max().item())
        tol = 1e-3 if isinstance(field, SinkhornField) else 1e-6
        assert max_abs < tol, f"Field {field.name} had ||V||_inf={max_abs:.3e} >= {tol}"


def test_6_combiner_equals_neg_grad_potential() -> None:
    """Test 6 (Spec §2.6): snr_global, additive_sum, and potential_lse match -grad(Psi) to 1e-6."""
    gen = torch.Generator(device="cpu").manual_seed(66)
    x = torch.randn((32, 2), generator=gen, dtype=torch.float64)
    y = torch.randn((32, 2), generator=gen, dtype=torch.float64) + torch.tensor(
        [3.0, -1.5], dtype=torch.float64
    )

    raw_theta = torch.randn((32, 2), generator=gen, dtype=torch.float64)
    theta = raw_theta / torch.linalg.vector_norm(raw_theta, dim=-1, keepdim=True)

    fields = [
        EnergyDistanceField(name="energy", delta=1e-6, statistic="u"),
        SinkhornField(name="sinkhorn_eps0.25", eps=0.25, tol=1e-8, max_iters_final=5000),
        IMQMMDField(name="imq", sigmas=(0.15, 0.5, 1.5), statistic="u"),
        SlicedWassersteinField(name="swd_128", num_projections=32, fixed_projections=theta),
    ]
    cals = {
        "energy": FieldCalibration(sigma_v=0.4, mu_null=0.01, sigma_null=0.05, s_psi=0.3),
        "sinkhorn_eps0.25": FieldCalibration(
            sigma_v=0.7, mu_null=0.02, sigma_null=0.08, s_psi=0.5
        ),
        "imq": FieldCalibration(sigma_v=0.25, mu_null=0.005, sigma_null=0.02, s_psi=0.15),
        "swd_128": FieldCalibration(sigma_v=0.6, mu_null=0.03, sigma_null=0.06, s_psi=0.4),
    }

    combiners = [
        SNRGlobalCombiner(fields, cals, scale_mode="null", tau=3.0, ema_decay=0.9),
        SNRGlobalCombiner(fields, cals, scale_mode="vel", tau=3.0, ema_decay=0.9),
        AdditiveSumCombiner(fields, cals),
        PotentialLSECombiner(fields, cals, beta=1.0, anchor="p", prior_mode="uniform"),
        PotentialLSECombiner(fields, cals, beta=1.0, anchor="q", prior_mode="uniform"),
    ]

    for comb in combiners:
        res = comb.combine(
            x.detach(),
            x.detach(),
            y.detach(),
            iteration=0,
            total_iterations=10,
            query_is_model=True,
            update_state=True,
        )
        x_var = x.detach().clone().requires_grad_(True)
        psi = comb.potential(x_var, x.detach(), y.detach(), query_is_model=True)
        (grad_x,) = torch.autograd.grad(psi.sum(), x_var)
        max_diff = float(torch.max(torch.abs(res.velocity - (-grad_x))).item())
        assert max_diff < 1e-6, (
            f"Combiner {comb.__class__.__name__} mismatch vs -grad(Psi): {max_diff:.3e}"
        )


def test_7_drifting_loss_gradient() -> None:
    """Test 7 (Spec §2.6): grad_theta L matches -(2*eta/N) sum_i J_i^T V(x_i) to 1e-6."""
    torch.manual_seed(77)
    n, d = 16, 2
    eta = 0.7

    generator = ResidualMLPGenerator(
        noise_dim=d, data_dim=d, num_blocks=1, width=16
    ).to(dtype=torch.float64)
    gen = torch.Generator(device="cpu").manual_seed(78)
    eps = torch.randn((n, d), generator=gen, dtype=torch.float64)
    y = torch.randn((n, d), generator=gen, dtype=torch.float64) + 2.0

    # Compute drift WITH grad_fn attached to x so any missing stop-gradient in drifting_loss fails.
    x = generator(eps)
    v_with_grad = IMQMMDField().velocity(x, x.detach(), y, query_is_model=True)
    assert v_with_grad.requires_grad

    generator.zero_grad(set_to_none=True)
    loss = drifting_loss(x, v_with_grad, eta=eta)
    loss.backward()

    params = dict(generator.named_parameters())

    def forward_from_params(param_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.func.functional_call(generator, param_dict, (eps,))

    jacs = torch.func.jacrev(forward_from_params)(params)
    v_det = v_with_grad.detach()

    for name, param in generator.named_parameters():
        assert param.grad is not None
        expected = -(2.0 * eta / float(n)) * torch.tensordot(
            v_det, jacs[name], dims=([0, 1], [0, 1])
        )
        max_err = float(torch.max(torch.abs(param.grad - expected)).item())
        assert max_err < 1e-6, f"Gradient mismatch for {name}: {max_err:.3e}"


def test_8_calibration_sanity() -> None:
    """Test 8 (Spec §2.6): at q = p with fresh batches, SNR_k in [0.8, 1.25] for every field."""
    exp_a_path = Path(__file__).resolve().parent.parent / "configs" / "exp_a.json"
    with exp_a_path.open("r", encoding="utf-8") as fh:
        exp_a_cfg = json.load(fh)
    dist_a = build_distribution(exp_a_cfg["distribution"])

    fields = [
        ExactW2Field(),
        SlicedWassersteinField(num_projections=128),
        SinkhornField(eps=0.25, tol=1e-4),
        EnergyDistanceField(delta=1e-6, statistic="u"),
        IMQMMDField(sigmas=(0.15, 0.5, 1.5), statistic="u"),
        KernelMeanShiftField(name="ms_tau0.5", taus=(0.5,), extra_softmax=False),
    ]

    batch_size = 256
    num_cal_pairs = 32
    num_fresh_pairs = 32

    for idx, field in enumerate(fields):
        cal = calibrate_field(
            field,
            dist_a,
            num_pairs=num_cal_pairs,
            batch_size=batch_size,
            seed=100 + idx,
            device="cpu",
            dtype=torch.float32,
        )

        # Evaluate SNR on fresh independent pairs drawn from q = p.
        fresh_gen = torch.Generator(device="cpu").manual_seed(5000 + idx)
        msq_vals: list[float] = []
        for _ in range(num_fresh_pairs):
            x = dist_a.sample(batch_size, generator=fresh_gen, device="cpu", dtype=torch.float32)
            y = dist_a.sample(batch_size, generator=fresh_gen, device="cpu", dtype=torch.float32)
            v = field.velocity(x, x, y, query_is_model=True)
            msq_vals.append(float((v * v).sum(dim=-1).mean().item()))

        fresh_rms = math.sqrt(sum(msq_vals) / float(len(msq_vals)))
        snr_k = fresh_rms / cal.sigma_v
        assert 0.8 <= snr_k <= 1.25, f"Field {field.name} fresh SNR_k={snr_k:.4f} outside [0.8, 1.25]"
