# %% [markdown]
# # Toy 8-Gaussian Drifting Comparison: `AdditiveSumCombiner` vs. `SNRGlobalCombiner`
#
# Interactive VS Code script (`# %%` cells) to step through the v3 drifting pipeline
# slowly and inspect every stage:
# 1. Target 8-Gaussian circle (toggle Exp `"A"` centered vs. `"B"` shifted to `(15, 0)`)
# 2. Triad fields (`energy`, `sinkhorn_eps0.25`, `imq`) & null-floor calibration (§1.6)
# 3. Initial drift quiver plot before training
# 4. Training baseline `AdditiveSumCombiner` (O3) vs. `SNRGlobalCombiner` (O1)
#    from identical initial generator weights and identical data/noise batches
# 5. Side-by-side comparison of W2, mode KL, variance ratio, telemetry, and samples

# %%
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.calibration import FieldCalibration, calibrate_field, estimate_w2_null_floor
from src.combiners import AdditiveSumCombiner, Combiner, SNRGlobalCombiner
from src.diagnostics import compute_mode_metrics, compute_w2
from src.distributions import build_distribution
from src.drifting import drifting_train_step
from src.fields import build_field
from src.generator import EMAGenerator, ResidualMLPGenerator

# --- Editable knobs ---
EXP = "B"  # "A" = centered 8-Gaussian circle; "B" = shifted to (15, 0)
SEED = 0
NUM_ITERATIONS = 3000  # Increase (e.g. 10000-20000) for full convergence
BATCH_SIZE = 256  # Smaller than 512 for snappy interactive CPU runs
EVAL_EVERY = 100
EVAL_SAMPLES = 1024
LR = 1e-4
ETA = 1.0
DRIFT_NORM = "calibrated"  # "calibrated" | "rms" | "raw"

# SNRGlobalCombiner settings (Spec §1.7 O1)
SNR_SCALE_MODE = "vel"  # "vel" (s_k = sigma_{v,k}) or "null" (s_k = sigma_{null,k})
SNR_TAU = 3.0
SNR_EMA_DECAY = 0.9

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE} | Experiment: {EXP}")

# %% [markdown]
# ## Cell 2 — Load Experiment Config & Inspect Target 8-Gaussian Distribution

# %%
cfg_path =  Path("../configs/exp_a.json") if EXP == "A" else Path("../configs/exp_b.json")
with cfg_path.open("r", encoding="utf-8") as fh:
    exp_cfg: dict[str, Any] = json.load(fh)

dist = build_distribution(exp_cfg["distribution"])
centers_2d = dist.centers[:, :2].numpy()

vis_gen = torch.Generator(device="cpu").manual_seed(0)
target_vis = dist.sample(1024, generator=vis_gen, device="cpu").numpy()
noise_vis = torch.randn((1024, dist.dim), generator=vis_gen).numpy()

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(noise_vis[:, 0], noise_vis[:, 1], s=8, alpha=0.35, label="Initial noise N(0, I)")
ax.scatter(target_vis[:, 0], target_vis[:, 1], s=8, alpha=0.35, label=f"Target Exp {EXP} (8 Gaussians)")
ax.scatter(centers_2d[:, 0], centers_2d[:, 1], s=50, c="red", marker="x", linewidths=1.8, label="Mode centers")
ax.set_aspect("equal", adjustable="box")
ax.set_title(f"Experiment {EXP}: Source Noise vs. Target 8-Gaussian Circle")
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cell 3 — Build Triad Fields & Calibrate Null Floors at $q = p$ (Spec §1.6)

# %%
TRIAD_NAMES = ["energy", "sinkhorn_eps0.25", "imq"]
fields_cfg = exp_cfg["fields"]

calibrations: dict[str, FieldCalibration] = {}
print(f"Calibrating triad {TRIAD_NAMES} at q = p (R=16 pairs, B={BATCH_SIZE})...")
for idx, fname in enumerate(TRIAD_NAMES):
    field_obj = build_field(fname, fields_cfg)
    fcal = calibrate_field(
        field_obj,
        dist,
        num_pairs=16,
        batch_size=BATCH_SIZE,
        seed=SEED + idx,
        device=DEVICE,
        dtype=torch.float32,
    )
    calibrations[fname] = fcal
    print(
        f"  {fname:18s} | sigma_v={fcal.sigma_v:.4e} | "
        f"mu_null={fcal.mu_null:.4e} | sigma_null={fcal.sigma_null:.4e}"
    )

w2_null_mean, w2_null_std = estimate_w2_null_floor(
    dist, eval_samples=EVAL_SAMPLES, eval_pairs=8, seed=SEED
)
print(
    f"\nW2 evaluation null floor (N={EVAL_SAMPLES}): "
    f"{w2_null_mean:.4f} +/- {w2_null_std:.4f}  (1.5x threshold = {1.5 * w2_null_mean:.4f})"
)


# %% [markdown]
# ## Cell 4 — Visualize Initial Calibrated Drift Fields Before Training
#
# Compare how each individual field (`energy`, `sinkhorn_eps0.25`, `imq`) pushes
# initial $\mathcal{N}(0, I_2)$ particles toward the 8-Gaussian target, together with
# their initial scalar $Z_k$ and velocity $\mathrm{SNR}_k$.

# %%
probe_gen = torch.Generator(device="cpu").manual_seed(42)
x_init = torch.randn((BATCH_SIZE, 2), generator=probe_gen, device=DEVICE, dtype=torch.float32)
y_init = dist.sample(BATCH_SIZE, generator=probe_gen, device=DEVICE, dtype=torch.float32)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True, sharey=True)
x_np = x_init.cpu().numpy()
y_np = y_init.cpu().numpy()
sub = np.arange(0, BATCH_SIZE, 4)  # Plot every 4th arrow for readability

for ax, fname in zip(axes, TRIAD_NAMES):
    f_obj = build_field(fname, fields_cfg)
    cal = calibrations[fname]
    with torch.no_grad():
        ev = f_obj.evaluate_all(
            x_init, x_init, y_init, query_is_model=True, need_value=True
        )
    v_tilde = (ev.velocity / cal.sigma_v).cpu().numpy()
    rms_v = float(np.sqrt((ev.velocity.cpu().numpy() ** 2).sum(axis=-1).mean()))
    snr_k = rms_v / cal.sigma_v
    assert ev.value is not None and cal.mu_null is not None and cal.sigma_null is not None
    z_k = (float(ev.value.item()) - cal.mu_null) / cal.sigma_null

    ax.scatter(y_np[:, 0], y_np[:, 1], s=6, alpha=0.25, c="tab:orange", label="target")
    ax.scatter(x_np[:, 0], x_np[:, 1], s=6, alpha=0.35, c="tab:blue", label="initial x")
    ax.quiver(
        x_np[sub, 0],
        x_np[sub, 1],
        v_tilde[sub, 0],
        v_tilde[sub, 1],
        angles="xy",
        scale_units="xy",
        scale=None,
        color="black",
        alpha=0.75,
        width=0.004,
    )
    ax.set_title(f"{fname}\nSNR={snr_k:.1f}, Z={z_k:.1f}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)

axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle(f"Experiment {EXP}: Initial Calibrated Drifts v_k / sigma_{{v,k}}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cell 5 — Shared Training Harness (Equal Treatment of Methods)
#
# Both `AdditiveSumCombiner` and `SNRGlobalCombiner` start from the **exact same**
# generator initialization and see the **exact same** sequence of `(noise, data)`
# training batches and held-out evaluation samples.

# %%
# Fixed held-out evaluation set shared across both runs.
eval_data_gen = torch.Generator(device="cpu").manual_seed(12345)
heldout_data = dist.sample(
    EVAL_SAMPLES, generator=eval_data_gen, device=DEVICE, dtype=torch.float32
)
eval_noise_gen = torch.Generator(device="cpu").manual_seed(12346)
eval_noise = torch.randn((EVAL_SAMPLES, dist.dim), generator=eval_noise_gen, dtype=torch.float32)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_experiment(label: str, combiner: Combiner) -> dict[str, Any]:
    """Train one generator with ``combiner`` and return full logs & snapshots."""
    seed_all(SEED)
    gen_cfg = exp_cfg["generator"]
    generator = ResidualMLPGenerator(
        noise_dim=int(gen_cfg["noise_dim"]),
        data_dim=int(gen_cfg["data_dim"]),
        num_blocks=int(gen_cfg["num_blocks"]),
        width=int(gen_cfg["width"]),
    ).to(device=DEVICE, dtype=torch.float32)
    ema = EMAGenerator(generator, decay=float(gen_cfg["ema_decay"]))
    optimizer = torch.optim.Adam(generator.parameters(), lr=LR)

    batch_gen = torch.Generator(device="cpu").manual_seed(SEED + 100_000)

    train_hist: dict[str, list[float]] = {
        "iteration": [],
        "wall_clock_sec": [],
        "drift_rms": [],
    }
    for fname in combiner.field_names:
        train_hist[f"weight_{fname}"] = []
        train_hist[f"share_{fname}"] = []
        train_hist[f"Z_{fname}"] = []
        train_hist[f"SNR_{fname}"] = []

    eval_hist: dict[str, list[float]] = {
        "iteration": [],
        "wall_clock_sec": [],
        "w2": [],
        "mode_kl": [],
        "variance_ratio": [],
        "within_3sigma_frac": [],
    }
    snapshot_iters = {
        int(round(frac * NUM_ITERATIONS)): int(round(frac * 100))
        for frac in (0.0, 0.1, 0.25, 0.5, 1.0)
    }
    snapshots: dict[int, np.ndarray] = {}

    t0 = time.perf_counter()

    @torch.no_grad()
    def record_eval(it: int) -> None:
        ema.model.eval()
        samples_q = ema.model(eval_noise.to(device=DEVICE))
        w2_val = compute_w2(samples_q, heldout_data)
        mm = compute_mode_metrics(samples_q, dist)
        elapsed = time.perf_counter() - t0
        eval_hist["iteration"].append(float(it))
        eval_hist["wall_clock_sec"].append(elapsed)
        eval_hist["w2"].append(w2_val)
        eval_hist["mode_kl"].append(mm["mode_kl"])
        eval_hist["variance_ratio"].append(mm["variance_ratio"])
        eval_hist["within_3sigma_frac"].append(mm["within_3sigma_frac"])
        if it in snapshot_iters:
            snapshots[snapshot_iters[it]] = samples_q.cpu().numpy()
        print(
            f"[{label:14s}] it={it:5d}/{NUM_ITERATIONS} | "
            f"W2={w2_val:.4f} | mode_KL={mm['mode_kl']:.4f} | "
            f"var_ratio={mm['variance_ratio']:.3f} | t={elapsed:.1f}s"
        )

    record_eval(0)

    for it in range(1, NUM_ITERATIONS + 1):
        noise_b = torch.randn((BATCH_SIZE, dist.dim), generator=batch_gen).to(device=DEVICE)
        data_b = dist.sample(BATCH_SIZE, generator=batch_gen, device=DEVICE, dtype=torch.float32)

        step = drifting_train_step(
            generator,
            ema,
            optimizer,
            combiner,
            noise_b,
            data_b,
            eta=ETA,
            drift_norm=DRIFT_NORM,  # type: ignore[arg-type]
            grad_clip_norm=None,
            iteration=it - 1,
            total_iterations=NUM_ITERATIONS,
        )
        comb = step.combiner_result
        train_hist["iteration"].append(float(it))
        train_hist["wall_clock_sec"].append(time.perf_counter() - t0)
        train_hist["drift_rms"].append(step.drift_rms)
        for fname in combiner.field_names:
            train_hist[f"weight_{fname}"].append(comb.weights[fname])
            train_hist[f"share_{fname}"].append(comb.effective_shares[fname])
            train_hist[f"Z_{fname}"].append(comb.z_scores[fname])
            train_hist[f"SNR_{fname}"].append(comb.snrs[fname])

        if it % EVAL_EVERY == 0 or it == NUM_ITERATIONS:
            record_eval(it)
        elif it in snapshot_iters:
            with torch.no_grad():
                ema.model.eval()
                snapshots[snapshot_iters[it]] = (
                    ema.model(eval_noise.to(device=DEVICE)).cpu().numpy()
                )

    return {
        "label": label,
        "train": train_hist,
        "eval": eval_hist,
        "snapshots": snapshots,
    }

# %% [markdown]
# ## Cell 6 — Run Baseline: `AdditiveSumCombiner` (O3)

# %%
additive_fields = [build_field(name, fields_cfg) for name in TRIAD_NAMES]
additive_combiner = AdditiveSumCombiner(additivei_fields, calibrations)
res_additive = run_experiment("additive_sum", addtive_combiner)

# %% [markdown]
# ## Cell 7 — Run Adaptive Selector: `SNRGlobalCombiner` (O1)

# %%
snr_fields = [build_field(name, fields_cfg) for name in TRIAD_NAMES]
snr_combiner = SNRGlobalCombiner(
    snr_fields,
    calibrations,
    scale_mode=SNR_SCALE_MODE,  # type: ignore[arg-type]
    tau=SNR_TAU,
    ema_decay=SNR_EMA_DECAY,
)
res_snr = run_experiment(f"snr_{SNR_SCALE_MODE}_t{SNR_TAU:g}", snr_combiner)

# %% [markdown]
# ## Cell 8 — Compare Convergence Metrics (`W_2`, Mode KL, Within-Mode Variance Ratio)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

for res in (res_additive, res_snr):
    ev = res["eval"]
    axes[0].plot(ev["iteration"], ev["w2"], marker="o", markersize=3, label=res["label"])
    axes[1].plot(ev["iteration"], ev["mode_kl"], marker="o", markersize=3, label=res["label"])
    axes[2].plot(ev["iteration"], ev["variance_ratio"], marker="o", markersize=3, label=res["label"])

axes[0].axhline(w2_null_mean, color="black", linestyle="--", linewidth=1.1, label="W2 null floor")
axes[0].axhline(1.5 * w2_null_mean, color="gray", linestyle=":", linewidth=1.1, label="1.5x floor")
axes[0].set_yscale("log")
axes[0].set_ylabel("Exact W_2")
axes[0].set_title("Wasserstein-2 Distance")

axes[1].set_ylabel("Mode Mass KL")
axes[1].set_title("Mode Balance (target = 0)")

axes[2].axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="target = 1.0")
axes[2].set_ylabel("Within-Mode Variance Ratio")
axes[2].set_title("Mode Spread (target = 1.0)")

for ax in axes:
    ax.set_xlabel("Iteration")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

fig.suptitle(f"Experiment {EXP}: AdditiveSumCombiner vs. SNRGlobalCombiner")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cell 9 — Compare Telemetry: Weights $\alpha_k$, Effective Shares $s_k$, $Z_k$, and $\mathrm{SNR}_k$

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex="col")
panels = [
    ("weight_", "Weight alpha_k"),
    ("share_", "Effective share s_k"),
    ("Z_", "Scalar Z_k"),
    ("SNR_", "Velocity SNR_k"),
]

for row_idx, res in enumerate((res_additive, res_snr)):
    tr = res["train"]
    iters = tr["iteration"]
    for col_idx, (prefix, ylabel) in enumerate(panels):
        ax = axes[row_idx, col_idx]
        for fname in TRIAD_NAMES:
            ax.plot(iters, tr[f"{prefix}{fname}"], label=fname, linewidth=1.0)
        if prefix == "SNR_":
            ax.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
        if prefix == "Z_":
            ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
        if row_idx == 0:
            ax.set_title(ylabel)
        if col_idx == 0:
            ax.set_ylabel(res["label"])
        if row_idx == 1:
            ax.set_xlabel("Iteration")
        ax.grid(True, alpha=0.3)
        if col_idx == 0:
            ax.legend(fontsize=7)

fig.suptitle(f"Experiment {EXP}: Per-Iteration Combiner Telemetry")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Cell 10 — Side-by-Side Generated EMA Samples Across Training Checkpoints

# %%
pcts = sorted(res_additive["snapshots"].keys())
fig, axes = plt.subplots(2, len(pcts), figsize=(3.2 * len(pcts), 6.2), sharex=True, sharey=True)

for row_idx, res in enumerate((res_additive, res_snr)):
    for col_idx, pct in enumerate(pcts):
        ax = axes[row_idx, col_idx]
        pts = res["snapshots"][pct]
        ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.35)
        ax.scatter(centers_2d[:, 0], centers_2d[:, 1], s=30, c="red", marker="x", linewidths=1.3)
        if row_idx == 0:
            ax.set_title(f"{pct}%")
        if col_idx == 0:
            ax.set_ylabel(res["label"])
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)

fig.suptitle(f"Experiment {EXP}: EMA Generator Progression")
plt.tight_layout()
plt.show()

#%%
