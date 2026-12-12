# Run Guide — Adaptive Multi-Discrepancy Drifting (v3)

This guide walks through setting up the environment, verifying the mathematical invariants, calibrating fields, running single experiments or sweeps, and plotting diagnostics (Spec §2.7 rule 6).

---

## 1. Environment Setup

Install dependencies and create the pinned virtual environment with `uv` (configured for CPU-only PyTorch via the `pytorch-cpu` index in `pyproject.toml`; remove `[tool.uv.sources]` / `[[tool.uv.index]]` if installing on a CUDA machine):

```bash
uv sync
```

If you also want optional Weights & Biases logging (`--wandb`):

```bash
uv sync --extra wandb
```

**Files produced:**
- `.venv/` — local Python 3.11/3.12 virtual environment with pinned packages from `uv.lock` and `src` installed in editable mode.

**What to check:**
- Does `uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` show the expected PyTorch version and device (GPU or CPU fallback)?

---

## 2. Running the Unit Tests

Run all 8 core mathematical invariant tests (`tests/test_core.py`):

```bash
uv run pytest -v tests/test_core.py
```

**What each test checks (Spec §2.6):**
1. `test_1_sinkhorn_envelope_exactness` — Detached-dual Sinkhorn velocity matches $-N \cdot \nabla_{x_i} S_\varepsilon$ from unrolled autograd (`N=M=64, d=2, eps=0.5`, `float64`, relative $L^2$ error $< 10^{-4}$).
2. `test_2_sinkhorn_far_field_convergence` — Log-domain $\varepsilon$-scaling at $\varepsilon = 0.05$ on Experiment B far-field converges to marginal error $< 10^{-4}$ and logs the iteration count.
3. `test_3_swd_gradient_consistency` — Autograd $-\nabla_x \psi_{\text{SW}}$ matches sorted-matching velocity on the same projections $\theta$ to $10^{-6}$ (`float64`).
4. `test_4_u_stat_conditional_equilibrium` — Over 5000 draws ($B = 8$) at 16 fixed queries for IMQ and Energy Distance, the U-statistic mean drift lies inside the 99% confidence ellipse of 0 at every query, while the V-statistic is significantly nonzero at most queries.
5. `test_5_zero_drift_identical_batches` — Every field gives $\|V\|_\infty < 10^{-6}$ on identical batches (`< 10^{-3}` for Sinkhorn).
6. `test_6_combiner_equals_neg_grad_potential` — `snr_global` (both scale modes), `additive_sum`, and `potential_lse` (both anchors) match $-\nabla_x \Psi$ via autograd to $10^{-6}$ (`float64`).
7. `test_7_drifting_loss_gradient` — Generator parameter gradients from `drifting_loss` match $-\frac{2\eta}{N}\sum_i J_i^\top V(x_i)$ via `torch.func.jacrev` to $10^{-6}$, confirming stop-gradient isolates the drift.
8. `test_8_calibration_sanity` — At $q = p$ on fresh batches, calibrated $\mathrm{SNR}_k \in [0.8, 1.25]$ for every field family.

**Files produced:**
- None (in-memory verification only).

**Questions to check first:**
- Do all 8 tests pass without warnings or skipped cases?
- For `test_2_sinkhorn_far_field_convergence`, how fast does $\varepsilon$-scaling converge on your hardware?

---

## 3. Running Calibration

Calibrate all fields and estimate the $W_2$ evaluation null floor once per experiment (`A`, `B`, `C`, or `D`) before training:

```bash
uv run python experiments/calibrate.py --exp A
uv run python experiments/calibrate.py --exp B
uv run python experiments/calibrate.py --exp C
uv run python experiments/calibrate.py --exp D
```

*(Pass `--ms_extra_softmax` if you plan to run kernel mean-shift baselines with the extra generated-sample softmax enabled.)*

**Files produced:**
- `outputs/calibration/<exp>.json` — contains `w2_null_mean`, `w2_null_std`, and per-field `sigma_v`, `mu_null`, `sigma_null`, and `s_psi`.

**What to look at first (questions):**
- How do `sigma_v` and `sigma_null` compare across `energy`, `sinkhorn_eps0.25`, `imq`, and `swd_128`?
- In Experiment D ($d = 32$), how much smaller is `swd_128`'s `sigma_v` compared to Experiment B ($d = 2$)?
- How does `sqrt(eps)` for each Sinkhorn variant compare to `sigma_mode = 0.25`?
- What is `w2_null_mean`, and therefore what is the $1.5\times$ null-floor target for H1?

---

## 4. Running One Method on One Experiment

Train a single one-step generator for one `(exp, method, seed)` tuple:

```bash
uv run python experiments/train.py --exp B --method additive_sum --seed 0
```

Useful optional flags (all defaults come from `configs/exp_<exp>.json`):
- `--drift_norm calibrated|rms|raw`
- `--ms_extra_softmax`
- `--num_iterations 20000`
- `--lr 0.0001 --eta 1.0`
- `--compute_curl_2d` (logs exact 2D curl ratio during eval)
- `--device auto|cpu|cuda`
- `--wandb`

**Files produced under `outputs/<exp>/<method>/seed<k>/`:**
- `config_resolved.json` — exact resolved experiment, method, and CLI configuration.
- `train_log.csv` — per-iteration telemetry: `iteration`, `wall_clock_sec`, `loss`, `drift_rms`, `conflict_guard_fired`, `sinkhorn_iters`, `sinkhorn_marginal_err`, and per-field `weight_<f>`, `Z_<f>`, `SNR_<f>`, `share_<f>`.
- `eval_log.csv` — every 250 iterations (EMA generator, 2048 samples): `w2`, `mode_kl`, `within_3sigma_frac`, `satellite_mass`, `variance_ratio`, `curl_2d`, and per-field `D_eval_<f>`, `Z_eval_<f>`.
- `samples_pct000.npy`, `samples_pct010.npy`, `samples_pct025.npy`, `samples_pct050.npy`, `samples_pct100.npy` — 2048 EMA generator samples at 0%, 10%, 25%, 50%, and 100% of training.
- `heatmap_snapshot_pct010.pt`, `heatmap_snapshot_pct040.pt`, `heatmap_snapshot_pct080.pt` — Experiment C only, used by `plot_results.py` for 2D heatmaps.
- `checkpoint_final.pt` — final generator, EMA generator, optimizer, and combiner state.

**What to look at first (questions):**
- In `eval_log.csv`: Does `w2` approach `w2_null_mean`? Does `variance_ratio` settle near `1.0`, or below/above `1.0`?
- In `train_log.csv`: Does `SNR_<f>` fall toward $\approx 1$ near the end of training? Which field's `share_<f>` dominates early vs. late?
- If Sinkhorn is active: Do `sinkhorn_iters` and `sinkhorn_marginal_err` stay bounded and below `1e-4` throughout training?
- For `conflict_guard`: How frequently does `conflict_guard_fired` equal `1` across iterations?

---

## 5. Running the Sweep

Preview the exact commands for a subset (or all) of the method matrix in `configs/methods.json`:

```bash
uv run python experiments/sweep.py --exp B --methods energy imq sinkhorn_eps0.25 additive_sum snr_global_vel_tau3 vsnr_schedule potential_lse_beta1_p --seeds 0 1 2 --dry_run
```

Remove `--dry_run` to execute the sweep sequentially (omit `--methods` to run the full matrix in `configs/methods.json`):

```bash
uv run python experiments/sweep.py --exp B
```

**Files produced:**
- One `outputs/<exp>/<method>/seed<k>/` directory per `(method, seed)` pair, with identical files to Section 4.

**What to look at first (questions):**
- Did every `(method, seed)` complete cleanly without divergence or NaN `w2` values?
- How does wall-clock time compare between `w2_exact`, `sinkhorn_*`, `energy`/`imq`, `swd_128`, and multi-field combiners?

---

## 6. Plotting and Summary Tables

Generate all figures and summary tables for an experiment from saved logs and snapshots:

```bash
uv run python experiments/plot_results.py --exp B
```

For Experiment C (which also renders the 2D spatial weight and effective-share heatmaps over $[-6, 18] \times [-6, 6]$):

```bash
uv run python experiments/plot_results.py --exp C --grid_res 80
```

**Files produced under `outputs/figures/<exp>/`:**
- `summary_table.csv` and `summary_table.md` — `final_w2`, `iters_to_1p5x_floor`, `mode_kl`, `satellite_mass`, and `variance_ratio` (mean ± std across seeds).
- `w2_vs_iter.png` and `w2_vs_wallclock.png` — $W_2$ curves (mean ± std across seeds) with the null-floor and $1.5\times$ floor reference lines.
- `scatter_<method>.png` and `scatter_final_comparison.png` — EMA sample scatter grids at saved checkpoints overlaid with target mode centers.
- `telemetry_<method>.png` — 4-panel plot of $\alpha_k$, effective shares $s_k$, $Z_k$, and $\mathrm{SNR}_k$ vs. iteration.
- `discrepancies_<method>.png` — per-field calibrated discrepancies $Z_{\text{eval}, k}$ vs. iteration.
- `expC_shares_<method>.png` and `expC_weights_<method>.png` (Experiment C only) — 2D heatmaps over $[-6, 18] \times [-6, 6]$ at 10%, 40%, and 80% of training.

**What to look at first (questions):**
- **H1 (`w2_vs_iter.png`, `w2_vs_wallclock.png`, `summary_table.md`):** Which adaptive operator reaches $1.5\times$ the null floor in fewer iterations (or less wall-clock time) than the best single field, `additive_sum`, and `hand_schedule` on Experiments B and C?
- **H2 (`summary_table.md`, `expC_weights_*.png`, `expC_shares_*.png`):** On Experiment C, which methods recover satellite mass closest to `0.30`? In the 2D heatmaps, do `potential_lse` weights $w_k(x)$ and effective shares $s_k(x)$ actually differ between the centered circle and the gap/satellite region?
- **H3 (`summary_table.md`, `scatter_final_comparison.png`):** How does `variance_ratio` compare between U-statistic `energy`/`imq`, minibatch `sinkhorn_*`, `swd_128`, and `ms_*`?
- **H4 (`discrepancies_<method>.png`):** For conservative drifts (single discrepancies, `additive_sum`, `snr_global`), does each field's calibrated discrepancy $Z_{\text{eval}, k}$ decrease monotonically up to batch noise? Do non-conservative drifts (`ms_*`, `potential_lse`, `conflict_guard`) exhibit plateaus or non-monotone segments?
- **Calibration & switching (`telemetry_<method>.png`):** Does `SNR_k` decay toward $\approx 1$? For `vsnr_schedule`, does shut-off trigger too early, at equilibrium, or never?
