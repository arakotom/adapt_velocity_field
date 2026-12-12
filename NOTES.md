# Implementation Notes & Design Decisions (v3 Spec)

This file records places where the v3 specification leaves an implementation choice open, along with the choice made and the main alternative(s) (Spec §2.7 rule 5).

---

## 1. Kernel Mean-Shift `--ms_extra_softmax` (`src/fields/kernel_meanshift.py`)

- **Choice made:** Follow Deng et al. (2026) Algorithm 2 (doubly-normalized affinity): concatenate attraction and repulsion logits `[L_pos, L_neg]` of shape `[Q, M + N]`, apply row softmax (`dim=1`, over keys) and column softmax (`dim=0`, over generated queries), combine via geometric mean `A = sqrt(A_row * A_col)`, split into `(A_pos, A_neg)`, and cross-scale `W_pos = A_pos * sum(A_neg)`, `W_neg = A_neg * sum(A_pos)` before forming `W_pos @ y - W_neg @ x_model`. This guarantees equal attraction/repulsion total weight per query (cancelling `-x`) and exact zero drift on identical batches.
- **Alternative:** Apply row+column geometric-mean softmax separately to `L_pos` and `L_neg` and renormalize each row to sum to 1.

## 2. Sliced Wasserstein: $N \neq M$ Quantile Matching & Out-of-Range Extension (`src/fields/sliced_wasserstein.py`)

- **Choice made ($N \neq M$):** Evaluate the target's piecewise-linear empirical quantile function $\hat F_{p,\ell}^{-1}$ on the uniform grid $p_i = i / (N - 1)$ to obtain matched targets $b_i = \hat F_{p,\ell}^{-1}(p_i)$ at each sorted model projection $a_i$, then linearly interpolate $T_\ell$ between $(a_i, b_i)$ knots. When $N = M$, this reduces identically to sorted matching $b_i = r_{(i)}$.
- **Alternative:** Build the union breakpoint grid of $\hat F_{q,\ell}$ and $\hat F_{p,\ell}^{-1}$ (size up to $N + M$) for exact piecewise-linear composition.
- **Choice made (outside $[a_0, a_{N-1}]$):** Hold $T_\ell(u)$ constant at $b_0$ for $u < a_0$ and $b_{N-1}$ for $u > a_{N-1}$ (slope $0$). This yields a monotone 1D transport map into the target support, a **linear** restoring velocity $-(u - b_{\text{edge}})$ outside the model support, and a strictly convex **quadratic** potential $\varphi_\ell(u) \to +\infty$ far from the target (matching the far-field linear pull in §1.4 and keeping `potential_lse` heatmaps well-behaved outside the sample range).
- **Alternative:** Unit-slope extension $T_\ell(u) = b_0 + (u - a_0)$ (constant displacement outside the support, linear rather than quadratic potential) or boundary-slope extrapolation (can blow up when boundary knots are close).

## 3. Sinkhorn $\varepsilon$-Scaling, Symmetric Updates, and Cost Reduction (`src/fields/sinkhorn.py`)

- **Choice made:**
  1. Before solving `(q, p)`, shift the cost matrix by its row and column minima: $\tilde C_{ij} = C_{ij} - r_i - c_j \ge 0$, then recover the exact original duals $f = \tilde f + r$, $g = \tilde g + c$. Because $f_i + g_j - C_{ij} = \tilde f_i + \tilde g_j - \tilde C_{ij}$ identically, this removes far-field translation offsets (e.g., $\frac{1}{2} \cdot 15^2 = 112.5$ in Exp B) and prevents `float32` catastrophic cancellation at small $\varepsilon = 0.05$.
  2. Geometric $\varepsilon$-scaling from $\max(\varepsilon, \max \tilde C)$ down to $\varepsilon$ with `scaling_ratio = 0.5`, running up to `iters_per_scale = 10` iterations per intermediate scale (early-stopping at intermediate tolerance `1e-2`) and up to `max_iters_final = 2000` iterations at the target $\varepsilon$ until $L^1$ marginal error $< \text{tol}$ (`1e-4` in configs).
  3. Symmetric solves `(q, q)` and `(p, p)` use Feydy et al.'s damped update $p \leftarrow \frac{1}{2}(p + T(p))$ to avoid 2-cycles and accelerate convergence.
- **Alternative:** Larger `scaling_ratio` (e.g., `0.7` or `0.8`, slower but gentler annealing), or unshifted cost matrix in `float64`.

## 4. Identical-Batch Zero Drift (Test 5) vs. U-Statistic Self-Masking (Test 4) (`tests/test_core.py`)

- **Choice made:**
  - **Test 4** tests conditional equilibrium at a fixed query $q$ prepended to $B - 1 = 7$ independent $\mathcal{N}(0, I_2)$ model samples (so the query is not among the random draws) against $B = 8$ independent data samples, evaluated with `query_is_model=True`. This directly compares the unbiased U-statistic (dividing repulsion by $B - 1$, excluding self) against the biased V-statistic (dividing repulsion by $B$, producing the $(B-1)/B$ factor noted in Spec §1.4), using the exact 2D 99% $\chi^2_2$ confidence ellipse ($-2\ln(0.01) \approx 9.21034$).
  - **Test 5** evaluates `field.velocity(x, x, x, query_is_model=False)` to test operator antisymmetry $V_{\hat p, \hat p} = 0$ on identical empirical measures.
  - Note: calling U-stat MMD/Energy or self-masked kernel mean-shift with `query_is_model=True` on literally identical `model_samples == data_samples == x` intentionally does **not** give zero (it yields an $O(1/B)$ difference for U-stat MMD/Energy because model repulsion divides by $B - 1$ while data attraction divides by $B$, and a $\frac{1}{1+Z_i}$ difference for kernel mean-shift because `y^- = x` is masked while `y^+ = x` is not). During real training, `data_samples` is always an independent draw from $p$, so `query_is_model=True` is the correct training call.
- **Alternative:** Masking diagonal entries on `data_samples` too when `model_samples` and `data_samples` share identity — rejected because it would distort independent-batch training semantics.

## 5. `potential_lse` Prior Weights $\alpha_k$ (`src/combiners.py`, `configs/methods.json`)

- **Choice made:** Set `prior_mode = "uniform"` ($\alpha_k = 1/K$) in all `potential_lse` presets in `configs/methods.json`. Spec §2.5 sweeps `potential_lse` over $\beta \in \{0.3, 1, 3\} \times \text{anchor} \in \{p, q\}$ without a $\tau$ axis; uniform prior isolates pure spatial potential switching without introducing an un-swept $\tau$ hyperparameter. The implementation also supports `prior_mode = "snr"` if desired.
- **Alternative:** Using `snr_global` weights $\alpha_k = \mathrm{EMA}[\mathrm{softmax}(Z / \tau)]$ as the prior inside `potential_lse`.

## 6. `snr_global` EMA Smoothing Target (`src/combiners.py`)

- **Choice made:** Compute $\alpha^{\text{raw}} = \mathrm{softmax}(Z / \tau)$ from the current batch and apply EMA (decay `0.9`) directly to the simplex weights $\alpha_k$ (initialized to $\alpha^{\text{raw}}$ on iteration 0). This preserves $\sum_k \alpha_k = 1$ automatically and matches §1.7 ("All weights that depend only on time are computed from the current batch, smoothed with an EMA over iterations (decay 0.9)").
- **Alternative:** Smooth $Z_k$ with EMA first and then apply `softmax(EMA[Z] / tau)`.

## 7. `conflict_guard` Base Variant & Projection Order (`src/combiners.py`, `configs/methods.json`)

- **Choice made:** For `conflict_guard_snr_global_tau3`, wrap `snr_global` with `scale_mode = "vel"` and `tau = 3.0` so the combined drift $V$ and individual calibrated drifts $\tilde v_k = v_k / \sigma_{v,k}$ share the same velocity noise-floor units. Conflicts are checked and projected out sequentially in deterministic field order (`energy`, `sinkhorn_eps0.25`, `imq`) for reproducibility.
- **Alternative:** Wrapping `snr_global` with `scale_mode = "null"`, or shuffling projection order per step (as in stochastic PCGrad).

## 8. Global `--drift_norm raw` for Multi-Field Combiners (`src/drifting.py`)

- **Choice made:** For single-field methods (`SingleFieldCombiner`), `calibrated` returns $v / \sigma_v$, `rms` divides by batch RMS, and `raw` returns unscaled physical $v$. For multi-field combiners, the internal calibration scales ($\sigma_{v,k}$, $\sigma_{\text{null},k}$, $s_{\psi,k}$) are inherent to making disparate fields commensurable, so `raw` leaves the combiner's un-RMS-normalized output unchanged (equivalent to `calibrated`).
- **Alternative:** Disallowing `--drift_norm raw` for multi-field combiners or omitting $\sigma_{v,k}$ inside `additive_sum`.

## 9. Kernel Mean-Shift `value()` (`src/fields/kernel_meanshift.py`)

- **Choice made:** Set `has_potential = False` and `has_discrepancy = False` on `KernelMeanShiftField`, returning `NaN` from `value()`. Calibration still computes `sigma_v`, while `mu_null`, `sigma_null`, and `s_psi` are stored as `null` in calibration JSON. This avoids misinterpreting $\|V^{\text{ms}}\|^2$ as a Lyapunov discrepancy functional when checking H4.
- **Alternative:** Returning $\frac{1}{N}\sum_i \|V^{\text{ms}}(x_i)\|^2$ as a pseudo-discrepancy.

## 10. Diagnostics: Experiment D Variance Ratio & Discrepancy Block Size (`src/diagnostics.py`)

- **Choice made:**
  1. Within-mode variance ratio is computed on the 2D circle coordinates `(x_1, x_2)` around each populated mode's empirical mean, divided by $\sigma_{\text{mode}}^2 = 0.25^2 = 0.0625$. For Exp D ($d = 32$), this keeps the metric directly comparable to Exp B (since the 30 extra coordinates have a different variance $0.2^2 = 0.04$).
  2. Per-field calibrated discrepancies $Z_{\text{eval}, k}$ during evaluation are computed by averaging $\mathcal{D}_k$ over non-overlapping blocks of size `batch_size = 512` (4 blocks from the 2048 evaluation samples) so the batch size matches the calibration batch size used to estimate `mu_null` and `sigma_null`.
- **Alternative:** Computing variance around the true mode centers $c_m$ (which mixes mean shift with spread) or evaluating $\mathcal{D}_k$ on a single 2048-sample batch (which mismatches the 512-sample calibration null distribution).

## 11. Experiment C Heatmap Snapshots (`experiments/train.py`, `experiments/plot_results.py`)

- **Choice made:** For Experiment C, `configs/exp_c.json` sets `save_checkpoint_fracs: [0.1, 0.4, 0.8]` so `train.py` saves lightweight snapshots (`heatmap_snapshot_pct{010,040,080}.pt`) containing the EMA generator weights and combiner EMA state. `plot_results.py` reloads these snapshots to render 2D spatial heatmaps of $w_k(x)$ (`potential_lse`) and effective shares $s_k(x)$ (all multi-field combiners) over $[-6, 18] \times [-6, 6]$ at 10%, 40%, and 80% of training.
- **Alternative:** Computing and saving the heatmap grids inline during training (would couple grid resolution to training time).
