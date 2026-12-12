# Adaptive Multi-Discrepancy Drifting for One-Step Generation — v3

**Project Spec & Implementation Brief.** Covers the theory, the drift fields, how fields are calibrated and combined, a one-step generator trained by drifting, and the toy benchmark plan (`Gaussian Circle` suite).

> **Scope of the implementing agent: IMPLEMENTATION ONLY.** Write the code, the tests, and the run instructions. **Do not run experiments, sweeps, or training scripts, and do not produce results, tables, or plots.** The project owner runs everything personally to understand what is going on. See §2.7.

---

## Changes vs. v2

- **Direction:** the generator is no longer a distilled flow map. A **one-step generator is trained with a drifting loss** (Deng et al., 2026), and the mixed discrepancy velocity is the drift.
- **Removed:** trajectory buffers, the arc-length clock, flow-map losses, Reflow, few-step NFE evaluation, the Heun particle integrator, tortuosity/action metrics, and the MGDA and pathology baselines.
- **Added:** drifting context and loss, a function-space view of the training dynamics (§1.3), drift-specific baselines (kernel mean-shift drift), a reduced test suite, and a list of related 2026 work.

---

## Part 1: Theory & Context

### 1.1 Background: Wasserstein-2 gradient flows of discrepancies

Let $p$ be the data distribution and $q$ the current model distribution on $\mathbb{R}^d$. For a discrepancy $\mathcal{F}(q) = \mathcal{D}(q, p)$ with first variation $\psi_q = \frac{\delta\mathcal{F}}{\delta q}$ (defined up to a constant), the Wasserstein-2 gradient flow is
$$\partial_t q_t + \nabla\cdot(q_t v_t) = 0,\qquad v_t = -\nabla_x\psi_{q_t},\qquad \tfrac{d}{dt}\mathcal{F}(q_t) = -\int\|v_t\|^2\,dq_t \le 0.$$
Its particles follow $\dot X = v_t[q_t](X)$. These are "discrepancy gradient flows" (MMD flow, sliced-Wasserstein flow, Sinkhorn flow, …). The velocity is computed from current model samples and data samples, so the particles interact.

**Convention (implementation-critical).** $v[q](x)$ is a function of the **query point** $x$, with the **measure** (model samples, data samples, duals, projections) held fixed and detached.

### 1.2 Drifting: training a one-step generator with a drift field

Following Deng et al. (2026), a generator $f_\theta:\mathbb{R}^{m}\to\mathbb{R}^d$ maps noise $\varepsilon\sim\mathcal{N}(0,I_m)$ to samples, and $q_\theta = (f_\theta)_\#\mathcal{N}(0,I_m)$. Training moves the **pushforward distribution** with a drift field $V_{p,q}$ that vanishes when $q = p$:
$$\mathcal{L}(\theta) = \mathbb{E}_\varepsilon\Big\|f_\theta(\varepsilon) - \mathrm{sg}\big(f_\theta(\varepsilon) + \eta\,V_{p,q_\theta}(f_\theta(\varepsilon))\big)\Big\|^2.$$
One training step:
1. sample a noise batch $\{\varepsilon_i\}_{i=1}^N$ and compute $x_i = f_\theta(\varepsilon_i)$;
2. sample a data batch $\{y_j\}_{j=1}^{M}$;
3. compute the drift $V(x_i)$ using $\{x_i\}$ (detached) as the model samples and $\{y_j\}$ as the data samples;
4. regress $x_i$ onto the frozen target $x_i + \eta V(x_i)$.

The loss value equals $\eta^2\,\mathbb{E}\|V\|^2$, so it **cannot** be compared across drift types. Inference is a single forward pass.

**Original drifting field (baseline).** Kernel mean-shift with attraction minus repulsion:
$$V^{\text{ms}}(x) = \frac{\mathbb{E}_{p}[k(x,y^+)(y^+-x)]}{\mathbb{E}_p[k(x,y^+)]} - \frac{\mathbb{E}_{q}[k(x,y^-)(y^--x)]}{\mathbb{E}_q[k(x,y^-)]},\qquad k(x,y) = \exp(-\|x-y\|/\tau).$$
- Normalizations are implemented as softmaxes over $y$ with logits $-\|x-y\|/\tau$.
- The paper also uses an extra softmax over generated samples, feature-space drifting, multiple temperatures, and drift normalization (see its appendices).
- In this toy project the drift is computed in **data space** (no feature encoder).

**This project's idea:** replace $V$ with a **calibrated, adaptive combination of discrepancy gradient-flow velocities** (energy distance, IMQ-MMD, Sinkhorn, SWD): long-range fields while $q_\theta$ is far from $p$, fine-scale and unbiased fields near convergence.

### 1.3 What drifting does to the particle dynamics (function-space view)

With gradient flow on $\theta$ (learning rate $\gamma$), write $J_i = \partial f_\theta(\varepsilon_i)/\partial\theta$. Then
$$\nabla_\theta\mathcal{L} = -\tfrac{2\eta}{N}\sum_i J_i^\top V(x_i),\qquad \dot x_k = J_k\dot\theta = \tfrac{2\eta\gamma}{N}\sum_i \underbrace{J_k J_i^\top}_{K_{ki}\ (\text{NTK})} V(x_i).$$
So each training step is an explicit step of the particle flow, **preconditioned by the neural tangent kernel** $K$ (with Adam: $J P J^\top$, $P$ a positive diagonal; still positive semidefinite).

**Proposition A (Lyapunov decrease survives preconditioning for conservative drifts).** If $V = -\nabla\psi$ with $\psi$ the first variation of some $\mathcal{F}$, then in the small-step limit
$$\tfrac{d}{dt}\mathcal{F}(\hat q_\theta) \approx \tfrac1N\sum_k\nabla\psi(x_k)\cdot\dot x_k = -\tfrac{2\eta\gamma}{N^2}\sum_{k,i}\nabla\psi(x_k)^\top K_{ki}\nabla\psi(x_i)\ \le 0.$$
For a non-conservative $V$ (curl $\neq 0$), no functional is guaranteed to decrease.

**Consequences for design:**
1. **Conservativeness matters, for a different reason than in v2.** It is not about path straightness (there are no sampling paths). It is about having an energy that training provably decreases. Gradient-type drifts (single discrepancies, `snr_global`, `additive_sum`) have one. `potential_lse` has a gradient field at each step but no fixed energy across steps. The original kernel mean-shift drift is generally **not** conservative (Franz et al., 2026).
2. **The fixed point is the model.** Training stalls where $V \approx 0$ on the model samples. Any **finite-batch bias at equilibrium** (minibatch Sinkhorn/SWD matching, V-statistic MMD) becomes a bias of the final generator. Unbiasedness (U-statistics) and calibration against the noise floor are therefore central here.
3. **The effective step is $\eta\gamma$ times the NTK.** Fields with different magnitudes get different effective learning rates, which is why calibration (§1.6) matters even for a single field.

### 1.4 The drift-field basis

| Field | Velocity $v = -\nabla\psi$ | Far field | Equilibrium (finite batch) | High-frequency damping (linearized) |
| :-- | :-- | :-- | :-- | :-- |
| **Exact $\tfrac12W_2^2$** (reference) | $T_{q\to p}(x) - x$ (via `ot.emd`) | Linear pull | Minibatch matching noise and bias | Flat |
| **Sliced Wasserstein** | $-\frac1L\sum_\ell(\langle\theta_\ell,x\rangle - T_\ell(\langle\theta_\ell,x\rangle))\theta_\ell$ | Linear pull, $\times 1/d$ | Matching bias | ≈ flat, $\times 1/d$ |
| **Sinkhorn divergence** $S_\varepsilon$ | $T_{\varepsilon,q\to p}(x) - T_{\varepsilon,q\to q}(x)$ | Strong; splits mass | Minibatch bias; blur $\sqrt\varepsilon$ | W₂-like below $1/\sqrt\varepsilon$ |
| **Energy distance** (U-stat) | $-\mathbb{E}_Y\frac{x-Y}{\|x-Y\|}+\mathbb{E}_{X'}\frac{x-X'}{\|x-X'\|}$ | $O(1)$ pull everywhere | Unbiased | $\propto|\omega|^{1-d}$ (slow at fine scales) |
| **Multi-scale IMQ-MMD** (U-stat) | $\mathbb{E}_Y\nabla_1k - \mathbb{E}_{X'}\nabla_1k$ | Weak, $O(\|x\|^{-2})$ | Unbiased; spurious stationary points possible | Fast up to $1/\sigma_{\min}$, then exponentially slow |
| **Kernel mean-shift** (Deng et al.) | $V^{\text{ms}}$ above | Bounded, normalized | Antisymmetric, so $V = 0$ when the two batches are identical | — (non-conservative in general) |

**Implementation notes per field:**
- **Sliced Wasserstein:**
  - per projection, build piecewise-linear empirical CDF and quantile functions (handles $N \neq M$);
  - $T_\ell = \hat F^{-1}_{p,\ell}\circ\hat F_{q,\ell}$, extended linearly outside the sample range;
  - potential $\varphi_\ell(s) = \int(u - T_\ell(u))\,du$ in closed form on the pieces, so $\psi_{\text{SW}}$ is defined and continuous at any query point (needed for `potential_lse` and heatmaps).
- **Sinkhorn:**
  - log-domain solver with **ε-scaling** (geometric annealing from $\max c$ down to $\varepsilon$), stopping on tolerance (marginal error $< 10^{-4}$), with iteration count and error logged;
  - envelope potential $\psi = f - p$ via soft c-transforms with duals, $x_{\text{ref}}$ and $y$ detached; $c = \tfrac12\|x-y\|^2$.
  - Report the blur $\sqrt\varepsilon$ next to $\sigma_{\text{mode}} = 0.25$:

    | $\varepsilon$ | 0.01 | 0.05 | 0.25 | 2.0 |
    | :-- | :-- | :-- | :-- | :-- |
    | blur | 0.10 | 0.22 | 0.50 | 1.41 |

- **MMD and energy distance:**
  - U-statistics: exclude $i = j$ in the model–model term. For smooth radial kernels the V-statistic differs only by a factor $(B-1)/B$ on the repulsion term (an $O(1/B)$ bias).
  - Kernels: $k_{\text{ED}} = -\sqrt{\|x-y\|^2+\delta}$ with $\delta = 10^{-6}$; $k_{\text{IMQ}} = \frac1{|S|}\sum_{\sigma\in S}(1+\|x-y\|^2/\sigma^2)^{-1/2}$ with $S = \{0.15, 0.5, 1.5\}$, plus `imq_wide` with $S = \{0.15, 0.5, 1.5, 5, 20\}$.
- **Kernel mean-shift:**
  - mask the self term $y^- = x$ in the repulsion softmax (otherwise it dominates at distance 0);
  - flag `--ms_extra_softmax` for the extra normalization over generated samples;
  - temperatures $\tau \in \{0.1, 0.5, 2.0\}$ and a multi-temperature sum `ms_multi`.

### 1.5 Frequency view (heuristic, motivates the combination)

Linearize around $p$ with a flat background: an MMD-type flow damps Fourier mode $\omega$ of $q - p$ at a rate $\propto|\omega|^2\hat k(\omega)$.
- Energy distance is slow at high frequencies (sharp modes).
- IMQ is fast up to $1/\sigma_{\min}$, then very slow.
- W₂/Sinkhorn are roughly flat below the blur frequency.

So "far from the target" means low-frequency or affine error (mean, covariance, mass split between clusters), and "near convergence" means a high-frequency residual. A related Fourier-space stability analysis exists for drifting kernels (arXiv 2603.09936). Here it serves only as motivation.

### 1.6 Framing and calibration

**Framing.** All the fields share the same population fixed point, $q = p$, so there is no real multi-objective trade-off. They differ in (i) speed per frequency, (ii) finite-batch bias at equilibrium, and (iii) spurious stationary points. The task is to **choose the geometry over training time (and possibly over space)**.

**Calibration.** Estimate once per experiment, at $q = p$, from $R = 32$ pairs of independent data batches, one playing the model samples and one the data:
- **Velocity noise floor** (primary): $\sigma_{v,k}^2 = \mathbb{E}\big[\tfrac1N\sum_i\|v_k(x_i)\|^2\big]$. Calibrated field $\tilde v_k = v_k/\sigma_{v,k}$, and $\mathrm{SNR}_k = \|v_k\|_{L^2(\hat q)}/\sigma_{v,k}$. At $q = p$, $\mathrm{SNR}_k \approx 1$, including any equilibrium bias.
- **Scalar null floor** (for `snr_global`): $\mu_{\text{null},k}$ and $\sigma_{\text{null},k}$ of $\mathcal{D}_k$, and $Z_k = (\mathcal{D}_k(\hat q,\hat p) - \mu_{\text{null},k})/\sigma_{\text{null},k}$. This measures test power, not velocity quality.
- **Potential scale** (for `potential_lse`): anchor $\tilde\psi_k(x) = \psi_k(x) - \mathrm{sg}(\mathbb{E}_{y\sim\hat p}\psi_k(y))$, scale $s_{\psi,k} = $ null std of $\tilde\psi_k$ over $x \sim \hat p$, and $\hat\psi_k = \tilde\psi_k/s_{\psi,k}$.

**Global drift normalization before the loss** (flag `--drift_norm`):
- `calibrated`: use the combination as is, in noise-floor units;
- `rms`: divide the combined drift by its batch RMS (direction kept, magnitude discarded);
- `raw`: physical units.

Mixture weights are always computed **before** this global normalization. Log effective shares $\bar s_k = \mathbb{E}_x\big[\|w_k\tilde v_k\|/\sum_j\|w_j\tilde v_j\|\big]$.

### 1.7 Combination operators (the training iteration $n$ plays the role of time)

All weights that depend only on time are computed from the current batch, smoothed with an EMA over iterations (decay 0.9), and treated as constants within an iteration. Default triad: `{energy, sinkhorn (ε=0.25), imq}`; 4-field variant adds `swd_128`.

**O1. `snr_global`: conservative, exact functional.**
$$\mathcal{F}_\tau = \tau\log\sum_k e^{Z_k/\tau},\qquad V = -\sum_k\alpha_k\,\nabla\psi_k/s_k,\qquad \alpha = \mathrm{softmax}(Z/\tau).$$
- Variants: $s_k = \sigma_{\text{null},k}$ and $s_k = \sigma_{v,k}$; $\tau \in \{1, 3, 10\}$.
- Gradient of a fixed functional, so Proposition A applies.
- No automatic shut-off: the weights tend to uniform as $Z \to 0$.

**O2. `vsnr_schedule`: time-only weights with a real shut-off.**
$$e_k = (\mathrm{EMA}[\mathrm{SNR}_k] - 1 - \delta)_+,\qquad \alpha_k = e_k/\textstyle\sum_j e_j,\qquad V = \sum_k\alpha_k\tilde v_k,$$
with $\delta = 0.1$, and $V = 0$ if $\sum_j e_j = 0$. Conservative within each iteration (frozen functional $\sum_k\alpha_k\mathcal{D}_k/\sigma_{v,k}$); no single global energy.

**O3. `additive_sum`: fixed calibrated sum (key baseline).** $V = \sum_k\lambda_k\tilde v_k$ with $\lambda_k = 1/K$. This is the gradient of the fixed functional $\sum_k\lambda_k\mathcal{D}_k/\sigma_{v,k}$, so Proposition A applies. It is spatially adaptive by itself: IMQ gradients vanish far from the data, and energy distance is flat at fine scales.

**O4. `potential_lse`: spatial switching (exploratory).**
$$\Psi(x) = \tfrac1\beta\log\sum_k\alpha_k e^{\beta\hat\psi_k(x)},\qquad V = -\nabla\Psi = -\sum_k w_k(x)\nabla\hat\psi_k,\qquad w_k = \mathrm{softmax}_k(\log\alpha_k + \beta\hat\psi_k(x)).$$
- Gradient field at each iteration, but **not** the first variation of any functional, so no Lyapunov guarantee.
- Depends on the gauge: ablate anchoring on $\hat p$ vs. on $\hat q$.
- $\beta \in \{0.3, 1, 3\}$ in calibrated units.

**O5. `conflict_guard`: safeguard on O1 or O3.** For each $k$ with cosine$(V, \tilde v_k)_{L^2(\hat q)} < -2/\sqrt N$, remove the component of $V$ along $\tilde v_k$ (PCGrad-style). Log how often it fires.

**`hand_schedule`: a hand-written iteration schedule.** Weights move from energy distance to IMQ with a cosine schedule over the first 60% of iterations.

### 1.8 Hypotheses (for the owner to test; not results)

- **H1:** some adaptive operator (O1, O2, O4, O5) reaches $W_2 \le 1.5\times$ the null floor in fewer iterations than the best single field, `additive_sum`, and `hand_schedule`, on Experiments B and C.
- **H2:** `potential_lse` beats time-only operators on Experiment C satellite mass (target 0.30).
- **H3:** unbiased drifts (U-statistic energy distance and IMQ) end with a within-mode variance ratio closer to 1 than minibatch Sinkhorn, SWD, or kernel mean-shift.
- **H4:** for conservative drifts, the field's own calibrated discrepancy decreases monotonically (up to noise) during training; non-conservative drifts can show non-monotone behaviour or plateaus.

### 1.9 Related work to position against (2026)

- Deng, Li, Li, Du, He: *Generative Modeling via Drifting* (arXiv 2602.04770).
- He, Khangaonkar, Pirsiavash, Bai, Kolouri: *Sinkhorn-Drifting Generative Models* (2603.12366).
- Cao, Wei, Liu: *Gradient flow drifting* (2603.10592).
- Drifting as score matching / WGF of a smoothed KL, with Fourier-space kernel analysis (2603.09936).
- Franz, Hoffmann, Martius: *Drifting fields are not conservative* (2604.06333).
- Gretton, Wenliang, Galashov, Thornton, De Bortoli, Doucet: *On the Wasserstein Gradient Flow Interpretation of Drifting Models* (2605.05118).
- *Finite-Particle Convergence Rates for Conservative and Non-Conservative Drifting Models* (2605.22795).
- *One-Step Generative Modeling via Unbalanced Optimal Transport* (2609.32708).
- W-Flow (Han et al., 2026).
- Background: Arbel et al. 2019 (MMD flow); Feydy et al. 2019 (Sinkhorn divergences); Hertrich et al. (sliced MMD/Riesz flows); Liutkus et al. 2019 (SW flows).

**Intended novelty:** a calibrated, *adaptive* combination of several discrepancy drifts within one drifting run (far field → fine scale, unbiased fixed point). The single-field interpretations above are prior work.

---

## Part 2: Implementation Brief (for Gemini, VS Code)

### 2.1 Environment

- `uv`, Python 3.11/3.12, PyTorch (GPU if available, clean CPU fallback), `pot`, `numpy`, `matplotlib`, `pytest`; optional `wandb` (off by default).
- `torch.float32` for training and fields (never fp16/bf16). Tests may use `float64`.
- No other dependencies. Configs are JSON plus `argparse`.

### 2.2 Repository structure

```text
adapt_velocity_field/
├── pyproject.toml
├── README_RUN.md                 # how to run each step, what each output means, what to look at
├── NOTES.md                      # ambiguities and implementation decisions (see 2.7)
├── configs/                      # one JSON per experiment (A, B, C, D) + method presets
├── src/
│   ├── distributions.py          # Gaussian Circle suite: samplers, mode centres, mode labels
│   ├── fields/
│   │   ├── base.py               # interface (below)
│   │   ├── w2_exact.py           # ot.emd matching, v = T(x) - x
│   │   ├── sliced_wasserstein.py # quantile-interpolated maps, closed-form off-sample potential
│   │   ├── sinkhorn.py           # log-domain, eps-scaling, tolerance stop, envelope potential
│   │   ├── mmd.py                # U-stat energy distance, multi-scale IMQ, imq_wide
│   │   └── kernel_meanshift.py   # Deng et al. drift (softmax normalizations, self-mask, multi-tau)
│   ├── calibration.py            # velocity noise floor, scalar null floor, potential scale -> JSON
│   ├── combiners.py              # snr_global, vsnr_schedule, additive_sum, potential_lse,
│   │                             # conflict_guard, hand_schedule, single-field passthrough
│   ├── generator.py              # residual MLP generator f_theta, EMA copy
│   ├── drifting.py               # drift computation + drifting loss + one training step
│   └── diagnostics.py            # W2 (ot.emd2) + null floor, mode KL, satellite mass,
│                                 # within-mode variance ratio, per-field calibrated D_k,
│                                 # Z/SNR/weights/effective shares, optional 2D curl of V
├── experiments/
│   ├── calibrate.py              # writes outputs/calibration/<exp>.json
│   ├── train.py                  # one run: --exp --method --seed --config
│   ├── sweep.py                  # loops train.py over the method matrix (owner runs it)
│   └── plot_results.py           # reads logs, writes figures (owner runs it)
└── tests/
    └── test_core.py
```

**Field interface (`fields/base.py`):**
```python
class Field:
    def velocity(self, query, model_samples, data_samples) -> Tensor  # [Q, d], all inputs except query detached
    def potential(self, query, model_samples, data_samples) -> Tensor # [Q], same convention; optional for kernel_meanshift
    def value(self, model_samples, data_samples) -> Tensor            # scalar D_k estimate
```
Model samples are always the detached generator outputs of the current batch. When the query equals the model batch, MMD and energy-distance fields must apply the U-statistic self-mask by index (`query_is_model=True` flag).

### 2.3 Generator, training loop, and logging

- **Generator:**
  - residual MLP, noise dim $m = d$, 4 blocks, width 256, SiLU, LayerNorm;
  - EMA copy (decay 0.999), used for evaluation.
- **Training step (`drifting.py`):**
  ```python
  eps = randn(N, m); x = G(eps)                       # N = 512
  y = sample_data(M)                                  # M = 512
  V = combiner(x.detach(), y, it)                     # combined drift at x, weights frozen this step
  V = normalize(V, mode=cfg.drift_norm)               # calibrated | rms | raw
  loss = ((x - (x + cfg.eta * V).detach())**2).sum(-1).mean()
  loss.backward(); opt.step(); ema.update()
  ```
  - Adam with lr 1e-4 (configurable), $\eta = 1.0$, optional gradient-norm clip;
  - 20k iterations by default; all of these are configurable.
- **Logging:**
  - every iteration: weights $\alpha_k$, $Z_k$, $\mathrm{SNR}_k$, effective shares, $\|V\|$ RMS, Sinkhorn iterations and error, wall-clock;
  - every 250 iterations (EMA generator, 2048 samples vs. 2048 held-out data): $W_2$, mode KL, satellite mass (Exp C), within-mode variance ratio, each field's calibrated $\mathcal{D}_k$;
  - write CSV per run under `outputs/<exp>/<method>/seed<k>/`, plus the saved config JSON and the final checkpoint;
  - also save 2048 samples as `.npy` at 0%, 10%, 25%, 50%, and 100% of training.
- **Null floor of the evaluation metric:** $W_2$ between two independent 2048-sample data draws, computed in `calibrate.py` and stored for plots.

### 2.4 Benchmarks (targets; noise $\mathcal{N}(0, I_m)$; 3 seeds)

- **Exp A:** centred 8-Gaussian circle, $R = 4$, $\sigma_{\text{mode}} = 0.25$.
- **Exp B:** the same circle shifted to $(15, 0)$.
- **Exp C:** 70% centred circle plus 30% 4-Gaussian satellite ring ($R = 1.5$, $\sigma = 0.25$) at $(14, 0)$.
- **Exp D:** Experiment B's circle in $(x_1, x_2)$ plus $\mathcal{N}(0, 0.2^2 I_{30})$ in the remaining 30 dimensions ($d = 32$).

### 2.5 Methods to compare (`sweep.py` matrix)

| Group | Methods |
| :-- | :-- |
| Reference | `w2_exact` |
| Single fields | `swd_128`, `sinkhorn_eps{0.05,0.25,2.0}`, `energy`, `imq`, `imq_wide` |
| Drifting baselines | `ms_tau{0.1,0.5,2.0}`, `ms_multi` (sum over the three τ) |
| Fixed combinations | `additive_sum` (triad and 4-field), `hand_schedule` |
| Adaptive | `snr_global` (2 scale variants × τ ∈ {1, 3, 10}), `vsnr_schedule`, `potential_lse` (β ∈ {0.3, 1, 3} × anchor ∈ {p, q}), `conflict_guard` (on `snr_global` τ=3 and on `additive_sum`) |

- Every method uses the same generator, optimizer, iterations, batch sizes, seeds, data draws, and calibration file.
- `sweep.py` takes `--exp`, `--methods` (a subset), and `--seeds`, and prints the commands it will run before running them.

### 2.6 Unit tests (`tests/test_core.py`; written, not run, by the agent)

1. **Sinkhorn envelope exactness.** $N = M = 64$, $d = 2$, $\varepsilon = 0.5$, float64, converged to $10^{-8}$. The detached-dual velocity matches $-N\cdot\nabla_{x_i}S_\varepsilon$ from autograd through the unrolled iterations, with relative $L^2$ error $< 10^{-4}$.
2. **Sinkhorn far-field convergence.** Model samples $\mathcal{N}(0, I_2)$, data from Experiment B, $\varepsilon = 0.05$ with ε-scaling: marginal error $< 10^{-4}$. Assert that the iteration count is logged.
3. **SWD gradient consistency.** Autograd $-\nabla\psi_{\text{SW}}$ at the samples equals the sorted-matching velocity (same θ, $N = M$), to $10^{-6}$ in float64.
4. **U-statistic conditional equilibrium (IMQ and energy distance).**
   - 16 fixed query points; $B = 8$; 5000 independent draws of model and data samples from $\mathcal{N}(0, I_2)$, with the query not in the model set.
   - U-statistic: the mean drift lies within the 99% Monte Carlo confidence interval of 0 at every query.
   - V-statistic: significantly nonzero at most queries.
5. **Zero drift on identical batches.** For every field, with model samples equal to data samples (same tensor): $\|V\|_\infty < 10^{-6}$. Sinkhorn is exempt (tolerance $10^{-3}$).
6. **Combiner = gradient of its potential.** For `snr_global`, `additive_sum`, and `potential_lse` (2D, float64), the combined drift equals $-\nabla_x$ of the corresponding combined potential computed by autograd ($\sum_k\alpha_k\psi_k/s_k$, $\sum_k\lambda_k\psi_k/\sigma_{v,k}$, $\Psi$), to $10^{-6}$.
7. **Drifting loss gradient.** For a tiny generator, $\nabla_\theta\mathcal{L}$ equals $-\frac{2\eta}{N}\sum_iJ_i^\top V(x_i)$, computed with `torch.func`, to $10^{-6}$. This confirms the stop-gradient is in place and the drift is not differentiated.
8. **Calibration sanity.** At $q = p$ with fresh batches: $\mathrm{SNR}_k \in [0.8, 1.25]$ for every field.

### 2.7 Rules for the implementing agent (Gemini)

1. **Implementation only.**
   - Do **not** run `train.py`, `sweep.py`, `calibrate.py`, `plot_results.py`, or `pytest`, and do not create any `outputs/`.
   - You may run only `uv sync` and `python -m compileall src experiments tests` to check that the code compiles.
   - Do not invent or report results.
2. **Readability over speed.** The owner will read the code to understand the dynamics.
   - Small functions, type hints, and a docstring citing the spec section and equation each function implements.
   - No clever vectorization tricks without a comment.
   - No over-engineering
   - No hidden defaults: everything lives in the config JSON.
3. **Never loosen a test threshold**, skip a test, or mark one `xfail`. If you believe a test is wrong, explain why in `NOTES.md` and leave it unchanged.
4. **Equal treatment of methods.** Do not add method-specific tuning, extra iterations, or extra batch size for any method.
5. **Record ambiguities.** Any place where this spec is ambiguous or you had to choose (e.g. the exact form of the extra softmax in kernel mean-shift, handling of $N \neq M$ in SWD, the ε-scaling ratio) goes in `NOTES.md` with the choice made and the alternative.
6. **`README_RUN.md` must contain**, in order:
   - environment setup;
   - running the tests and what each one checks;
   - running calibration;
   - running one method on one experiment;
   - running the sweep;
   - plotting.

   For each step it must list the files produced and which columns or figures to look at first, framed as questions (e.g. "Does $\mathrm{SNR}_k$ fall to ≈1 at the end? Which field's effective share dominates early?"), **not** as expected outcomes.
7. **Plots that `plot_results.py` must be able to produce** (it is not run by the agent):
   - sample scatter grids per method at the saved checkpoints;
   - $W_2$ vs. iteration and vs. wall-clock, with the null-floor line;
   - per-method telemetry ($\alpha_k$, $Z_k$, $\mathrm{SNR}_k$, effective shares vs. iteration);
   - per-field calibrated $\mathcal{D}_k$ vs. iteration (for H4);
   - for Experiment C, a 2D heatmap of $w_k(x)$ (`potential_lse`) and of effective shares (all combiners) over $[-6, 18]\times[-6, 6]$ at 10%, 40%, and 80% of training;
   - a summary table (CSV and Markdown): final $W_2$, iterations to $1.5\times$ the floor, mode KL, satellite mass, variance ratio, mean ± std over seeds.
8. **Reproducibility.** Seed torch, numpy, and python; save the resolved config next to every run; pin versions in `pyproject.toml` and commit `uv.lock`.
