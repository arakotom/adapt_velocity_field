#!/usr/bin/env python3
"""Evaluate 512D FFHQ-ALAE experiments (Exp K balanced, Exp L imbalanced).

Metrics (evaluated against held-out FFHQ test split):
  - Latent Bures-W2 (512D): exact Gaussian Bures-Wasserstein distance in 512D ALAE latent space
    (strictly penalizes variance shrinkage; squared Latent FD is also saved to CSV)
  - SWD-4096: 512D Sliced Wasserstein-2 over 4096 fixed random unit directions
  - 512D Var Ratio: mean per-coordinate variance ratio (target 1.000; catches variance collapse)
  - Precision / Coverage (k=5): Naeem et al. (2020) k-NN manifold precision and coverage
  - Class KL: KL divergence of frozen 6-class demographic classifier proportions vs. target weights
  - Minority Mass (Exp L): fraction classified as older faces {male_old, female_old} (target 0.100)
  - Image FID (optional): offline Inception-v3 FID on ALAE-decoded 1024x1024 faces when ALAE
    code/checkpoint and Inception weights are available locally
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.distributions import FFHQALAEDistribution, build_distribution
from src.method_names import CORE_METHODS, short_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 512D FFHQ-ALAE experiments (Exp K balanced / Exp L imbalanced)."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["K", "L"],
        choices=["K", "L"],
        help="FFHQ-ALAE experiments to evaluate (default: K L).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=[*CORE_METHODS, "sinkhorn_eps1.0_30", "sinkhorn_eps0.25"],
        help="Method keys to include (default: CORE_METHODS + sinkhorn_eps1.0_30 + sinkhorn_eps0.25).",
    )
    parser.add_argument("--num-projections", type=int, default=4096)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--n-fid", type=int, default=1000)
    parser.add_argument("--models-dir", type=str, default="ffhq_models")
    parser.add_argument("--ckpt-dir", type=str, default="ffhq_ckpt")
    parser.add_argument("--inception-dir", type=str, default="ffhq_models/inception_weights")
    parser.add_argument("--skip-image-fid", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def _mean_std(vals: list[float]) -> tuple[float, float]:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return math.nan, math.nan
    mean = statistics.fmean(finite)
    std = statistics.stdev(finite) if len(finite) > 1 else 0.0
    return mean, std


def _fmt_ms(m: float, s: float, fmt: str = ".4f") -> str:
    if not math.isfinite(m):
        return "—"
    return f"{m:{fmt}} ± {s:{fmt}}"


def _sqrtm_psd(mat: np.ndarray) -> np.ndarray:
    evals, evecs = np.linalg.eigh(0.5 * (mat + mat.T))
    evals = np.clip(evals, 0.0, None)
    return (evecs * np.sqrt(evals)[None, :]) @ evecs.T


def _bures_w2_and_fd(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return ``(Bures-W2, squared Fréchet distance)`` between empirical Gaussians of ``x`` and ``y``."""
    x64 = x.astype(np.float64, copy=False)
    y64 = y.astype(np.float64, copy=False)
    mu_x = x64.mean(axis=0)
    mu_y = y64.mean(axis=0)
    cov_x = np.cov(x64, rowvar=False)
    cov_y = np.cov(y64, rowvar=False)
    sqrt_y = _sqrtm_psd(cov_y)
    mid = _sqrtm_psd(sqrt_y @ cov_x @ sqrt_y)
    diff_mu = float(np.sum((mu_x - mu_y) ** 2))
    fd = max(0.0, diff_mu + float(np.trace(cov_x) + np.trace(cov_y) - 2.0 * np.trace(mid)))
    return math.sqrt(fd), fd


def _swd_w2(x: np.ndarray, y: np.ndarray, dirs: np.ndarray) -> float:
    """Exact Sliced Wasserstein-2 over fixed unit directions ``dirs`` [L, D]."""
    d_t = dirs.astype(np.float32, copy=False).T
    px = np.sort(x.astype(np.float32, copy=False) @ d_t, axis=0)
    py = np.sort(y.astype(np.float32, copy=False) @ d_t, axis=0)
    if px.shape[0] != py.shape[0]:
        idx = np.linspace(0, py.shape[0] - 1, px.shape[0]).round().astype(np.int64)
        py = py[idx]
    return float(np.sqrt(np.mean((px - py) ** 2)))


def _var_ratio_nd(x: np.ndarray, ref_var: np.ndarray) -> float:
    gen_var = np.var(x.astype(np.float64), axis=0, ddof=1)
    return float(np.mean(gen_var / np.maximum(ref_var, 1e-12)))


@torch.no_grad()
def _knn_precision_coverage(
    gen: torch.Tensor,
    ref: torch.Tensor,
    ref_radii: torch.Tensor,
) -> tuple[float, float]:
    """Compute k-NN manifold precision and coverage (Naeem et al., 2020) given precomputed ``ref_radii``."""
    dist_gr = torch.cdist(gen, ref, p=2)  # [N_gen, N_ref]
    precision = float((dist_gr <= ref_radii[None, :]).any(dim=1).to(torch.float32).mean().item())
    coverage = float((dist_gr.min(dim=0).values <= ref_radii).to(torch.float32).mean().item())
    return precision, coverage


class _OptionalALAEImageEvaluator:
    """Loads ALAE decoder and offline Inception-v3 once if checkpoints are available."""

    def __init__(
        self,
        models_dir: str,
        ckpt_dir: str,
        inception_dir: str,
        device: torch.device,
    ) -> None:
        self.device = device
        self.alae: nn.Module | None = None
        self.lod: int = 0
        self.num_layers: int = 1
        self.inception: nn.Module | None = None
        self._load_alae(models_dir, ckpt_dir)
        if self.alae is not None:
            self._load_inception(models_dir, inception_dir)

    def _load_alae(self, models_dir: str, ckpt_dir: str) -> None:
        alae_candidates = [
            os.path.join(models_dir, "ALAE"),
            models_dir,
            os.path.join(ckpt_dir, "ALAE"),
            ckpt_dir,
            "ALAE",
        ]
        alae_root = next(
            (p for p in alae_candidates if os.path.isfile(os.path.join(p, "model.py"))),
            None,
        )

        # Prioritize explicit checkpoint directory (e.g. ffhq_ckpt/ALAE/model_157.pth).
        ckpt_search_dirs = [d for d in [ckpt_dir, models_dir, "ALAE"] if os.path.isdir(d)]
        pth_files: list[str] = []
        seen: set[str] = set()
        for d in ckpt_search_dirs:
            for p in sorted(glob.glob(os.path.join(d, "**", "*.pth"), recursive=True)):
                if "inception" in os.path.basename(p).lower():
                    continue
                ap = os.path.abspath(p)
                if ap not in seen:
                    seen.add(ap)
                    pth_files.append(p)

        if alae_root is None:
            print(
                f"  [Info] ALAE model.py not found in {alae_candidates}; skipping image decoding/FID.",
                flush=True,
            )
            return
        if not pth_files:
            print(
                f"  [Info] No ALAE .pth checkpoint found in {ckpt_search_dirs}; skipping image decoding/FID.",
                flush=True,
            )
            return

        try:
            if alae_root not in sys.path:
                sys.path.insert(0, alae_root)
            from defaults import get_cfg_defaults
            from model import Model

            cfg = get_cfg_defaults()
            cfg_yaml = os.path.join(alae_root, "configs", "ffhq.yaml")
            if os.path.isfile(cfg_yaml):
                cfg.merge_from_file(cfg_yaml)
            cfg.freeze()

            alae = Model(
                startf=cfg.MODEL.START_CHANNEL_COUNT,
                layer_count=cfg.MODEL.LAYER_COUNT,
                maxf=cfg.MODEL.MAX_CHANNEL_COUNT,
                latent_size=cfg.MODEL.LATENT_SPACE_SIZE,
                dlatent_avg_beta=cfg.MODEL.DLATENT_AVG_BETA,
                style_mixing_prob=cfg.MODEL.STYLE_MIXING_PROB,
                mapping_layers=cfg.MODEL.MAPPING_LAYERS,
                channels=cfg.MODEL.CHANNELS,
                generator=cfg.MODEL.GENERATOR,
                encoder=cfg.MODEL.ENCODER,
            ).to(self.device)
            alae.eval()
            ckpt_path = next(
                (p for p in pth_files if "model_157" in p or "model_submitted" in p or "157" in p or "194" in p),
                pth_files[0],
            )
            state = torch.load(ckpt_path, map_location=self.device)
            if isinstance(state, dict) and "models" in state:
                m_dict = state["models"]
                if "generator_s" in m_dict or "generator" in m_dict:
                    dec_sd = m_dict.get("generator_s", m_dict.get("generator"))
                    missing, unexpected = alae.decoder.load_state_dict(dec_sd, strict=False)
                    if "mapping_fl_s" in m_dict or "mapping_fl" in m_dict:
                        alae.mapping_f.load_state_dict(
                            m_dict.get("mapping_fl_s", m_dict.get("mapping_fl")), strict=False
                        )
                else:
                    sd = m_dict.get("model_s", m_dict.get("model", next(iter(m_dict.values()))))
                    missing, unexpected = alae.load_state_dict(sd, strict=False)
            elif isinstance(state, dict) and "model_s" in state:
                missing, unexpected = alae.load_state_dict(state["model_s"], strict=False)
            elif isinstance(state, dict) and "model" in state:
                missing, unexpected = alae.load_state_dict(state["model"], strict=False)
            else:
                missing, unexpected = alae.load_state_dict(state, strict=False)

            self.alae = alae.to(self.device).eval()
            self.lod = int(cfg.MODEL.LAYER_COUNT - 1)
            self.num_layers = int(alae.mapping_f.num_layers)
            print(
                f"  [ALAE] Loaded code={alae_root}, ckpt={ckpt_path} "
                f"(missing={len(missing)}, unexpected={len(unexpected)})",
                flush=True,
            )
        except Exception as exc:
            print(f"  [Info] Could not initialize ALAE decoder ({exc}); skipping image decoding/FID.", flush=True)
            self.alae = None

    def _load_inception(self, models_dir: str, inception_dir: str) -> None:
        inc_dirs = [
            inception_dir,
            os.path.join(models_dir, "inception_weights"),
            "inception_weights",
        ]
        inc_pths: list[str] = []
        seen: set[str] = set()
        for d in inc_dirs:
            if os.path.isdir(d):
                for p in sorted(glob.glob(os.path.join(d, "**", "*.pth"), recursive=True)):
                    ap = os.path.abspath(p)
                    if ap not in seen:
                        seen.add(ap)
                        inc_pths.append(p)
        if not inc_pths:
            print(f"  [Info] No Inception-v3 .pth weights found in {inc_dirs}; skipping image FID.", flush=True)
            return
        try:
            from torchvision.models import inception_v3

            inc_path = next((p for p in inc_pths if "inception_v3" in os.path.basename(p).lower()), inc_pths[0])
            inc = inception_v3(weights=None, aux_logits=False, transform_input=False)
            inc.load_state_dict(torch.load(inc_path, map_location="cpu"), strict=False)
            inc.fc = nn.Identity()
            self.inception = inc.to(self.device).eval()
            print(f"  [Inception] Loaded weights from {inc_path}", flush=True)
        except Exception as exc:
            print(f"  [Info] Could not initialize Inception-v3 ({exc}); skipping image FID.", flush=True)
            self.inception = None

    @property
    def has_decoder(self) -> bool:
        return self.alae is not None

    @property
    def has_fid(self) -> bool:
        return self.alae is not None and self.inception is not None

    @torch.no_grad()
    def decode(self, w_batch: torch.Tensor, bs: int = 16) -> torch.Tensor:
        """Decode a small batch of latents (e.g. 16 for plotting) to CPU images in ``[0, 1]``."""
        assert self.alae is not None
        imgs = []
        for i in range(0, w_batch.shape[0], bs):
            w = w_batch[i : i + bs].to(self.device, dtype=torch.float32)
            if w.ndim == 2:
                w = w.unsqueeze(1).repeat(1, self.num_layers, 1)
            rec = self.alae.decoder(w, self.lod, 1.0, noise=False)
            rec = ((rec.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
            imgs.append(rec)
        return torch.cat(imgs, dim=0)

    @torch.no_grad()
    def decode_to_inception_features(self, w_batch: torch.Tensor, bs: int = 16) -> np.ndarray:
        """Stream ALAE decoding -> 299x299 resize -> Inception-v3 directly on GPU (low RAM)."""
        assert self.alae is not None and self.inception is not None
        feats = []
        for i in range(0, w_batch.shape[0], bs):
            w = w_batch[i : i + bs].to(self.device, dtype=torch.float32)
            if w.ndim == 2:
                w = w.unsqueeze(1).repeat(1, self.num_layers, 1)
            rec = self.alae.decoder(w, self.lod, 1.0, noise=False).clamp(-1.0, 1.0)
            x = nn.functional.interpolate(rec, size=(299, 299), mode="bilinear", align_corners=False)
            feats.append(self.inception(x).cpu().numpy())
        return np.concatenate(feats, axis=0)


def _render_aligned_table(
    title: str,
    info_lines: list[str],
    headers: list[str],
    rows: list[list[str]],
) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt(r: list[str]) -> str:
        return " | ".join(
            f"{c:<{widths[i]}}" if i == 0 else f"{c:>{widths[i]}}"
            for i, c in enumerate(r)
        )

    sep = "-+-".join("-" * w for w in widths)
    out = [f"\n{title}"]
    for info in info_lines:
        out.append(f"  {info}")
    out.extend(["=" * len(sep), _fmt(headers), sep])
    for row in rows:
        out.append(_fmt(row))
    out.append("=" * len(sep))
    return "\n".join(out)


def evaluate_ffhq_exp(
    exp: str,
    args: argparse.Namespace,
    img_eval: _OptionalALAEImageEvaluator | None,
    device: torch.device,
) -> None:
    exp_dir = args.output_dir / exp
    if not exp_dir.exists():
        print(f"[Skip] Output directory not found: {exp_dir}", flush=True)
        return

    cfg_path = _REPO_ROOT / "configs" / f"exp_{exp.lower()}.json"
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    dist = build_distribution(cfg["distribution"])
    assert isinstance(dist, FFHQALAEDistribution)

    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    ref_test_t = dist.sample_eval(4096, generator=rng, device="cpu", dtype=torch.float32)
    ref_test = ref_test_t.numpy()
    ref_var = np.var(ref_test.astype(np.float64), axis=0, ddof=1)

    # Precompute k-NN reference radii on a 2048-sample test subset (matched to sample batch size).
    ref_knn = ref_test_t[:2048].to(device=device, dtype=torch.float32)
    dist_rr = torch.cdist(ref_knn, ref_knn, p=2)
    ref_radii = torch.kthvalue(dist_rr, k=args.knn_k + 1, dim=1).values

    # Fixed random unit directions for SWD-4096.
    np_rng = np.random.default_rng(args.seed)
    dirs = np_rng.standard_normal((args.num_projections, dist.dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # Precompute reference Inception features once if ALAE + Inception are available.
    ref_inc_feats: np.ndarray | None = None
    if img_eval is not None and img_eval.has_fid:
        n_fid = min(int(args.n_fid), ref_test_t.shape[0])
        ref_raw = dist.unstandardize(ref_test_t[:n_fid])
        print(f"[Exp {exp}] Extracting Inception features for {n_fid} held-out test faces...", flush=True)
        ref_inc_feats = img_eval.decode_to_inception_features(ref_raw)

    # True test-vs-test reference floor (5 independent 2048-sample test draws).
    ref_bw2, ref_swds, ref_vrs, ref_precs, ref_covs = [], [], [], [], []
    for _ in range(5):
        t_draw_t = dist.sample_eval(2048, generator=rng, device="cpu", dtype=torch.float32)
        t_draw = t_draw_t.numpy()
        bw2, _ = _bures_w2_and_fd(t_draw, ref_test)
        ref_bw2.append(bw2)
        ref_swds.append(_swd_w2(t_draw, ref_test, dirs))
        ref_vrs.append(_var_ratio_nd(t_draw, ref_var))
        p_val, c_val = _knn_precision_coverage(t_draw_t.to(device), ref_knn, ref_radii)
        ref_precs.append(p_val)
        ref_covs.append(c_val)
    rb_m, rb_s = _mean_std(ref_bw2)
    rs_m, rs_s = _mean_std(ref_swds)
    rv_m, rv_s = _mean_std(ref_vrs)
    rp_m, rp_s = _mean_std(ref_precs)
    rc_m, rc_s = _mean_std(ref_covs)

    has_min = dist.has_satellite
    target_min_mass = (
        float(sum(dist.weights[i].item() for i in dist.satellite_indices)) if has_min else math.nan
    )
    has_img_fid = ref_inc_feats is not None

    records: list[dict[str, Any]] = []
    decoded_panels: list[tuple[str, torch.Tensor]] = []
    if not args.no_plots and img_eval is not None and img_eval.has_decoder:
        decoded_panels.append(("True Test", img_eval.decode(dist.unstandardize(ref_test_t[:16]))))

    for method in args.methods:
        mdir = exp_dir / method
        if not mdir.exists():
            continue
        seed_dirs = sorted(
            p
            for p in mdir.iterdir()
            if p.is_dir()
            and p.name.startswith("seed")
            and (p / "samples_pct100.npy").exists()
            and (p / "checkpoint_final.pt").exists()
        )
        if not seed_dirs:
            continue

        sname = short_name(method)
        print(f"[Exp {exp}] Evaluating {sname} ({len(seed_dirs)} seeds)...", flush=True)
        bw2_s, fd_s, swd_s, vr_s, prec_s, cov_s, kl_s, min_s, min_err_s, fid_img_s, wc_s = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        saved_method_grid = False

        for sdir in seed_dirs:
            arr = np.load(sdir / "samples_pct100.npy")
            bw2, fd = _bures_w2_and_fd(arr, ref_test)
            bw2_s.append(bw2)
            fd_s.append(fd)
            swd_s.append(_swd_w2(arr, ref_test, dirs))
            vr_s.append(_var_ratio_nd(arr, ref_var))

            q_t = torch.from_numpy(arr).to(dtype=torch.float32)
            prec, cov = _knn_precision_coverage(q_t[:2048].to(device), ref_knn, ref_radii)
            prec_s.append(prec)
            cov_s.append(cov)

            pred_ids, _ = dist.nearest_mode(q_t)
            counts = torch.bincount(pred_ids, minlength=dist.num_modes).to(dtype=torch.float64)
            p_hat = counts / float(q_t.shape[0])
            p_true = dist.weights.to(dtype=torch.float64)
            nz = p_hat > 0
            kl_s.append(float((p_hat[nz] * torch.log(p_hat[nz] / p_true[nz])).sum().item()))

            if has_min:
                m_mass = float(sum(p_hat[i].item() for i in dist.satellite_indices))
                min_s.append(m_mass)
                min_err_s.append(abs(m_mass - target_min_mass))

            if img_eval is not None and img_eval.has_decoder:
                q_raw = dist.unstandardize(q_t)
                if not args.no_plots and not saved_method_grid:
                    grid_imgs = img_eval.decode(q_raw[:16])
                    decoded_panels.append((sname, grid_imgs))
                    try:
                        from torchvision.utils import save_image

                        save_image(grid_imgs, exp_dir / f"samples_{sname}.png", nrow=4, padding=2)
                    except Exception:
                        pass
                    saved_method_grid = True
                if has_img_fid and ref_inc_feats is not None:
                    n_fid = min(int(args.n_fid), q_raw.shape[0], ref_inc_feats.shape[0])
                    gen_feats = img_eval.decode_to_inception_features(q_raw[:n_fid])
                    _, img_fid = _bures_w2_and_fd(gen_feats, ref_inc_feats[:n_fid])
                    fid_img_s.append(img_fid)

            train_csv = sdir / "train_log.csv"
            if train_csv.exists():
                with train_csv.open("r", encoding="utf-8") as fh:
                    trows = list(csv.DictReader(fh))
                if trows:
                    try:
                        wc_s.append(float(trows[-1].get("wall_clock_sec", "nan")))
                    except ValueError:
                        pass

        bw2_m, bw2_sd = _mean_std(bw2_s)
        fd_m, fd_sd = _mean_std(fd_s)
        swd_m, swd_sd = _mean_std(swd_s)
        vr_m, vr_sd = _mean_std(vr_s)
        prec_m, prec_sd = _mean_std(prec_s)
        cov_m, cov_sd = _mean_std(cov_s)
        kl_m, kl_sd = _mean_std(kl_s)
        mm_m, mm_sd = _mean_std(min_s)
        me_m, me_sd = _mean_std(min_err_s)
        ifid_m, ifid_sd = _mean_std(fid_img_s)
        wc_m, wc_sd = _mean_std(wc_s)

        records.append(
            {
                "method": method,
                "short_name": sname,
                "n_seeds": len(seed_dirs),
                "latent_bw2_mean": bw2_m,
                "latent_bw2_std": bw2_sd,
                "latent_fd_mean": fd_m,
                "latent_fd_std": fd_sd,
                "swd_mean": swd_m,
                "swd_std": swd_sd,
                "var_ratio_mean": vr_m,
                "var_ratio_std": vr_sd,
                "precision_mean": prec_m,
                "precision_std": prec_sd,
                "coverage_mean": cov_m,
                "coverage_std": cov_sd,
                "class_kl_mean": kl_m,
                "class_kl_std": kl_sd,
                "min_mass_mean": mm_m,
                "min_mass_std": mm_sd,
                "min_err_mean": me_m,
                "min_err_std": me_sd,
                "image_fid_mean": ifid_m,
                "image_fid_std": ifid_sd,
                "wall_clock_mean": wc_m,
                "wall_clock_std": wc_sd,
            }
        )

    if not records:
        print(f"[Exp {exp}] No completed runs found.", flush=True)
        return

    records.sort(key=lambda r: r["latent_bw2_mean"])

    headers = [
        "Method",
        "Seeds",
        "Latent Bures-W2",
        "SWD-4096",
        "512D Var Ratio",
        "Precision",
        "Coverage",
        "Class KL",
    ]
    if has_min:
        headers.extend([f"|Min - {target_min_mass:.2f}|", "Min Mass"])
    if has_img_fid:
        headers.append("Image FID")
    headers.append("Time (s)")

    plain_rows, md_rows = [], []
    for r in records:
        cells = [
            str(r["n_seeds"]),
            _fmt_ms(r["latent_bw2_mean"], r["latent_bw2_std"]),
            _fmt_ms(r["swd_mean"], r["swd_std"]),
            _fmt_ms(r["var_ratio_mean"], r["var_ratio_std"], ".3f"),
            _fmt_ms(r["precision_mean"], r["precision_std"], ".3f"),
            _fmt_ms(r["coverage_mean"], r["coverage_std"], ".3f"),
            _fmt_ms(r["class_kl_mean"], r["class_kl_std"]),
        ]
        if has_min:
            cells.append(_fmt_ms(r["min_err_mean"], r["min_err_std"]))
            cells.append(_fmt_ms(r["min_mass_mean"], r["min_mass_std"]))
        if has_img_fid:
            cells.append(_fmt_ms(r["image_fid_mean"], r["image_fid_std"], ".2f"))
        cells.append(_fmt_ms(r["wall_clock_mean"], r["wall_clock_std"], ".1f"))
        plain_rows.append([r["short_name"], *cells])
        md_rows.append([f"`{r['short_name']}`", *cells])

    kind = "Imbalanced (90/10, older minority)" if has_min else "Balanced (6 demographic classes)"
    title = f"Experiment {exp} — 512D FFHQ-ALAE ({kind})"
    info_lines = [
        f"True Test Ref : Latent Bures-W2 = {rb_m:.4f} ± {rb_s:.4f}, SWD-4096 = {rs_m:.4f} ± {rs_s:.4f}, "
        f"512D Var Ratio = {rv_m:.3f} ± {rv_s:.3f}, Prec = {rp_m:.3f} ± {rp_s:.3f}, Cov = {rc_m:.3f} ± {rc_s:.3f}",
    ]
    print(_render_aligned_table(title, info_lines, headers, plain_rows), flush=True)

    md_lines = [f"## {title}", "", f"- {info_lines[0]}", ""]
    md_lines.append("| " + " | ".join(headers) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in md_rows:
        md_lines.append("| " + " | ".join(row) + " |")
    md_path = exp_dir / "results_table.md"
    csv_path = exp_dir / "results_table.csv"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved: {md_path} and {csv_path}", flush=True)

    # Save side-by-side decoded face comparison grid if ALAE decoder was available.
    if not args.no_plots and decoded_panels:
        n_panels = len(decoded_panels)
        ncols = min(4, n_panels)
        nrows = math.ceil(n_panels / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.8 * nrows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax, (label, imgs_t) in zip(axes_flat, decoded_panels):
            # Downsample each decoded 1024x1024 face to 128x128 for a crisp 4x4 panel.
            small = nn.functional.interpolate(imgs_t, size=(128, 128), mode="bilinear", align_corners=False)
            small_np = small.permute(0, 2, 3, 1).numpy()  # [16, 128, 128, 3]
            canvas = np.zeros((4 * 128, 4 * 128, 3), dtype=np.float32)
            for idx in range(min(16, small_np.shape[0])):
                rr, cc = divmod(idx, 4)
                canvas[rr * 128 : (rr + 1) * 128, cc * 128 : (cc + 1) * 128] = small_np[idx]
            ax.imshow(np.clip(canvas, 0.0, 1.0))
            ax.set_title(label, fontsize=10)
            ax.axis("off")
        for ax in axes_flat[n_panels:]:
            ax.axis("off")
        fig.suptitle(f"Experiment {exp} — 512D FFHQ-ALAE Decoded Samples ({kind})")
        fig.tight_layout()
        grid_path = exp_dir / "ffhq_grid_comparison.png"
        fig.savefig(grid_path, dpi=180)
        plt.close(fig)
        print(f"Saved decoded face comparison grid to: {grid_path}", flush=True)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_eval = (
        None
        if args.skip_image_fid
        else _OptionalALAEImageEvaluator(args.models_dir, args.ckpt_dir, args.inception_dir, device)
    )
    for exp in args.exps:
        evaluate_ffhq_exp(exp, args, img_eval, device)


if __name__ == "__main__":
    main()
