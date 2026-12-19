"""Train and evaluate one-step drifting generators in FFHQ-ALAE 512D latent space.

Supports: oneshot (T=1), pure_sw, full_sinkhorn (l=30), adaptive_sinkhorn, and htad (2-Phase HTAD).
Saves metrics JSON and generated 512D latents; computes image FID if ALAE decoder and Inception weights are present.
"""

import argparse
import glob
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

from src.flow_anneal.models_htad import HTADGenerator2D
from src.flow_anneal.optimal_transport import (
    compute_sliced_wasserstein_velocity_field,
    compute_mmd_rbf_velocity_field,
    compute_sinkhorn_drift_field_from_algorithm1_log,
    compute_sinkhorn_drift_field_adaptive_log,
    compute_sinkhorn_divergence,
)
from src.flow_anneal.htad_criteria import (
    compute_cost_normalized_kinetic_potential,
    compute_tangent_realizability,
    compute_3point_curl_defect,
    compute_helmholtz_tangent_score,
)
from src.flow_anneal.train_htad import _half_phase_relative_change
from src.flow_anneal.train_pcgs import train_pcgs_2d
from src.flow_anneal.training import make_ema_copy, update_ema, WallClock
from src.flow_anneal.metrics import coverage as compute_coverage, precision as compute_precision
from src.ffhq_alae.data_ffhq import FFHQ_CLASSES, load_ffhq_class_latents


def _frechet_distance_np(x: np.ndarray, y: np.ndarray) -> float:
    """Closed-form Fréchet distance between two empirical Gaussian fits."""
    from scipy import linalg
    mu1, mu2 = x.mean(axis=0), y.mean(axis=0)
    sigma1 = np.cov(x, rowvar=False)
    sigma2 = np.cov(y, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


@torch.no_grad()
def _try_compute_image_fid(
    gen_raw: torch.Tensor,
    ref_raw: torch.Tensor,
    models_dir: str,
    inception_dir: str,
    device: torch.device,
    plot_path: str = None,
    n_fid: int = 1000,
):
    """Decode 512D latents with ALAE (if available in models_dir) and compute offline Inception FID."""
    # Locate ALAE repo/code and checkpoint (excluding inception weights)
    search_dirs = [d for d in [models_dir, "ffhq_ckpt", "ALAE"] if os.path.isdir(d)]
    if not search_dirs:
        print(f"  [Info] Skipped ALAE image FID (none of {[models_dir, 'ffhq_ckpt']} found)", flush=True)
        return None

    alae_candidates = [models_dir, os.path.join(models_dir, "ALAE"), "ffhq_ckpt", os.path.join("ffhq_ckpt", "ALAE"), "ALAE"]
    alae_root = next((p for p in alae_candidates if os.path.isfile(os.path.join(p, "model.py"))), None)
    pth_files = []
    for d in search_dirs:
        for p in sorted(glob.glob(os.path.join(d, "**", "*.pth"), recursive=True)):
            if "inception" not in os.path.basename(p).lower():
                pth_files.append(p)
    if alae_root is None:
        print(f"  [Info] Skipped ALAE image FID (ALAE model.py not found in {alae_candidates}; clone podgorskiy/ALAE into {models_dir}/ALAE)", flush=True)
        return None
    if not pth_files:
        print(f"  [Info] Skipped ALAE image FID (no ALAE .pth checkpoint found in {search_dirs})", flush=True)
        return None

    try:
        if alae_root not in sys.path:
            sys.path.insert(0, alae_root)
        from defaults import get_cfg_defaults
        from model import Model
        from checkpointer import Checkpointer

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
        ).to(device)
        alae.eval()
        ckpt_path = next((p for p in pth_files if "model_submitted" in p or "157" in p or "194" in p), pth_files[0])
        state = torch.load(ckpt_path, map_location=device)
        if isinstance(state, dict) and "models" in state:
            m_dict = state["models"]
            if "generator_s" in m_dict or "generator" in m_dict:
                dec_sd = m_dict.get("generator_s", m_dict.get("generator"))
                missing, unexpected = alae.decoder.load_state_dict(dec_sd, strict=False)
                if "mapping_fl_s" in m_dict or "mapping_fl" in m_dict:
                    alae.mapping_f.load_state_dict(m_dict.get("mapping_fl_s", m_dict.get("mapping_fl")), strict=False)
            else:
                sd = m_dict.get("model_s", m_dict.get("model", next(iter(m_dict.values()))))
                missing, unexpected = alae.load_state_dict(sd, strict=False)
        elif isinstance(state, dict) and "model_s" in state:
            missing, unexpected = alae.load_state_dict(state["model_s"], strict=False)
        elif isinstance(state, dict) and "model" in state:
            missing, unexpected = alae.load_state_dict(state["model"], strict=False)
        else:
            missing, unexpected = alae.load_state_dict(state, strict=False)
        print(f"  [ALAE] Loaded {ckpt_path} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
        alae.to(device).eval()

        # Decode small batch helper (noise=False avoids ALAE's CPU torch.randn bug and makes FID deterministic)
        def decode_latents(w_batch, bs=16):
            imgs = []
            lod = cfg.MODEL.LAYER_COUNT - 1
            for i in range(0, w_batch.shape[0], bs):
                w = w_batch[i:i + bs].to(device)
                if w.ndim == 2:
                    w = w.unsqueeze(1).repeat(1, alae.mapping_f.num_layers, 1)
                rec = alae.decoder(w, lod, 1.0, noise=False)
                rec = ((rec.clamp(-1.0, 1.0) + 1.0) * 0.5).cpu()
                imgs.append(rec)
            return torch.cat(imgs, dim=0)

        n_use = min(n_fid, gen_raw.shape[0], ref_raw.shape[0])
        gen_imgs = decode_latents(gen_raw[:n_use])
        print(f"  [ALAE] Decoded {n_use} imgs: min={gen_imgs.min():.3f}, max={gen_imgs.max():.3f}, std={gen_imgs.std():.3f}", flush=True)
        if plot_path is not None:
            from torchvision.utils import save_image
            os.makedirs(os.path.dirname(plot_path), exist_ok=True)
            save_image(gen_imgs[:16], plot_path, nrow=4, padding=2)

        # Offline Inception-v3 features from inception_dir (or models_dir/inception_weights)
        inc_dirs = [inception_dir, os.path.join(models_dir, "inception_weights")]
        inc_pths = []
        for d in inc_dirs:
            if os.path.isdir(d):
                inc_pths.extend(sorted(glob.glob(os.path.join(d, "**", "*.pth"), recursive=True)))
        if not inc_pths:
            print(f"  [Info] Skipped ALAE image FID (no Inception .pth found in {inc_dirs})", flush=True)
            return None
        from torchvision.models import inception_v3
        inc = inception_v3(weights=None, aux_logits=False, transform_input=False)
        inc.load_state_dict(torch.load(inc_pths[0], map_location="cpu"), strict=False)
        inc.fc = nn.Identity()
        inc.to(device).eval()

        def get_feats(imgs, bs=32):
            feats = []
            for i in range(0, imgs.shape[0], bs):
                x = imgs[i:i + bs].to(device)
                x = nn.functional.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
                x = (x - 0.5) * 2.0
                feats.append(inc(x).cpu().numpy())
            return np.concatenate(feats, axis=0)

        ref_imgs = decode_latents(ref_raw[:n_use])
        return _frechet_distance_np(get_feats(gen_imgs), get_feats(ref_imgs))
    except Exception as e:
        print(f"  [Info] Skipped ALAE image FID ({e})", flush=True)
        return None


@torch.no_grad()
def evaluate_ffhq(
    gen: nn.Module,
    test_latents: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    standardize: bool,
    device: torch.device,
    models_dir: str,
    inception_dir: str,
    n_eval: int = 1000,
    plot_path: str = None,
):
    gen.eval()
    dim = test_latents.shape[1]
    n_use = min(n_eval, test_latents.shape[0])

    z_prior = torch.randn(n_use, dim, device=device)
    gen_lat = gen(z_prior)
    ref_idx = torch.randperm(test_latents.shape[0], device=device)[:n_use]
    ref_lat = test_latents[ref_idx]

    cov = float(compute_coverage(gen_lat, ref_lat))
    prec = float(compute_precision(gen_lat, ref_lat))
    f1 = 2.0 * cov * prec / max(cov + prec, 1e-12)

    try:
        import ot
        M_cost = torch.cdist(gen_lat, ref_lat, p=2).pow(2).cpu().numpy()
        a = np.full(n_use, 1.0 / n_use)
        b = np.full(n_use, 1.0 / n_use)
        emd_w2 = float(ot.emd2(a, b, M_cost, numItermax=200000))
    except Exception:
        emd_w2 = float(compute_sinkhorn_divergence(gen_lat[:512], ref_lat[:512], epsilon=1.0, max_iter=100))

    try:
        latent_fd = _frechet_distance_np(gen_lat.cpu().numpy(), ref_lat.cpu().numpy())
    except Exception:
        latent_fd = float("nan")

    gen_raw = (gen_lat * std.to(device) + mean.to(device)) if standardize else gen_lat
    ref_raw = (ref_lat * std.to(device) + mean.to(device)) if standardize else ref_lat
    image_fid = _try_compute_image_fid(
        gen_raw, ref_raw, models_dir=models_dir, inception_dir=inception_dir,
        device=device, plot_path=plot_path, n_fid=min(1000, n_use),
    )

    return {
        "latent_emd_w2": emd_w2,
        "latent_fd": latent_fd,
        "coverage": cov,
        "precision": prec,
        "f1": f1,
        "image_fid": image_fid,
    }, gen_raw.cpu().numpy()


def train_ffhq(args):
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_latents, test_latents, mean, std = load_ffhq_class_latents(
        data_dir=args.data_dir, cls_name=args.cls, standardize=args.standardize,
    )
    train_latents = train_latents.to(device)
    test_latents = test_latents.to(device)
    N_train, dim = train_latents.shape

    model = HTADGenerator2D(input_dim=dim, hidden_dim=args.hidden_dim, output_dim=dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    ema_model = make_ema_copy(model, args.ema_decay)

    inner_iters_record = []
    switch_step = stopped_step = stop_reason = None

    is_htad_like = args.method in ("htad", "sw_mmd")
    phase2_name = "ADAPTIVE_SINKHORN" if args.method == "htad" else "MMD_RBF"
    phase = "SW" if is_htad_like else args.method.upper()
    t_drift_ema = None
    phase1_history, phase2_history, recent_scores = [], [], []
    last_sw_ds = last_sw_dl = last_ds = last_dl = None
    sw_streak = stop_streak = rise_streak = 0
    min_score_p2 = None
    effective_burnin = args.htad_stop_burnin

    print(
        f"\nFFHQ-ALAE 512D | cls={args.cls} (N_tr={N_train}, N_te={test_latents.shape[0]}) "
        f"| method={args.method} | tau={args.tau} | iters={args.num_iters} | bs={args.batch_size} | seed={args.seed}",
        flush=True,
    )

    eval_net = None
    with WallClock() as clock:
        if args.method == "pcgs":
            sample_fn = lambda n: train_latents[torch.randint(0, N_train, (n,), device=device)]
            def sample_four_disjoint(n):
                perm = torch.randperm(N_train, device=device)[:4 * n]
                return tuple(train_latents[perm[i * n:(i + 1) * n]] for i in range(4))
            pcgs_res = train_pcgs_2d(
                model=model,
                optimizer=optimizer,
                dataset_name=f"ffhq_{args.cls}",
                num_iters=args.num_iters,
                batch_size=args.batch_size,
                device=str(device),
                L_slices=args.num_slices,
                tau=args.tau,
                l_min=4,
                l_max=20,
                k_chk=2,
                drift_tol=0.1,
                ema_decay=args.ema_decay,
                monitor_every=args.pcgs_monitor_every,
                n_mon=min(512, args.batch_size, max(64, N_train // 4)),
                early_stop=True,
                dim=dim,
                sample_fn=sample_fn,
                sample_four_disjoint_fn=sample_four_disjoint,
            )
            eval_net = pcgs_res["eval_model"]
            switch_step = pcgs_res["switch_step"]
            stopped_step = pcgs_res["stopped_step"]
            stop_reason = pcgs_res["stop_reason"]
            inner_iters_record = pcgs_res["inner_iters_record"]
        for step in range(1, 1 if args.method == "pcgs" else args.num_iters + 1):
            do_monitor = (
                is_htad_like
                and (step == 1 or step % 50 == 0 or step == args.num_iters or step % 500 == 0)
            )
            eps = torch.randn(args.batch_size, dim, device=device)
            eps_ref = torch.randn(args.batch_size, dim, device=device)
            idx = torch.randint(0, N_train, (args.batch_size,), device=device)
            y_pos = train_latents[idx]

            if do_monitor:
                x, h = model(eps, return_features=True)
            else:
                x = model(eps, return_features=False)
                h = None
            with torch.no_grad():
                x_ref = model(eps_ref, return_features=False)

            inner_l = 0
            if args.method == "oneshot":
                with torch.no_grad():
                    V = compute_sinkhorn_drift_field_from_algorithm1_log(x.detach(), y_pos, x_ref.detach(), tau=args.tau, T=1)
                inner_l = 1
                inner_iters_record.append(1)
            elif args.method == "pure_sw":
                with torch.no_grad():
                    V = compute_sliced_wasserstein_velocity_field(x.detach(), y_pos, X_neg=x_ref.detach(), num_slices=args.num_slices)
            elif args.method == "pure_mmd":
                with torch.no_grad():
                    V = compute_mmd_rbf_velocity_field(x.detach(), y_pos, X_neg=x_ref.detach(), bandwidth_scale=1.0)
            elif args.method == "pure_mmd_tau":
                with torch.no_grad():
                    V = compute_mmd_rbf_velocity_field(x.detach(), y_pos, X_neg=x_ref.detach(), fixed_two_sigma_sq=args.tau)
            elif args.method == "full_sinkhorn":
                with torch.no_grad():
                    V = compute_sinkhorn_drift_field_from_algorithm1_log(
                        x.detach(), y_pos, x_ref.detach(), tau=args.tau, T=args.full_sinkhorn_iters
                    )
                inner_l = args.full_sinkhorn_iters
                inner_iters_record.append(inner_l)
            elif args.method == "adaptive_sinkhorn":
                V, inner_l = compute_sinkhorn_drift_field_adaptive_log(
                    x.detach(), y_pos, x_ref.detach(), tau=args.tau, T_min=4, T_max=20, check_every=2, tol=0.1
                )
                inner_iters_record.append(inner_l)
            elif is_htad_like:
                if do_monitor:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                if phase == "SW":
                    V = compute_sliced_wasserstein_velocity_field(x.detach(), y_pos, X_neg=x_ref.detach(), num_slices=args.num_slices)
                elif args.method == "sw_mmd":
                    V = compute_mmd_rbf_velocity_field(x.detach(), y_pos, X_neg=x_ref.detach(), bandwidth_scale=1.0)
                else:
                    V, inner_l = compute_sinkhorn_drift_field_adaptive_log(
                        x.detach(), y_pos, x_ref.detach(), tau=args.tau, T_min=4, T_max=20, check_every=2, tol=0.1
                    )
                    inner_iters_record.append(inner_l)
                if do_monitor:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    dt = time.perf_counter() - t0
                    t_drift_ema = dt if t_drift_ema is None else 0.8 * t_drift_ema + 0.2 * dt
                    rho_t = compute_tangent_realizability(V.detach(), h.detach()).item()
                    kappa_t = compute_cost_normalized_kinetic_potential(V.detach(), t_drift_ema).item()
                    R_t = 0.0 if (phase == "SW" or args.method == "sw_mmd") else compute_3point_curl_defect(V.detach(), x.detach()).item()
                    score_t = compute_helmholtz_tangent_score(
                        torch.tensor(kappa_t), torch.tensor(rho_t), torch.tensor(R_t)
                    ).item()
                    recent_scores.append(score_t)
                    if len(recent_scores) > 20:
                        recent_scores.pop(0)

            target = (x + V).detach()
            loss = nn.functional.mse_loss(x, target)

            if is_htad_like and do_monitor:
                loss_val = loss.item()
                if phase == "SW":
                    phase1_history.append((step, score_t, loss_val))
                    last_sw_ds, last_sw_dl = _half_phase_relative_change(
                        phase1_history, step, phase_start=0, min_elapsed=args.t_warm, two_sided_s=True
                    )
                else:
                    phase2_history.append((step, score_t, loss_val))
                    last_ds, last_dl = _half_phase_relative_change(
                        phase2_history, step, phase_start=switch_step or 0, min_elapsed=args.htad_stop_burnin, two_sided_s=False
                    )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if ema_model is not None:
                update_ema(ema_model, model, args.ema_decay)

            if is_htad_like and phase == "SW":
                sw_plateau = False
                if do_monitor and step >= args.t_warm and step % 500 == 0 and last_sw_ds is not None and last_sw_dl is not None:
                    if max(last_sw_ds, last_sw_dl) <= args.htad_sw_tol:
                        sw_streak += 1
                        if sw_streak >= 3:
                            sw_plateau = True
                    else:
                        sw_streak = 0
                if sw_plateau or step >= (args.num_iters // 2):
                    phase = phase2_name
                    switch_step = step
                    effective_burnin = max(args.htad_stop_burnin, switch_step)
                    t_drift_ema = None
                    print(f"  [{args.method.upper()}] Switched to {phase2_name} at step {step} (burnin={effective_burnin})", flush=True)

            should_stop = False
            if (
                is_htad_like
                and phase == phase2_name
                and switch_step is not None
                and step >= switch_step + effective_burnin
                and (step - switch_step) % 500 == 0
            ):
                if last_ds is not None and abs(last_ds) <= args.htad_stop_tol:
                    stop_streak += 1
                    if stop_streak >= 3:
                        stopped_step = step
                        stop_reason = "score_stationarity"
                        should_stop = True
                else:
                    stop_streak = 0
                avg_s = sum(recent_scores) / len(recent_scores) if recent_scores else None
                if avg_s is not None:
                    if min_score_p2 is None or avg_s <= min_score_p2:
                        min_score_p2 = avg_s
                        rise_streak = 0
                    elif last_ds is not None and last_ds < 0.0:
                        rise_streak += 1
                        if not should_stop and rise_streak >= 5:
                            stopped_step = step
                            stop_reason = "score_increasing"
                            should_stop = True
                    else:
                        rise_streak = 0

            if step == 1 or step % 5000 == 0 or step == args.num_iters or should_stop:
                print(f"  [{phase}] Iter {step:06d}/{args.num_iters} | Loss: {loss.item():.6f} | l={inner_l}", flush=True)
            if should_stop:
                print(f"  [HTAD] Early stopped at step {step} (reason={stop_reason})", flush=True)
                break

    if eval_net is None:
        eval_net = ema_model if ema_model is not None else model
    plot_path = os.path.join(args.plots_dir, f"samples_{args.cls}_{args.method}_tau{args.tau:g}_seed{args.seed}.png")
    metrics, gen_raw_np = evaluate_ffhq(
        eval_net, test_latents, mean, std, args.standardize, device,
        models_dir=args.models_dir, inception_dir=args.inception_dir,
        n_eval=args.n_eval, plot_path=plot_path,
    )
    avg_l = float(np.mean(inner_iters_record)) if inner_iters_record else 0.0

    os.makedirs(args.results_dir, exist_ok=True)
    tag = f"ffhq_{args.cls}_{args.method}_tau{args.tau:g}_seed{args.seed}"
    np.save(os.path.join(args.results_dir, f"latents_{tag}.npy"), gen_raw_np)

    out_json = os.path.join(args.results_dir, f"{tag}.json")
    payload = {
        "cls": args.cls,
        "method": args.method,
        "tau": args.tau,
        "seed": args.seed,
        "num_iters": args.num_iters,
        "switch_step": switch_step,
        "stopped_step": stopped_step,
        "stop_reason": stop_reason,
        "avg_sinkhorn_iters": avg_l,
        "train_wallclock_s": clock.elapsed,
        "metrics": metrics,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    fid_str = f"{metrics['image_fid']:.2f}" if metrics["image_fid"] is not None else "N/A"
    print(
        f"Done in {clock.elapsed:.1f}s | EMD={metrics['latent_emd_w2']:.2f} | LFD={metrics['latent_fd']:.2f} "
        f"| F1={metrics['f1']:.4f} | FID={fid_str} | saved to {out_json}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="FFHQ-ALAE 512D latent-space drifting benchmark")
    parser.add_argument("--cls", type=str, default="male_adult", choices=FFHQ_CLASSES + ["all"])
    parser.add_argument("--method", type=str, required=True, choices=["oneshot", "pure_sw", "pure_mmd", "pure_mmd_tau", "sw_mmd", "full_sinkhorn", "adaptive_sinkhorn", "htad", "pcgs"])
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--num-iters", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--num-slices", type=int, default=512)
    parser.add_argument("--full-sinkhorn-iters", type=int, default=30)
    parser.add_argument("--pcgs-monitor-every", type=int, default=500)
    parser.add_argument("--t-warm", type=int, default=10000)
    parser.add_argument("--htad-sw-tol", type=float, default=0.05)
    parser.add_argument("--htad-stop-tol", type=float, default=0.075)
    parser.add_argument("--htad-stop-burnin", type=int, default=10000)
    parser.add_argument("--standardize", action="store_true", default=False)
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", type=str, default="ffhq_data")
    parser.add_argument("--models-dir", type=str, default="ffhq_models")
    parser.add_argument("--inception-dir", type=str, default="inception_weights")
    parser.add_argument("--results-dir", type=str, default="results_ffhq")
    parser.add_argument("--plots-dir", type=str, default="plots_ffhq")
    args = parser.parse_args()
    train_ffhq(args)


if __name__ == "__main__":
    main()
