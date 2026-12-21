#!/usr/bin/env python3
"""Aggregate and format real-data benchmark tables and cross-benchmark regret (Exp H, I, J, K, L, M).

Reads existing ``outputs/<EXP>/results_table.csv`` files produced by:
  - Exp H, I, J (64D MNIST PCA / Separated): ``experiments/eval_mnist_pca.py``
  - Exp K, L    (512D FFHQ-ALAE):            ``experiments/ffhq_alae/eval_ffhq_alae.py``
  - Exp M       (24D Alanine Dipeptide):     ``experiments/aldp/eval_aldp.py``

Prints cleanly aligned terminal tables matching ``experiments/build_results.py`` and saves
``outputs/all_real_results.md`` and ``outputs/real_regret_table.csv``.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.method_names import CORE_METHODS, short_name

DEFAULT_REAL_EXPS = ["H", "I", "J", "K", "L", "M"]
DEFAULT_METHODS = [*CORE_METHODS, "sinkhorn_eps1.0_30", "sinkhorn_eps0.25"]

EXP_LABELS = {
    "H": "64D MNIST PCA (Balanced)",
    "I": "64D MNIST PCA (Imbalanced 90/10)",
    "J": "64D MNIST Separated (Imbalanced 90/10)",
    "K": "512D FFHQ-ALAE (Balanced)",
    "L": "512D FFHQ-ALAE (Imbalanced 90/10)",
    "M": "24D Alanine Dipeptide (Boltzmann MD)",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build aligned real-data tables and cross-benchmark regret summary (Exp H-M)."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=list(DEFAULT_REAL_EXPS),
        choices=["H", "I", "J", "K", "L", "M"],
        help="Real-data experiments to include (default: H I J K L M).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
        help="Method keys to include.",
    )
    parser.add_argument(
        "--ffhq-metric",
        type=str,
        default="latent_bw2",
        choices=["latent_bw2", "image_fid"],
        help="Primary regret metric for FFHQ-ALAE Exp K & L (default: latent_bw2).",
    )
    parser.add_argument(
        "--aldp-metric",
        type=str,
        default="rama_tw2",
        choices=["rama_tw2", "bures_w2"],
        help="Primary regret metric for Alanine Dipeptide Exp M (default: rama_tw2).",
    )
    parser.add_argument(
        "--var-collapse-thresh",
        type=float,
        default=0.70,
        help="Flag variance collapse when full-dim Var Ratio < threshold (default: 0.70).",
    )
    parser.add_argument(
        "--no-collapse-mask",
        action="store_true",
        help="Show numeric regret values even for variance-collapsed runs instead of 'collapse'.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Only print the cross-benchmark summary tables (skip per-experiment tables).",
    )
    return parser.parse_args()


def _parse_float(raw: str | None) -> float:
    if raw is None or raw in ("", "None", "nan", "NaN"):
        return math.nan
    try:
        return float(raw)
    except ValueError:
        return math.nan


def _fmt_ms(m: float, s: float, fmt: str = ".4f") -> str:
    if not math.isfinite(m):
        return "—"
    if not math.isfinite(s):
        return f"{m:{fmt}}"
    return f"{m:{fmt}} ± {s:{fmt}}"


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


def _md_table(title: str, info_lines: list[str], headers: list[str], rows: list[list[str]]) -> str:
    lines = [f"## {title}", ""]
    for info in info_lines:
        lines.append(f"- {info}")
    if info_lines:
        lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def _load_exp_csv(exp_dir: Path) -> list[dict[str, Any]]:
    csv_path = exp_dir / "results_table.csv"
    if not csv_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            rec: dict[str, Any] = {
                "method": raw["method"],
                "short_name": raw.get("short_name") or short_name(raw["method"]),
                "n_seeds": int(float(raw.get("n_seeds", 0))),
            }
            for k, v in raw.items():
                if k in ("method", "short_name", "n_seeds"):
                    continue
                rec[k] = _parse_float(v)
            rows.append(rec)
    return rows


def _load_ref_lines(exp_dir: Path) -> list[str]:
    md_path = exp_dir / "results_table.md"
    if not md_path.exists():
        return []
    refs: list[str] = []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("- "):
            refs.append(s[2:].strip())
    return refs


def _primary_metric_keys(exp: str, args: argparse.Namespace) -> tuple[str, str, str]:
    """Return ``(mean_col, std_col, display_label)`` for experiment ``exp``."""
    if exp in ("H", "I", "J"):
        return "pca_fid_mean", "pca_fid_std", "64D Bures-W2"
    if exp in ("K", "L"):
        if args.ffhq_metric == "image_fid":
            return "image_fid_mean", "image_fid_std", "Image FID"
        return "latent_bw2_mean", "latent_bw2_std", "512D Bures-W2"
    if exp == "M":
        if args.aldp_metric == "bures_w2":
            return "bures_w2_mean", "bures_w2_std", "24D Bures-W2"
        return "rama_tw2_mean", "rama_tw2_std", "Rama Torus-W2"
    raise ValueError(f"Unsupported real-data experiment: {exp}")


def _is_collapsed(rec: dict[str, Any], best_val: float, primary_val: float, thresh: float) -> bool:
    vr = float(rec.get("var_ratio_mean", math.nan))
    if math.isfinite(vr) and vr < thresh:
        return True
    if math.isfinite(best_val) and math.isfinite(primary_val) and primary_val > 3.0 * best_val:
        return True
    return False


def _format_single_exp_table(
    exp: str,
    records: list[dict[str, Any]],
    ref_lines: list[str],
    args: argparse.Namespace,
) -> tuple[str, str]:
    m_col, _, _ = _primary_metric_keys(exp, args)
    recs = sorted(records, key=lambda r: (not math.isfinite(r.get(m_col, math.nan)), r.get(m_col, math.inf)))

    plain_rows: list[list[str]] = []
    md_rows: list[list[str]] = []

    if exp in ("H", "I", "J"):
        has_min = any(math.isfinite(r.get("min_mass_mean", math.nan)) for r in recs)
        headers = ["Method", "Seeds", "64D Bures-W2", "SWD-4096", "64D Var Ratio", "Class KL"]
        if has_min:
            headers.extend(["|Min - 0.10|", "Min Mass"])
        headers.append("Time (s)")
        for r in recs:
            cells = [
                str(r["n_seeds"]),
                _fmt_ms(r.get("pca_fid_mean", math.nan), r.get("pca_fid_std", math.nan)),
                _fmt_ms(r.get("swd_mean", math.nan), r.get("swd_std", math.nan)),
                _fmt_ms(r.get("var_ratio_mean", math.nan), r.get("var_ratio_std", math.nan), ".3f"),
                _fmt_ms(r.get("class_kl_mean", math.nan), r.get("class_kl_std", math.nan)),
            ]
            if has_min:
                cells.append(_fmt_ms(r.get("min_err_mean", math.nan), r.get("min_err_std", math.nan)))
                cells.append(_fmt_ms(r.get("min_mass_mean", math.nan), r.get("min_mass_std", math.nan)))
            cells.append(_fmt_ms(r.get("wall_clock_mean", math.nan), r.get("wall_clock_std", math.nan), ".1f"))
            plain_rows.append([r["short_name"], *cells])
            md_rows.append([f"`{r['short_name']}`", *cells])
    elif exp in ("K", "L"):
        has_min = any(math.isfinite(r.get("min_mass_mean", math.nan)) for r in recs)
        has_fid = any(math.isfinite(r.get("image_fid_mean", math.nan)) for r in recs)
        headers = ["Method", "Seeds", "Latent Bures-W2", "SWD-4096", "512D Var Ratio", "Precision", "Coverage", "Class KL"]
        if has_min:
            headers.extend(["|Min - 0.10|", "Min Mass"])
        if has_fid:
            headers.append("Image FID")
        headers.append("Time (s)")
        for r in recs:
            cells = [
                str(r["n_seeds"]),
                _fmt_ms(r.get("latent_bw2_mean", math.nan), r.get("latent_bw2_std", math.nan)),
                _fmt_ms(r.get("swd_mean", math.nan), r.get("swd_std", math.nan)),
                _fmt_ms(r.get("var_ratio_mean", math.nan), r.get("var_ratio_std", math.nan), ".3f"),
                _fmt_ms(r.get("precision_mean", math.nan), r.get("precision_std", math.nan), ".3f"),
                _fmt_ms(r.get("coverage_mean", math.nan), r.get("coverage_std", math.nan), ".3f"),
                _fmt_ms(r.get("class_kl_mean", math.nan), r.get("class_kl_std", math.nan)),
            ]
            if has_min:
                cells.append(_fmt_ms(r.get("min_err_mean", math.nan), r.get("min_err_std", math.nan)))
                cells.append(_fmt_ms(r.get("min_mass_mean", math.nan), r.get("min_mass_std", math.nan)))
            if has_fid:
                cells.append(_fmt_ms(r.get("image_fid_mean", math.nan), r.get("image_fid_std", math.nan), ".2f"))
            cells.append(_fmt_ms(r.get("wall_clock_mean", math.nan), r.get("wall_clock_std", math.nan), ".1f"))
            plain_rows.append([r["short_name"], *cells])
            md_rows.append([f"`{r['short_name']}`", *cells])
    else:  # M
        headers = [
            "Method",
            "Seeds",
            "Rama Torus-W2",
            "Rama JSD",
            "24D Bures-W2",
            "SWD-4096",
            "24D Var Ratio",
            "Basin KL",
            "Rare P(φ>0)",
            "Bond MAE (A)",
            "Time (s)",
        ]
        for r in recs:
            cells = [
                str(r["n_seeds"]),
                _fmt_ms(r.get("rama_tw2_mean", math.nan), r.get("rama_tw2_std", math.nan)),
                _fmt_ms(r.get("rama_jsd_mean", math.nan), r.get("rama_jsd_std", math.nan)),
                _fmt_ms(r.get("bures_w2_mean", math.nan), r.get("bures_w2_std", math.nan)),
                _fmt_ms(r.get("swd_mean", math.nan), r.get("swd_std", math.nan)),
                _fmt_ms(r.get("var_ratio_mean", math.nan), r.get("var_ratio_std", math.nan), ".3f"),
                _fmt_ms(r.get("basin_kl_mean", math.nan), r.get("basin_kl_std", math.nan)),
                _fmt_ms(r.get("rare_mass_mean", math.nan), r.get("rare_mass_std", math.nan)),
                _fmt_ms(r.get("bond_mae_mean", math.nan), r.get("bond_mae_std", math.nan)),
                _fmt_ms(r.get("wall_clock_mean", math.nan), r.get("wall_clock_std", math.nan), ".1f"),
            ]
            plain_rows.append([r["short_name"], *cells])
            md_rows.append([f"`{r['short_name']}`", *cells])

    title = f"Experiment {exp} — {EXP_LABELS[exp]}"
    return (
        _render_aligned_table(title, ref_lines, headers, plain_rows),
        _md_table(title, ref_lines, headers, md_rows),
    )


def main() -> None:
    args = parse_args()

    loaded_exps: list[str] = []
    by_exp: dict[str, dict[str, dict[str, Any]]] = {}
    ref_by_exp: dict[str, list[str]] = {}
    md_sections: list[str] = ["# Consolidated Real-Data Experiment Results", ""]

    method_set = set(args.methods)
    for exp in args.exps:
        exp_dir = args.output_dir / exp
        recs = [r for r in _load_exp_csv(exp_dir) if r["method"] in method_set]
        if not recs:
            print(f"[Skip] No results_table.csv found for Exp {exp} in {exp_dir}", flush=True)
            continue
        loaded_exps.append(exp)
        by_exp[exp] = {r["method"]: r for r in recs}
        ref_by_exp[exp] = _load_ref_lines(exp_dir)

    if not loaded_exps:
        raise RuntimeError(f"No real-data results_table.csv files found in {args.output_dir}")

    # 1. Determine per-experiment best non-collapsed value and collapse flags.
    best_val: dict[str, float] = {}
    metric_label: dict[str, str] = {}
    for exp in loaded_exps:
        m_col, _, label = _primary_metric_keys(exp, args)
        metric_label[exp] = label
        valid_vals = [
            float(r[m_col])
            for r in by_exp[exp].values()
            if math.isfinite(r.get(m_col, math.nan))
            and (
                not math.isfinite(r.get("var_ratio_mean", math.nan))
                or float(r["var_ratio_mean"]) >= args.var_collapse_thresh
            )
        ]
        if not valid_vals:
            valid_vals = [float(r[m_col]) for r in by_exp[exp].values() if math.isfinite(r.get(m_col, math.nan))]
        best_val[exp] = min(valid_vals) if valid_vals else math.nan

    # 2. Build cross-benchmark real-data regret table (and primary metric overview table).
    all_methods_present = [
        m for m in args.methods if any(m in by_exp[e] for e in loaded_exps)
    ]

    regret_rows: list[dict[str, Any]] = []
    overview_rows: list[dict[str, Any]] = []

    for method in all_methods_present:
        sname = short_name(method)
        per_exp_reg: dict[str, str] = {}
        per_exp_raw: dict[str, str] = {}
        raw_regs: list[float] = []
        rel_regs: list[float] = []
        n_present = 0
        n_collapsed = 0

        for exp in loaded_exps:
            rec = by_exp[exp].get(method)
            if rec is None:
                per_exp_reg[exp] = "—"
                per_exp_raw[exp] = "—"
                continue
            m_col, s_col, _ = _primary_metric_keys(exp, args)
            val = float(rec.get(m_col, math.nan))
            sd = float(rec.get(s_col, math.nan))
            if not math.isfinite(val):
                per_exp_reg[exp] = "—"
                per_exp_raw[exp] = "—"
                continue

            n_present += 1
            col = _is_collapsed(rec, best_val[exp], val, args.var_collapse_thresh)
            if col:
                n_collapsed += 1

            reg = val - best_val[exp]
            rel = reg / max(best_val[exp], 1e-12)
            raw_regs.append(reg)
            rel_regs.append(rel)

            fmt = ".2f" if (exp in ("K", "L") and args.ffhq_metric == "image_fid") else ".4f"
            per_exp_raw[exp] = _fmt_ms(val, sd, fmt)
            if col and not args.no_collapse_mask:
                per_exp_reg[exp] = "collapse"
            else:
                per_exp_reg[exp] = f"{reg:{fmt}}"

        complete = n_present == len(loaded_exps)
        collapsed_any = n_collapsed > 0
        mean_rel_pct = (
            float("inf")
            if (collapsed_any and not args.no_collapse_mask)
            else (100.0 * statistics.fmean(rel_regs) if rel_regs else float("inf"))
        )
        total_reg = (
            float("inf")
            if (collapsed_any and not args.no_collapse_mask)
            else (sum(raw_regs) if raw_regs else float("inf"))
        )

        # Also pull FFHQ Image FID columns if K/L present.
        fid_k = (
            _fmt_ms(
                by_exp["K"][method].get("image_fid_mean", math.nan),
                by_exp["K"][method].get("image_fid_std", math.nan),
                ".2f",
            )
            if ("K" in by_exp and method in by_exp["K"])
            else "—"
        )
        fid_l = (
            _fmt_ms(
                by_exp["L"][method].get("image_fid_mean", math.nan),
                by_exp["L"][method].get("image_fid_std", math.nan),
                ".2f",
            )
            if ("L" in by_exp and method in by_exp["L"])
            else "—"
        )

        regret_rows.append(
            {
                "method": method,
                "short_name": sname,
                "complete": complete,
                "n_present": n_present,
                "n_collapsed": n_collapsed,
                "collapsed_any": collapsed_any,
                "per_exp": per_exp_reg,
                "total_regret": total_reg,
                "mean_rel_pct": mean_rel_pct,
            }
        )
        overview_rows.append(
            {
                "method": method,
                "short_name": sname,
                "complete": complete,
                "collapsed_any": collapsed_any,
                "mean_rel_pct": mean_rel_pct,
                "per_exp": per_exp_raw,
                "fid_k": fid_k,
                "fid_l": fid_l,
            }
        )

    # Sort: full-coverage non-collapsed first (by Mean Rel. Regret), then partial, then collapsed.
    regret_rows.sort(
        key=lambda r: (
            r["collapsed_any"] and not args.no_collapse_mask,
            not r["complete"],
            r["mean_rel_pct"],
            r["total_regret"],
        )
    )
    order_map = {r["method"]: i for i, r in enumerate(regret_rows)}
    overview_rows.sort(key=lambda r: order_map[r["method"]])

    # Render Table 1: Cross-Benchmark Real-Data Regret Summary.
    reg_headers = [
        "Method",
        *[f"Exp {e}" for e in loaded_exps],
        "Total Regret",
        "Mean Rel. Regret",
        "Collapses",
    ]
    reg_plain: list[list[str]] = []
    reg_md: list[list[str]] = []
    csv_records: list[dict[str, Any]] = []
    for r in regret_rows:
        if r["collapsed_any"] and not args.no_collapse_mask:
            tot_s = "collapse"
            rel_s = "collapse"
        elif not r["complete"]:
            tot_s = f"{r['total_regret']:.4f}*"
            rel_s = f"{r['mean_rel_pct']:.1f}%*"
        else:
            tot_s = f"{r['total_regret']:.4f}"
            rel_s = f"{r['mean_rel_pct']:.1f}%"
        col_s = f"{r['n_collapsed']}/{r['n_present']}"
        cells = [r["per_exp"][e] for e in loaded_exps] + [tot_s, rel_s, col_s]
        reg_plain.append([r["short_name"], *cells])
        reg_md.append([f"`{r['short_name']}`", *cells])

        rec_out: dict[str, Any] = {"method": r["method"], "short_name": r["short_name"]}
        for e in loaded_exps:
            rec_out[f"exp_{e}_regret"] = r["per_exp"][e]
        rec_out["total_regret"] = tot_s
        rec_out["mean_rel_regret"] = rel_s
        rec_out["collapses"] = col_s
        csv_records.append(rec_out)

    metric_desc = ", ".join(f"{e}={metric_label[e]}" for e in loaded_exps)
    reg_title = "Real-Data Cross-Benchmark Regret Summary (M - M_best; sorted by Mean Rel. Regret)"
    reg_info = [
        f"Metrics          : {metric_desc}",
        f"Collapse rule    : full-dim Var Ratio < {args.var_collapse_thresh:.2f} or M > 3.0 * M_best (* = partial exp coverage)",
    ]
    print(_render_aligned_table(reg_title, reg_info, reg_headers, reg_plain), flush=True)
    md_sections.append(_md_table(reg_title, reg_info, reg_headers, reg_md))

    # Render Table 2: Primary Metric Overview across all Real-Data Benchmarks.
    ov_headers = ["Method", *[f"Exp {e} ({metric_label[e]})" for e in loaded_exps]]
    add_fid_cols = ("K" in by_exp or "L" in by_exp) and args.ffhq_metric != "image_fid"
    if add_fid_cols:
        if "K" in by_exp:
            ov_headers.append("Exp K (FID)")
        if "L" in by_exp:
            ov_headers.append("Exp L (FID)")

    ov_plain: list[list[str]] = []
    ov_md: list[list[str]] = []
    for r in overview_rows:
        cells = [r["per_exp"][e] for e in loaded_exps]
        if add_fid_cols:
            if "K" in by_exp:
                cells.append(r["fid_k"])
            if "L" in by_exp:
                cells.append(r["fid_l"])
        ov_plain.append([r["short_name"], *cells])
        ov_md.append([f"`{r['short_name']}`", *cells])

    ov_title = "Real-Data Primary Metrics Overview (Mean ± Std across seeds)"
    print(_render_aligned_table(ov_title, [], ov_headers, ov_plain), flush=True)
    md_sections.append(_md_table(ov_title, [], ov_headers, ov_md))

    # Render per-experiment tables unless --summary-only.
    for exp in loaded_exps:
        recs = list(by_exp[exp].values())
        term_tbl, md_tbl = _format_single_exp_table(exp, recs, ref_by_exp[exp], args)
        if not args.summary_only:
            print(term_tbl, flush=True)
        md_sections.append(md_tbl)

    # Save outputs.
    out_md = args.output_dir / "all_real_results.md"
    out_csv = args.output_dir / "real_regret_table.csv"
    out_md.write_text("\n".join(md_sections), encoding="utf-8")
    if csv_records:
        with out_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_records[0].keys()))
            writer.writeheader()
            writer.writerows(csv_records)
    print(f"\nSaved: {out_md} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
