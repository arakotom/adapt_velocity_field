#!/usr/bin/env python3
"""Summarize experiment results into a terminal table, Markdown table, and CSV (stdlib only)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

# Allow running directly via `python experiments/summarize_results.py` without PYTHONPATH=.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.method_names import CORE_METHODS, short_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate eval_log.csv, train_log.csv, and null_floor_checks across seeds."
    )
    parser.add_argument(
        "--exp",
        type=str,
        default="B",
        choices=["A", "B", "C", "D", "E", "F", "G", "H", "I"],
        help="Experiment name (default: B).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Root outputs directory (default: outputs).",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Path to calibration JSON (default: <output-dir>/calibration/<exp>.json).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Optional subset of method keys to include.",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Paper main-table view: curated 9 core methods, sorted by Gap to Oracle, allocation vs. shape columns.",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        default=None,
        choices=["gap_to_oracle", "multi_w2", "final_w2", "best_w2", "iters_to_floor", "mode_kl", "method"],
        help="Column to sort rows by (default: gap_to_oracle if --paper or multi-heldout available, else final_w2).",
    )
    parser.add_argument(
        "--out-prefix",
        type=Path,
        default=None,
        help="Output path prefix without extension (default: <output-dir>/<exp>/summary_table).",
    )
    parser.add_argument(
        "--include-running",
        action="store_true",
        help="Include in-progress runs that do not yet have checkpoint_final.pt.",
    )
    return parser.parse_args()


def _parse_float(raw: str | None) -> float:
    if raw is None or raw in ("", "None", "nan", "NaN"):
        return math.nan
    try:
        return float(raw)
    except ValueError:
        return math.nan


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _mean_std(vals: list[float]) -> tuple[float, float]:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite:
        return math.nan, math.nan
    mean = statistics.fmean(finite)
    std = statistics.stdev(finite) if len(finite) > 1 else 0.0
    return mean, std


def _fmt_ms(mean: float, std: float, fmt: str = ".4f") -> str:
    if not math.isfinite(mean):
        return "N/A"
    return f"{mean:{fmt}} ± {std:{fmt}}"


def _discover_runs(
    exp_dir: Path,
    requested_methods: list[str] | None,
    *,
    include_running: bool = False,
) -> tuple[dict[str, list[Path]], int]:
    if not exp_dir.exists():
        raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
    runs: dict[str, list[Path]] = {}
    skipped_running = 0
    for method_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        method = method_dir.name
        if requested_methods is not None and method not in requested_methods:
            continue
        all_seed_dirs = sorted(
            p
            for p in method_dir.iterdir()
            if p.is_dir() and p.name.startswith("seed") and (p / "eval_log.csv").exists()
        )
        if include_running:
            seed_dirs = all_seed_dirs
        else:
            seed_dirs = [p for p in all_seed_dirs if (p / "checkpoint_final.pt").exists()]
            skipped_running += len(all_seed_dirs) - len(seed_dirs)
        if seed_dirs:
            runs[method] = seed_dirs
    return runs, skipped_running


def _load_w2_floor(cal_path: Path) -> float:
    if not cal_path.exists():
        return math.nan
    with cal_path.open("r", encoding="utf-8") as fh:
        data: dict[str, Any] = json.load(fh)
    return _parse_float(str(data.get("w2_null_mean", "nan")))


def _fmt_band_dict(st: dict[str, float]) -> str:
    return f"{st['mean']:.4f} ± {st['std']:.4f}  [5-95%: {st['p5']:.4f}, {st['p95']:.4f}]"


def _load_null_checks(exp_dir: Path) -> dict[str, Any] | None:
    """Load check results from ``null_floor_checks.json`` (preferred) or ``.md`` fallback."""
    json_path = exp_dir / "null_floor_checks.json"
    if json_path.exists():
        data = json.loads(json_path.read_text(encoding="utf-8"))
        alt_by_method: dict[str, tuple[float, float]] = {}
        gap_by_method: dict[str, float] = {}
        for m, info in data.get("methods", {}).items():
            mw2 = info.get("multi_heldout_w2")
            if mw2 is not None:
                alt_by_method[m] = (float(mw2["mean"]), float(mw2["std"]))
            if "gap_to_oracle" in info and info["gap_to_oracle"] is not None:
                gap_by_method[m] = float(info["gap_to_oracle"])
        return {
            "mc_ref": _fmt_band_dict(data["mc_iid_ref"]),
            "oracle_fixed": _fmt_band_dict(data["stratified_oracle_fixed"]),
            "oracle_fixed_mean": float(data["stratified_oracle_fixed"]["mean"]),
            "oracle_multi": _fmt_band_dict(data["stratified_oracle_multi"]),
            "oracle_multi_mean": float(data["stratified_oracle_multi"]["mean"]),
            "alt_iid": _fmt_band_dict(data["alt_iid_ref"]),
            "alt_by_method": alt_by_method,
            "gap_by_method": gap_by_method,
        }

    md_path = exp_dir / "null_floor_checks.md"
    if not md_path.exists():
        return None
    text = md_path.read_text(encoding="utf-8")

    def _find(pattern: str) -> str | None:
        m = re.search(pattern, text)
        return m.group(1).strip() if m else None

    oracle_fixed_str = _find(r"`W2\(stratified oracle, heldout_data\)`:\s*\*\*([^*]+)\*\*")
    oracle_fixed_mean = math.nan
    if oracle_fixed_str:
        m_num = re.search(r"([0-9]+\.[0-9]+)", oracle_fixed_str)
        if m_num:
            oracle_fixed_mean = float(m_num.group(1))

    alt_by_method = {}
    gap_by_method = {}
    for line in text.splitlines():
        if line.startswith("| `"):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) >= 5:
                m_key = parts[0].strip("`")
                m_alt = re.search(r"([0-9]+\.[0-9]+)\s*±\s*([0-9]+\.[0-9]+)", parts[4])
                if m_alt:
                    alt_by_method[m_key] = (float(m_alt.group(1)), float(m_alt.group(2)))

    return {
        "mc_ref": _find(r"`W2\(fresh i\.i\.d\., heldout_data\)`:\s*\*\*([^*]+)\*\*"),
        "oracle_fixed": oracle_fixed_str,
        "oracle_fixed_mean": oracle_fixed_mean,
        "oracle_multi": None,
        "oracle_multi_mean": math.nan,
        "alt_iid": _find(r"Fresh i\.i\.d\. baseline across[^:]+:\s*\*\*([^*]+)\*\*"),
        "alt_by_method": alt_by_method,
        "gap_by_method": gap_by_method,
    }


def summarize_experiment(args: argparse.Namespace) -> None:
    exp_dir = args.output_dir / args.exp
    cal_path = args.calibration or (args.output_dir / "calibration" / f"{args.exp}.json")
    w2_floor = _load_w2_floor(cal_path)
    threshold = 1.5 * w2_floor if math.isfinite(w2_floor) else math.nan

    requested = args.methods
    if requested is None and args.paper:
        requested = list(CORE_METHODS)

    runs, skipped_running = _discover_runs(
        exp_dir, requested, include_running=args.include_running
    )
    if skipped_running:
        print(
            f"[Note] Skipped {skipped_running} still-running seed(s) without checkpoint_final.pt "
            "(pass --include-running to include them)."
        )
    if not runs:
        raise RuntimeError(f"No completed seed directories with eval_log.csv found in {exp_dir}")

    null_checks = _load_null_checks(exp_dir)
    alt_by_method: dict[str, tuple[float, float]] = (
        null_checks["alt_by_method"] if null_checks is not None else {}
    )
    gap_by_method: dict[str, float] = (
        null_checks["gap_by_method"] if null_checks is not None else {}
    )
    oracle_fixed_mean = (
        float(null_checks["oracle_fixed_mean"])
        if null_checks is not None and math.isfinite(null_checks["oracle_fixed_mean"])
        else math.nan
    )

    records: list[dict[str, Any]] = []
    has_satellite = False

    for method, seed_dirs in runs.items():
        final_w2s: list[float] = []
        best_w2s: list[float] = []
        iters_to_floor: list[float] = []
        mode_kls: list[float] = []
        within_3s: list[float] = []
        var_ratios: list[float] = []
        sat_masses: list[float] = []
        sat_abs_errs: list[float] = []
        wall_clocks: list[float] = []
        last_iters: list[int] = []

        for sdir in seed_dirs:
            eval_rows = _read_csv_rows(sdir / "eval_log.csv")
            if not eval_rows:
                continue

            w2_series = [(_parse_float(r.get("iteration")), _parse_float(r.get("w2"))) for r in eval_rows]
            finite_w2 = [(it, w) for it, w in w2_series if math.isfinite(w)]
            if finite_w2:
                best_w2s.append(min(w for _, w in finite_w2))
                if math.isfinite(threshold):
                    reached = [it for it, w in finite_w2 if w <= threshold]
                    if reached:
                        iters_to_floor.append(reached[0])

            last = eval_rows[-1]
            last_it = _parse_float(last.get("iteration"))
            if math.isfinite(last_it):
                last_iters.append(int(last_it))
            final_w2s.append(_parse_float(last.get("w2")))
            mode_kls.append(_parse_float(last.get("mode_kl")))
            within_3s.append(_parse_float(last.get("within_3sigma_frac")))
            var_ratios.append(_parse_float(last.get("variance_ratio")))
            sat = _parse_float(last.get("satellite_mass"))
            sat_masses.append(sat)
            if math.isfinite(sat):
                has_satellite = True
                sat_abs_errs.append(abs(sat - 0.30))

            train_csv = sdir / "train_log.csv"
            if train_csv.exists():
                train_rows = _read_csv_rows(train_csv)
                if train_rows:
                    wall_clocks.append(_parse_float(train_rows[-1].get("wall_clock_sec")))

        fw2_m, fw2_s = _mean_std(final_w2s)
        bw2_m, bw2_s = _mean_std(best_w2s)
        itf_m, itf_s = _mean_std(iters_to_floor)
        kl_m, kl_s = _mean_std(mode_kls)
        w3_m, w3_s = _mean_std(within_3s)
        vr_m, vr_s = _mean_std(var_ratios)
        sat_m, sat_s = _mean_std(sat_masses)
        sae_m, sae_s = _mean_std(sat_abs_errs)
        wc_m, wc_s = _mean_std(wall_clocks)

        mw2_m, mw2_s = alt_by_method.get(method, (math.nan, math.nan))
        if method in gap_by_method:
            gap_oracle = gap_by_method[method]
        elif math.isfinite(oracle_fixed_mean) and math.isfinite(fw2_m):
            gap_oracle = fw2_m - oracle_fixed_mean
        else:
            gap_oracle = math.nan

        records.append(
            {
                "method": method,
                "short_name": short_name(method),
                "n_seeds": len(final_w2s),
                "max_iter": max(last_iters) if last_iters else 0,
                "gap_to_oracle": gap_oracle,
                "multi_w2_mean": mw2_m,
                "multi_w2_std": mw2_s,
                "final_w2_mean": fw2_m,
                "final_w2_std": fw2_s,
                "best_w2_mean": bw2_m,
                "best_w2_std": bw2_s,
                "iters_to_floor_mean": itf_m,
                "iters_to_floor_std": itf_s,
                "n_reached_floor": len(iters_to_floor),
                "mode_kl_mean": kl_m,
                "mode_kl_std": kl_s,
                "satellite_mass_mean": sat_m,
                "satellite_mass_std": sat_s,
                "sat_abs_err_mean": sae_m,
                "sat_abs_err_std": sae_s,
                "within_3sigma_mean": w3_m,
                "within_3sigma_std": w3_s,
                "variance_ratio_mean": vr_m,
                "variance_ratio_std": vr_s,
                "wall_clock_sec_mean": wc_m,
                "wall_clock_sec_std": wc_s,
            }
        )

    has_multi_w2 = any(math.isfinite(r["multi_w2_mean"]) for r in records)
    has_gap = any(math.isfinite(r["gap_to_oracle"]) for r in records)

    sort_by = args.sort_by
    if sort_by is None:
        sort_by = "gap_to_oracle" if (args.paper and has_gap) else "final_w2"

    def _sort_key(rec: dict[str, Any]) -> Any:
        if sort_by == "method":
            return rec["short_name"]
        key_map = {
            "gap_to_oracle": "gap_to_oracle",
            "multi_w2": "multi_w2_mean",
            "final_w2": "final_w2_mean",
            "best_w2": "best_w2_mean",
            "iters_to_floor": "iters_to_floor_mean",
            "mode_kl": "mode_kl_mean",
        }
        val = rec[key_map[sort_by]]
        return val if math.isfinite(val) else float("inf")

    records.sort(key=_sort_key)

    default_name = "paper_table" if args.paper else "summary_table"
    out_prefix = args.out_prefix or (exp_dir / default_name)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")

    # Write CSV
    fieldnames = list(records[0].keys())
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Columns grouped: [Overall] | [Allocation] | [Shape] | [Runtime]
    headers = ["Method", "Seeds"]
    if has_gap:
        headers.append("Gap to Oracle")
    if has_multi_w2:
        headers.append("Multi-Heldout W2")
    if not args.paper or not has_multi_w2:
        headers.append("Final W2")
    headers.extend(["Best W2", "Iters to 1.5x Ref"])
    # Allocation group
    headers.append("Mode KL")
    if has_satellite:
        headers.extend(["|Sat - 0.30|", "Sat Mass"])
    # Shape group
    headers.extend(["Within 3σ", "Var Ratio"])
    # Runtime
    headers.append("Time (s)")

    lines: list[str] = []
    if math.isfinite(w2_floor):
        lines.append(
            f"# Experiment {args.exp} Summary (2-sample i.i.d. ref = {w2_floor:.4f}, 1.5x = {threshold:.4f})"
        )
    else:
        lines.append(f"# Experiment {args.exp} Summary")

    extra_info_lines: list[str] = []
    if null_checks is not None:
        if null_checks.get("mc_ref"):
            extra_info_lines.append(f"  MC i.i.d. ref (fixed heldout) : {null_checks['mc_ref']}")
        if null_checks.get("oracle_fixed"):
            extra_info_lines.append(f"  Stratified oracle (fixed)     : {null_checks['oracle_fixed']}")
        if null_checks.get("oracle_multi"):
            extra_info_lines.append(f"  Stratified oracle (multi-H)   : {null_checks['oracle_multi']}")
        if null_checks.get("alt_iid"):
            extra_info_lines.append(f"  Fresh heldouts i.i.d. ref     : {null_checks['alt_iid']}")
        if extra_info_lines:
            lines.append("")
            for info in extra_info_lines:
                lines.append(f"- {info.strip()}")

    lines.append("")
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    md_rows: list[list[str]] = []
    plain_rows: list[list[str]] = []

    for r in records:
        if math.isfinite(r["iters_to_floor_mean"]):
            it_str = f"{_fmt_ms(r['iters_to_floor_mean'], r['iters_to_floor_std'], '.0f')} ({r['n_reached_floor']}/{r['n_seeds']})"
        else:
            it_str = f"— (0/{r['n_seeds']})"

        base_cells: list[str] = [str(r["n_seeds"])]
        if has_gap:
            base_cells.append(
                f"{r['gap_to_oracle']:+.4f}" if math.isfinite(r["gap_to_oracle"]) else "—"
            )
        if has_multi_w2:
            base_cells.append(
                _fmt_ms(r["multi_w2_mean"], r["multi_w2_std"], ".4f")
                if math.isfinite(r["multi_w2_mean"])
                else "—"
            )
        if not args.paper or not has_multi_w2:
            base_cells.append(_fmt_ms(r["final_w2_mean"], r["final_w2_std"], ".4f"))
        base_cells.extend(
            [
                _fmt_ms(r["best_w2_mean"], r["best_w2_std"], ".4f"),
                it_str,
                _fmt_ms(r["mode_kl_mean"], r["mode_kl_std"], ".4f"),
            ]
        )
        if has_satellite:
            base_cells.append(_fmt_ms(r["sat_abs_err_mean"], r["sat_abs_err_std"], ".4f"))
            base_cells.append(_fmt_ms(r["satellite_mass_mean"], r["satellite_mass_std"], ".4f"))
        base_cells.extend(
            [
                _fmt_ms(r["within_3sigma_mean"], r["within_3sigma_std"], ".4f"),
                _fmt_ms(r["variance_ratio_mean"], r["variance_ratio_std"], ".4f"),
                _fmt_ms(r["wall_clock_sec_mean"], r["wall_clock_sec_std"], ".1f"),
            ]
        )

        label = r["short_name"]
        md_rows.append([f"`{label}`", *base_cells])
        plain_rows.append([label, *base_cells])

    for row in md_rows:
        lines.append("| " + " | ".join(row) + " |")

    md_text = "\n".join(lines) + "\n"
    md_path.write_text(md_text, encoding="utf-8")

    # Pretty aligned table for terminal display
    widths = [len(h) for h in headers]
    for row in plain_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt_term_row(row: list[str]) -> str:
        cells = [
            row[0].ljust(widths[0]),
            *[row[i].rjust(widths[i]) for i in range(1, len(row))],
        ]
        return " | ".join(cells)

    title = (
        f"Experiment {args.exp} Summary (2-sample i.i.d. ref = {w2_floor:.4f}, 1.5x = {threshold:.4f})"
        if math.isfinite(w2_floor)
        else f"Experiment {args.exp} Summary"
    )
    sep = "-+-".join("-" * w for w in widths)
    print(f"\n{title}")
    for info in extra_info_lines:
        print(info)
    print("=" * len(sep))
    print(_fmt_term_row(headers))
    print(sep)
    for row in plain_rows:
        print(_fmt_term_row(row))
    print("=" * len(sep))
    print(f"Saved Markdown table to: {md_path}")
    print(f"Saved CSV table to:      {csv_path}")


def main() -> None:
    args = parse_args()
    summarize_experiment(args)


if __name__ == "__main__":
    main()
