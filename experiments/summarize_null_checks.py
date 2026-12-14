#!/usr/bin/env python3
"""Aggregate outputs/<exp>/null_floor_checks.md across experiments into one compact summary."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize null_floor_checks.md across experiments into a single terminal & Markdown table."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["B", "C", "D", "E"],
        help="Experiments to aggregate (default: B C D E).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output Markdown path (default: <output-dir>/null_floor_summary.md).",
    )
    return parser.parse_args()


def _extract_first(pattern: str, text: str, default: str = "N/A") -> str:
    m = re.search(pattern, text)
    return m.group(1).strip() if m else default


def _parse_mean(cell: str) -> float | None:
    m = re.search(r"([0-9]+\.[0-9]+)", cell)
    return float(m.group(1)) if m else None


def parse_report(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    cal_floor = _extract_first(r"Calibration 2-sample i\.i\.d\. floor\*\*:\s*`([^`]+)`", text)
    heldout_kl = _extract_first(r"`mode_kl = ([^`]+)`", text)
    heldout_sat = _extract_first(r"`satellite_mass = ([^`]+)`", text, default="—")
    mc_ref = _extract_first(r"`W2\(fresh i\.i\.d\., heldout_data\)`:\s*\*\*([^*]+)\*\*", text)
    oracle = _extract_first(r"`W2\(stratified oracle, heldout_data\)`:\s*\*\*([^*]+)\*\*", text)
    alt_iid = _extract_first(r"Fresh i\.i\.d\. baseline across[^:]+:\s*\*\*([^*]+)\*\*", text)

    methods: list[dict[str, str]] = []
    for line in text.splitlines():
        if line.startswith("| `"):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if len(parts) >= 5:
                methods.append(
                    {
                        "method": parts[0].strip("`"),
                        "seeds": parts[1],
                        "orig": parts[2],
                        "resamp": parts[3],
                        "alt": parts[4],
                    }
                )

    return {
        "cal_floor": cal_floor,
        "heldout_kl": heldout_kl,
        "heldout_sat": heldout_sat,
        "mc_ref": mc_ref,
        "oracle": oracle,
        "alt_iid": alt_iid,
        "methods": methods,
    }


def _print_table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _fmt(row: list[str]) -> str:
        return " | ".join(
            [row[0].ljust(widths[0])]
            + [row[i].rjust(widths[i]) for i in range(1, len(row))]
        )

    sep = "-+-".join("-" * w for w in widths)
    out = [f"\n{title}", "=" * len(sep), _fmt(headers), sep]
    for row in rows:
        out.append(_fmt(row))
    out.append("=" * len(sep))
    return "\n".join(out)


def main() -> None:
    args = parse_args()
    found: list[tuple[str, dict[str, object]]] = []
    for exp in args.exps:
        p = args.output_dir / exp / "null_floor_checks.md"
        if p.exists():
            found.append((exp, parse_report(p)))
        else:
            print(f"[Skip] Not found: {p}")

    if not found:
        raise FileNotFoundError("No null_floor_checks.md files found.")

    # Table 1: Reference levels per experiment (Checks 1 & 2)
    ref_headers = [
        "Exp",
        "Calib 2-Sample",
        "Heldout KL",
        "Heldout Sat",
        "Check 1: MC i.i.d. vs Heldout",
        "Check 2: Stratified Oracle",
        "Alt Heldout i.i.d.",
    ]
    ref_rows: list[list[str]] = []
    for exp, d in found:
        ref_rows.append(
            [
                exp,
                str(d["cal_floor"]),
                str(d["heldout_kl"]),
                str(d["heldout_sat"]),
                str(d["mc_ref"]),
                str(d["oracle"]),
                str(d["alt_iid"]),
            ]
        )

    # Table 2: Method-level Checks 3 & 4
    m_headers = [
        "Exp / Method",
        "Seeds",
        "Orig W2 (12345)",
        "Check 3: Resamp",
        "Δ (C3 - Orig)",
        "Check 4: Fresh Heldouts",
        "vs. Oracle",
    ]
    m_rows: list[list[str]] = []
    for exp, d in found:
        oracle_mean = _parse_mean(str(d["oracle"]))
        for m in d["methods"]:  # type: ignore[union-attr]
            orig_val = _parse_mean(m["orig"])
            resamp_val = _parse_mean(m["resamp"])
            delta_str = (
                f"{resamp_val - orig_val:+.4f}"
                if (orig_val is not None and resamp_val is not None)
                else "N/A"
            )
            vs_oracle = (
                f"{orig_val - oracle_mean:+.4f}"
                if (orig_val is not None and oracle_mean is not None)
                else "N/A"
            )
            m_rows.append(
                [
                    f"{exp}: {m['method']}",
                    m["seeds"],
                    m["orig"],
                    m["resamp"],
                    delta_str,
                    m["alt"],
                    vs_oracle,
                ]
            )

    t1 = _print_table("Null-Floor Reference Levels (Checks 1 & 2)", ref_headers, ref_rows)
    t2 = _print_table("Generator Stratification & Heldout Checks (Checks 3 & 4)", m_headers, m_rows)
    print(t1)
    print(t2)

    # Save Markdown summary
    md_lines = ["# Null-Floor Diagnostic Summary", ""]
    md_lines.append("## Reference Levels (Checks 1 & 2)")
    md_lines.append("| " + " | ".join(ref_headers) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(ref_headers)) + " |")
    for r in ref_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_lines.append("")
    md_lines.append("## Method-Level Checks (Checks 3 & 4)")
    md_lines.append("| " + " | ".join(m_headers) + " |")
    md_lines.append("| " + " | ".join(["---"] * len(m_headers)) + " |")
    for r in m_rows:
        md_lines.append("| " + " | ".join(r) + " |")
    md_lines.append("")

    out_path = args.out or (args.output_dir / "null_floor_summary.md")
    out_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nSaved combined summary to: {out_path}")


if __name__ == "__main__":
    main()
