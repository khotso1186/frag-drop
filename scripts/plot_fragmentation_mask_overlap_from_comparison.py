#!/usr/bin/env python3
"""
plot_fragmentation_mask_overlap_from_comparison.py
==================================================

Backup validation figure for the FRAG-DROP fragmentation-transfer hypothesis.

This script works directly from a per-language comparison CSV such as
`per_language_comparison.csv`, where each row contains a language, its
fragmentation rate, and its empirically best dropped-layer mask.

It does NOT replace the stronger all-pairs cross-language transfer experiment.
Instead, it tests the mechanism requested by the reviewer:

    Do languages with similar fragmentation rates choose similar optimal masks?

Input columns expected by default:
    source_lang
    fragmentation_rate
    best_mask

Optional columns:
    global_mask
    morphdrop_mask
    best_chrf
    global_chrf
    morphdrop_chrf

Outputs:
    fragmentation_mask_overlap_validation.pdf
    fragmentation_mask_overlap_validation.png
    mask_overlap_language_pairs.tsv
    mask_overlap_rule_detail.tsv
    mask_overlap_rule_summary.tsv
    mask_overlap_correlation_summary.tsv
    mask_assignment_by_fragmentation.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from scipy import stats as sp


CB = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "grey":   "#888888",
    "dark":   "#222222",
    "sky":    "#56B4E9",
}


def set_style(args: argparse.Namespace) -> None:
    matplotlib.rcParams.update({
        "font.family": args.font_family,
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": args.font_size,
        "axes.labelsize": args.label_size,
        "xtick.labelsize": args.tick_size,
        "ytick.labelsize": args.tick_size,
        "legend.fontsize": args.legend_size,
        "figure.dpi": 150,
        "savefig.dpi": args.dpi,
        "savefig.bbox": "tight",
        "savefig.pad_inches": args.bbox_pad,
        "axes.linewidth": 0.8,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def parse_mask(x: Any) -> Optional[frozenset[int]]:
    if x is None:
        return None
    if isinstance(x, float) and np.isnan(x):
        return None
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none"} or s in {"∅", "{}", "\\varnothing"}:
        return None
    nums = re.findall(r"\d+", s)
    if not nums:
        return None
    return frozenset(int(n) for n in nums)


def mask_label(mask: Optional[frozenset[int]]) -> str:
    if not mask:
        return "{}"
    return "{" + ",".join(str(x) for x in sorted(mask)) + "}"


def jaccard(a: Optional[frozenset[int]], b: Optional[frozenset[int]]) -> float:
    if a is None or b is None:
        return float("nan")
    union = a | b
    if not union:
        return float("nan")
    return len(a & b) / len(union)


def overlap_count(a: Optional[frozenset[int]], b: Optional[frozenset[int]]) -> float:
    if a is None or b is None:
        return float("nan")
    return float(len(a & b))


def script_from_lang(lang: str) -> str:
    parts = str(lang).split("_")
    return parts[-1] if len(parts) >= 2 else ""


def safe_spearman(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan"), int(len(x))
    rho, p = sp.spearmanr(x, y)
    return float(rho), float(p), int(len(x))


def safe_pearson(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan"), int(len(x))
    r, p = sp.pearsonr(x, y)
    return float(r), float(p), int(len(x))


def bootstrap_ci(values: Sequence[float], n_boot: int = 5000, seed: int = 13) -> Tuple[float, float]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(vals), len(vals))
        means.append(float(np.mean(vals[idx])))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def p_to_text(p: float) -> str:
    if not np.isfinite(p):
        return "p=n/a"
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def load_language_bank(args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(args.input_csv)
    required = [args.lang_col, args.frag_col, args.mask_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing}. Available columns: {list(df.columns)}")

    bank = pd.DataFrame({
        "lang": df[args.lang_col].astype(str).str.strip(),
        "frag": pd.to_numeric(df[args.frag_col], errors="coerce"),
        "best_mask_raw": df[args.mask_col],
    })
    bank["mask"] = bank["best_mask_raw"].map(parse_mask)
    bank["mask_label"] = bank["mask"].map(mask_label)
    bank["script"] = bank["lang"].map(script_from_lang)

    if args.global_mask_col in df.columns:
        bank["global_mask_raw"] = df[args.global_mask_col]
        bank["global_mask"] = bank["global_mask_raw"].map(parse_mask)
    else:
        bank["global_mask_raw"] = np.nan
        bank["global_mask"] = None

    if args.score_col and args.score_col in df.columns:
        bank["best_score"] = pd.to_numeric(df[args.score_col], errors="coerce")
    else:
        bank["best_score"] = np.nan

    bank = bank.dropna(subset=["frag"])
    bank = bank[(bank["lang"] != "") & bank["mask"].notna()]
    bank = bank.drop_duplicates("lang", keep="first")
    bank = bank.sort_values("frag", ascending=True).reset_index(drop=True)

    if bank.shape[0] < 3:
        raise ValueError("Need at least three languages with valid fragmentation and best_mask values.")
    return bank


def build_pair_table(bank: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for i, a in bank.iterrows():
        for j, b in bank.iterrows():
            if i == j:
                continue
            jac = jaccard(a["mask"], b["mask"])
            rows.append({
                "eval_lang": a["lang"],
                "donor_lang": b["lang"],
                "eval_frag": float(a["frag"]),
                "donor_frag": float(b["frag"]),
                "eval_script": a["script"],
                "donor_script": b["script"],
                "eval_mask": mask_label(a["mask"]),
                "donor_mask": mask_label(b["mask"]),
                "frag_distance": abs(float(a["frag"]) - float(b["frag"])),
                "mask_jaccard": jac,
                "mask_overlap_count": overlap_count(a["mask"], b["mask"]),
                "mask_mismatch": 1.0 - jac if np.isfinite(jac) else float("nan"),
                "same_script": bool(a["script"] and a["script"] == b["script"]),
            })
    return pd.DataFrame(rows)


def modal_global_mask(bank: pd.DataFrame) -> Optional[frozenset[int]]:
    masks = [m for m in bank.get("global_mask", pd.Series(dtype=object)).tolist() if m is not None]
    if not masks:
        return None
    return max(set(masks), key=masks.count)


def rule_results(bank: pd.DataFrame, pairs: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    global_mask = modal_global_mask(bank)

    for _, a in bank.iterrows():
        eval_lang = a["lang"]
        eval_mask = a["mask"]
        cand = pairs[pairs["eval_lang"] == eval_lang].copy()
        if cand.empty:
            continue

        nearest_frag = cand.sort_values(["frag_distance", "donor_lang"]).iloc[0]
        rows.append({
            "eval_lang": eval_lang,
            "rule": "Nearest fragmentation",
            "donor_lang": nearest_frag["donor_lang"],
            "mask_jaccard": nearest_frag["mask_jaccard"],
            "mask_mismatch": nearest_frag["mask_mismatch"],
            "frag_distance": nearest_frag["frag_distance"],
        })

        same_script = cand[cand["same_script"]]
        if not same_script.empty:
            nearest_script = same_script.sort_values(["frag_distance", "donor_lang"]).iloc[0]
            rows.append({
                "eval_lang": eval_lang,
                "rule": "Nearest same-script",
                "donor_lang": nearest_script["donor_lang"],
                "mask_jaccard": nearest_script["mask_jaccard"],
                "mask_mismatch": nearest_script["mask_mismatch"],
                "frag_distance": nearest_script["frag_distance"],
            })

        rows.append({
            "eval_lang": eval_lang,
            "rule": "Random donor mean",
            "donor_lang": "<mean over donors>",
            "mask_jaccard": float(cand["mask_jaccard"].mean()),
            "mask_mismatch": float(cand["mask_mismatch"].mean()),
            "frag_distance": float(cand["frag_distance"].mean()),
        })

        if global_mask is not None:
            gj = jaccard(eval_mask, global_mask)
            rows.append({
                "eval_lang": eval_lang,
                "rule": "Global mask",
                "donor_lang": "<modal global mask>",
                "mask_jaccard": gj,
                "mask_mismatch": 1.0 - gj if np.isfinite(gj) else float("nan"),
                "frag_distance": float("nan"),
            })

    detail = pd.DataFrame(rows)
    summary_rows: List[Dict[str, Any]] = []
    order = ["Nearest fragmentation", "Nearest same-script", "Global mask", "Random donor mean"]
    for rule in order:
        sub = detail[detail["rule"] == rule]
        if sub.empty:
            continue
        lo_j, hi_j = bootstrap_ci(sub["mask_jaccard"].values)
        lo_m, hi_m = bootstrap_ci(sub["mask_mismatch"].values)
        summary_rows.append({
            "rule": rule,
            "n_eval_languages": int(sub["eval_lang"].nunique()),
            "mean_mask_jaccard": float(sub["mask_jaccard"].mean()),
            "ci95_jaccard_lo": lo_j,
            "ci95_jaccard_hi": hi_j,
            "mean_mask_mismatch": float(sub["mask_mismatch"].mean()),
            "ci95_mismatch_lo": lo_m,
            "ci95_mismatch_hi": hi_m,
        })
    return detail, pd.DataFrame(summary_rows)


def add_mask_bit_matrix(ax, bank: pd.DataFrame, args: argparse.Namespace) -> None:
    masks = bank["mask"].tolist()
    max_layer = max(max(m) for m in masks if m)
    min_layer = min(min(m) for m in masks if m)
    layers = list(range(min_layer, max_layer + 1))
    mat = np.zeros((len(bank), len(layers)), dtype=float)
    for i, m in enumerate(masks):
        for j, layer in enumerate(layers):
            if layer in m:
                mat[i, j] = 1.0
    im = ax.imshow(mat, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(layers)))
    ax.set_xticklabels([str(x) for x in layers])
    ylabels = [f"{r.lang} ({r.frag:.2f})" for r in bank.itertuples()]
    ax.set_yticks(range(len(bank)))
    ax.set_yticklabels(ylabels)
    ax.set_xlabel("Dropped decoder layer")
    ax.set_ylabel("Language sorted by fragmentation")
    ax.set_title("A. Empirically best masks vary with fragmentation")
    ax.set_xticks(np.arange(-0.5, len(layers), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(bank), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)


def add_pair_scatter(ax, pairs: pd.DataFrame) -> None:
    x = pairs["frag_distance"].to_numpy(dtype=float)
    y = pairs["mask_mismatch"].to_numpy(dtype=float)
    ax.scatter(x, y, s=22, alpha=0.65, edgecolors="white", linewidths=0.3, color=CB["blue"])
    if len(x) >= 4 and np.std(x) > 1e-12 and np.std(y) > 1e-12:
        m, b = np.polyfit(x, y, 1)
        xs = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 200)
        ax.plot(xs, m * xs + b, color=CB["red"], linestyle="--", linewidth=1.3)
    rho, p_s, n = safe_spearman(x, y)
    r, p_p, _ = safe_pearson(x, y)
    ax.text(
        0.03, 0.97,
        f"Spearman $\\rho$={rho:.2f}, {p_to_text(p_s)}\nPearson $r$={r:.2f}, n={n}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.set_xlabel("Fragmentation distance $|F_i-F_j|$")
    ax.set_ylabel("Mask mismatch $1-\mathrm{Jaccard}$")
    ax.set_title("B. Fragmentation distance vs. optimal-mask mismatch")


def add_rule_bars(ax, summary: pd.DataFrame) -> None:
    if summary.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "Rule summary unavailable", ha="center", va="center")
        return
    order = ["Nearest fragmentation", "Nearest same-script", "Global mask", "Random donor mean"]
    sub = summary.set_index("rule").reindex([r for r in order if r in set(summary["rule"])]).reset_index()
    y = sub["mean_mask_mismatch"].to_numpy(dtype=float)
    yerr_lo = y - sub["ci95_mismatch_lo"].to_numpy(dtype=float)
    yerr_hi = sub["ci95_mismatch_hi"].to_numpy(dtype=float) - y
    yerr = np.vstack([np.maximum(0, yerr_lo), np.maximum(0, yerr_hi)])
    labels = [
        "Nearest\nfragmentation",
        "Nearest\nsame-script",
        "Global\nmask",
        "Random\ndonor mean",
    ][:len(sub)]
    ax.bar(np.arange(len(sub)), y, yerr=yerr, capsize=3, color=CB["green"], alpha=0.82, edgecolor="black", linewidth=0.4)
    ax.set_xticks(np.arange(len(sub)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean mask mismatch")
    ax.set_title("C. Mask-selection proxy controls")
    ax.axhline(0, color=CB["grey"], linewidth=0.8, linestyle=":")


def add_heatmap(ax, pairs: pd.DataFrame, bank: pd.DataFrame) -> None:
    order = bank["lang"].tolist()
    mat = pairs.pivot_table(index="eval_lang", columns="donor_lang", values="mask_mismatch", aggfunc="mean")
    mat = mat.reindex(index=order, columns=order)
    arr = mat.to_numpy(dtype=float)
    im = ax.imshow(arr, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=90)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order)
    ax.set_xlabel("Donor language mask")
    ax.set_ylabel("Evaluation language")
    ax.set_title("D. Pairwise optimal-mask mismatch")
    for i in range(len(order)):
        ax.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="white", linewidth=0.8))
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Mask mismatch")


def make_figure(bank: pd.DataFrame, pairs: pd.DataFrame, summary: pd.DataFrame, args: argparse.Namespace) -> None:
    fig = plt.figure(figsize=(args.figure_width, args.figure_height))
    gs = GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.34)
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])
    add_heatmap(ax0, pairs, bank)
    add_pair_scatter(ax1, pairs)
    add_rule_bars(ax2, summary)
    fig.suptitle("Fragmentation and optimal decoder-mask similarity", fontsize=args.title_size, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    for ext in ("pdf", "png"):
        fig.savefig(args.output_dir / f"fragmentation_mask_overlap_validation.{ext}", dpi=args.dpi, bbox_inches="tight", pad_inches=args.bbox_pad)
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(args.matrix_width, args.matrix_height))
    add_mask_bit_matrix(ax, bank, args)
    fig2.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig2.savefig(args.output_dir / f"fragmentation_best_mask_assignment.{ext}", dpi=args.dpi, bbox_inches="tight", pad_inches=args.bbox_pad)
    plt.close(fig2)


def write_outputs(bank: pd.DataFrame, pairs: pd.DataFrame, detail: pd.DataFrame, summary: pd.DataFrame, args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)

    out_bank = bank.copy()
    out_bank["mask"] = out_bank["mask"].map(mask_label)
    if "global_mask" in out_bank.columns:
        out_bank["global_mask"] = out_bank["global_mask"].map(mask_label)
    out_bank.to_csv(args.output_dir / "mask_assignment_by_fragmentation.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)

    pairs.to_csv(args.output_dir / "mask_overlap_language_pairs.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)
    detail.to_csv(args.output_dir / "mask_overlap_rule_detail.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)
    summary.to_csv(args.output_dir / "mask_overlap_rule_summary.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)

    rho_m, p_m, n_m = safe_spearman(pairs["frag_distance"], pairs["mask_mismatch"])
    rho_j, p_j, n_j = safe_spearman(pairs["frag_distance"], pairs["mask_jaccard"])
    r_m, rp_m, _ = safe_pearson(pairs["frag_distance"], pairs["mask_mismatch"])
    corr = pd.DataFrame([
        {
            "x": "fragmentation_distance",
            "y": "mask_mismatch_1_minus_jaccard",
            "spearman_rho": rho_m,
            "spearman_p": p_m,
            "pearson_r": r_m,
            "pearson_p": rp_m,
            "n_pairs": n_m,
        },
        {
            "x": "fragmentation_distance",
            "y": "mask_jaccard_overlap",
            "spearman_rho": rho_j,
            "spearman_p": p_j,
            "pearson_r": safe_pearson(pairs["frag_distance"], pairs["mask_jaccard"])[0],
            "pearson_p": safe_pearson(pairs["frag_distance"], pairs["mask_jaccard"])[1],
            "n_pairs": n_j,
        },
    ])
    corr.to_csv(args.output_dir / "mask_overlap_correlation_summary.tsv", sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a fragmentation-vs-optimal-mask-overlap validation figure from per_language_comparison.csv."
    )
    p.add_argument("--input_csv", required=True, type=Path, help="Path to per_language_comparison.csv")
    p.add_argument("--output_dir", required=True, type=Path, help="Output directory")
    p.add_argument("--lang_col", default="source_lang")
    p.add_argument("--frag_col", default="fragmentation_rate")
    p.add_argument("--mask_col", default="best_mask")
    p.add_argument("--global_mask_col", default="global_mask")
    p.add_argument("--score_col", default="best_chrf")

    p.add_argument("--font_family", default="serif")
    p.add_argument("--font_size", type=float, default=8.5)
    p.add_argument("--label_size", type=float, default=8.5)
    p.add_argument("--tick_size", type=float, default=6.8)
    p.add_argument("--legend_size", type=float, default=7.0)
    p.add_argument("--title_size", type=float, default=11.0)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--bbox_pad", type=float, default=0.02)
    p.add_argument("--figure_width", type=float, default=10.4)
    p.add_argument("--figure_height", type=float, default=6.5)
    p.add_argument("--matrix_width", type=float, default=4.8)
    p.add_argument("--matrix_height", type=float, default=5.8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_style(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    bank = load_language_bank(args)
    pairs = build_pair_table(bank)
    detail, summary = rule_results(bank, pairs)

    write_outputs(bank, pairs, detail, summary, args)
    make_figure(bank, pairs, summary, args)

    print("[done] wrote:")
    print(f"  {args.output_dir / 'fragmentation_mask_overlap_validation.pdf'}")
    print(f"  {args.output_dir / 'fragmentation_mask_overlap_validation.png'}")
    print(f"  {args.output_dir / 'fragmentation_best_mask_assignment.pdf'}")
    print(f"  {args.output_dir / 'mask_overlap_language_pairs.tsv'}")
    print(f"  {args.output_dir / 'mask_overlap_rule_summary.tsv'}")
    print(f"  {args.output_dir / 'mask_overlap_correlation_summary.tsv'}")


if __name__ == "__main__":
    main()