
#!/usr/bin/env python3
"""
Generate ACL-style MORPH-DROP motivation figures from per_language_comparison.csv.

Outputs
-------
1. acl_morphdrop_motivation.{pdf,png}
   - Panel A: BLEU retention by effective-fragmentation group.
   - Panel B: output-length inflation by effective-fragmentation group.

2. acl_mask_diversity.{pdf,png}
   - Stacked bars showing which empirically safest mask is selected across
     low/medium/high effective-fragmentation groups.

Example
-------
python plot_acl_morphdrop_story.py \
  --input_csv per_language_comparison.csv \
  --output_dir figures \
  --font_size 9 \
  --title_size 10 \
  --bar_width 0.34 \
  --hatches "xxx,///,..." \
  --bbox_pad 0.02
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate ACL-style MORPH-DROP motivation figures."
    )
    parser.add_argument("--input_csv", required=True, type=Path)
    parser.add_argument("--output_dir", default=Path("figures"), type=Path)

    # Data controls
    parser.add_argument(
        "--fragmentation_column",
        default="fragmentation_rate",
        help="Column containing effective fragmentation.",
    )
    parser.add_argument(
        "--groups",
        type=int,
        default=3,
        help="Number of equal-sized effective-fragmentation groups.",
    )
    parser.add_argument(
        "--group_labels",
        default="Low,Medium,High",
        help="Comma-separated labels. Must match --groups.",
    )
    parser.add_argument(
        "--global_prefix",
        default="global",
        help="Prefix used by global-mask metric columns.",
    )
    parser.add_argument(
        "--oracle_prefix",
        default="best",
        help="Prefix used by language-best/oracle metric columns.",
    )
    parser.add_argument(
        "--global_label",
        default="fixed Deepest Block ",
        help="Legend label for the global mask.",
    )
    parser.add_argument(
        "--oracle_label",
        default="Language-best oracle",
        help="Legend label for the language-specific oracle.",
    )

    # Figure controls
    parser.add_argument("--font_size", type=float, default=8.5)
    parser.add_argument("--tick_size", type=float, default=8.0)
    parser.add_argument("--label_size", type=float, default=9.0)
    parser.add_argument("--title_size", type=float, default=10.0)
    parser.add_argument("--suptitle_size", type=float, default=11.0)
    parser.add_argument("--legend_size", type=float, default=7.5)
    parser.add_argument("--annotation_size", type=float, default=7.5)
    parser.add_argument("--line_width", type=float, default=0.8)
    parser.add_argument("--grid_width", type=float, default=0.4)
    parser.add_argument("--bar_width", type=float, default=0.34)
    parser.add_argument(
        "--hatches",
        default="xxx,///",
        help="Comma-separated hatches for the two methods.",
    )
    parser.add_argument(
        "--group_hatches",
        default="xxx,///,...",
        help="Comma-separated hatches for fragmentation groups.",
    )
    parser.add_argument("--motivation_width", type=float, default=7.0)
    parser.add_argument("--motivation_height", type=float, default=3.0)
    parser.add_argument("--diversity_width", type=float, default=7.0)
    parser.add_argument("--diversity_height", type=float, default=3.0)
    parser.add_argument("--dpi", type=int, default=400)

    # White-space controls
    parser.add_argument("--left", type=float, default=0.08)
    parser.add_argument("--right", type=float, default=0.995)
    parser.add_argument("--bottom", type=float, default=0.18)
    parser.add_argument("--top", type=float, default=0.84)
    parser.add_argument("--wspace", type=float, default=0.28)
    parser.add_argument("--bbox_pad", type=float, default=0.02)

    # Styling
    parser.add_argument(
        "--font_family",
        default="serif",
        choices=["serif", "sans-serif"],
    )
    parser.add_argument(
        "--show_values",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--show_error_bars",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--transparent",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    return parser.parse_args()


def set_acl_style(args: argparse.Namespace) -> None:
    plt.rcParams.update(
        {
            "font.family": args.font_family,
            "font.size": args.font_size,
            "axes.labelsize": args.label_size,
            "axes.titlesize": args.title_size,
            "xtick.labelsize": args.tick_size,
            "ytick.labelsize": args.tick_size,
            "legend.fontsize": args.legend_size,
            "axes.linewidth": args.line_width,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def remove_top_right_spines(ax: plt.Axes) -> None:
    """Use a clean ACL-style axis with only left and bottom borders."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(top=False, right=False)


def bootstrap_mean_ci(
    values: Iterable[float],
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        boot[i] = rng.choice(arr, size=arr.size, replace=True).mean()
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def validate_columns(df: pd.DataFrame, args: argparse.Namespace) -> None:
    required = [
        args.fragmentation_column,
        "best_mask",
        f"{args.global_prefix}_bleu_retention_pct",
        f"{args.oracle_prefix}_bleu_retention_pct",
        f"{args.global_prefix}_length_inflation_pct",
        f"{args.oracle_prefix}_length_inflation_pct",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Missing required columns:\n  - " + "\n  - ".join(missing)
        )


'''
def add_fragmentation_groups(
    df: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[str]]:
    labels = [x.strip() for x in args.group_labels.split(",") if x.strip()]
    if len(labels) != args.groups:
        raise ValueError(
            f"--group_labels has {len(labels)} entries, but --groups={args.groups}."
        )

    result = df.copy()
    result["frag_group"] = pd.qcut(
        result[args.fragmentation_column],
        q=args.groups,
        labels=labels,
        duplicates="drop",
    )
    if result["frag_group"].nunique() != args.groups:
        raise ValueError(
            "Could not form the requested number of fragmentation groups. "
            "Check for too many duplicate fragmentation values."
        )
    return result, labels
'''
def add_fragmentation_groups(
    df: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, list[str]]:

    result = df.copy()

    frag = pd.to_numeric(
        result[args.fragmentation_column],
        errors="coerce",
    )

    if frag.isna().any():
        raise ValueError(
            f"Column '{args.fragmentation_column}' contains "
            "missing or non-numeric values."
        )

    requested_groups = int(args.groups)

    # Cannot create more quantile groups than rows.
    actual_groups = min(requested_groups, len(result))

    if actual_groups < 1:
        raise ValueError("Input CSV contains no rows.")

    if actual_groups != requested_groups:
        print(
            f"[warning] Requested {requested_groups} fragmentation groups, "
            f"but only {len(result)} rows are available. "
            f"Using {actual_groups} groups instead.",
            flush=True,
        )

    if actual_groups == 1:
        labels = ["All"]
        result["frag_group"] = pd.Categorical(
            ["All"] * len(result),
            categories=labels,
            ordered=True,
        )
        return result, labels

    elif actual_groups == 2:
        labels = ["Low", "High"]

    elif actual_groups == 3:
        labels = ["Low", "Medium", "High"]

    else:
        labels = [f"Q{i+1}" for i in range(actual_groups)]

    # Deterministic ranking avoids duplicate-value qcut failures.
    ranked_frag = frag.rank(method="first")

    result["frag_group"] = pd.qcut(
        ranked_frag,
        q=actual_groups,
        labels=labels,
    )

    return result, labels

def aggregate_groups(
    df: pd.DataFrame,
    labels: list[str],
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    metric_specs = [
        ("bleu_retention_pct", "BLEU retention"),
        ("length_inflation_pct", "Length inflation"),
    ]

    for group, part in df.groupby("frag_group", observed=True):
        row: dict[str, float | str | int] = {
            "Fragmentation": str(group),
            "n": len(part),
            "frag_min": part[args.fragmentation_column].min(),
            "frag_max": part[args.fragmentation_column].max(),
        }

        for prefix, method_label in [
            (args.global_prefix, args.global_label),
            (args.oracle_prefix, args.oracle_label),
        ]:
            for suffix, metric_label in metric_specs:
                col = f"{prefix}_{suffix}"
                vals = part[col].astype(float).to_numpy()
                lo, hi = bootstrap_mean_ci(vals)
                row[f"{method_label} {metric_label}"] = float(np.nanmean(vals))
                row[f"{method_label} {metric_label} lo"] = lo
                row[f"{method_label} {metric_label} hi"] = hi

        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["Fragmentation"] = pd.Categorical(
        summary["Fragmentation"],
        categories=labels,
        ordered=True,
    )
    return summary.sort_values("Fragmentation").reset_index(drop=True)


def format_group_ticks(summary: pd.DataFrame) -> list[str]:
    return [
        f"{r.Fragmentation}\n({r.frag_min:.2f}-{r.frag_max:.2f})"
        for r in summary.itertuples()
    ]


def draw_grouped_bars(
    ax: plt.Axes,
    summary: pd.DataFrame,
    args: argparse.Namespace,
    metric_label: str,
    ylabel: str,
    title: str,
    hatches: list[str],
    ylim: tuple[float, float] | None = None,
) -> None:
    methods = [args.global_label, args.oracle_label]
    x = np.arange(len(summary))
    width = args.bar_width

    for j, method in enumerate(methods):
        values = summary[f"{method} {metric_label}"].to_numpy(dtype=float)
        lo = summary[f"{method} {metric_label} lo"].to_numpy(dtype=float)
        hi = summary[f"{method} {metric_label} hi"].to_numpy(dtype=float)
        yerr = np.vstack([values - lo, hi - values])

        positions = x + (j - 0.5) * width
        bars = ax.bar(
            positions,
            values,
            width,
            label=method,
            hatch=hatches[j % len(hatches)],
            yerr=yerr if args.show_error_bars else None,
            capsize=2.5 if args.show_error_bars else 0,
            linewidth=args.line_width,
        )

        # Intentionally omit percentage annotations above grouped bars.
        # The mask-diversity plot still keeps its integer count annotations.

    remove_top_right_spines(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(format_group_ticks(summary))
    ax.set_xlabel("Fragmentation group")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", linewidth=args.grid_width, alpha=0.35)
    ax.legend(frameon=True, fancybox=False, borderpad=0.3, handlelength=1.8)

    if ylim is not None:
        ax.set_ylim(*ylim)


def make_motivation_figure(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    global_bleu_col = f"{args.global_prefix}_bleu_retention_pct"
    global_len_col = f"{args.global_prefix}_length_inflation_pct"

    rho_bleu, _ = spearmanr(
        df[args.fragmentation_column],
        df[global_bleu_col],
        nan_policy="omit",
    )
    rho_len, _ = spearmanr(
        df[args.fragmentation_column],
        df[global_len_col],
        nan_policy="omit",
    )

    hatches = [x.strip() for x in args.hatches.split(",") if x.strip()]
    if len(hatches) < 2:
        raise ValueError("--hatches must provide at least two patterns.")

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(args.motivation_width, args.motivation_height),
    )

    draw_grouped_bars(
        axes[0],
        summary,
        args,
        metric_label="BLEU retention",
        ylabel="BLEU retained (%)",
        title=(""),
        #title=(
        #    "Global mask loses more quality\n"
        #    rf"as fragmentation rises ($\rho$={rho_bleu:.2f})"
        #),
        hatches=hatches,
        ylim=(0, 104),
    )


    draw_grouped_bars(
        axes[1],
        summary,
        args,
        metric_label="Length inflation",
        ylabel="Extra generated tokens (%)",
        title=(""),
        #title=(
        #    "Global mask increasingly\n"
        #    rf"inflates generation ($\rho$={rho_len:.2f})"
        #),
        hatches=hatches,
    )

    #fig.suptitle(
    #    "Why MORPH-DROP: tokenization burden predicts universal-pruning failure",
    #    fontsize=args.suptitle_size,
    #)
    fig.subplots_adjust(
        left=args.left,
        right=args.right,
        bottom=args.bottom,
        top=args.top,
        wspace=args.wspace,
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"acl_morphdrop_motivation.{ext}",
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=args.bbox_pad,
            transparent=args.transparent,
        )
    plt.close(fig)


def make_mask_diversity_figure(
    df: pd.DataFrame,
    labels: list[str],
    args: argparse.Namespace,
    output_dir: Path,
) -> None:
    """
    Plot a compact count heatmap instead of stacked bars.

    Rows are effective-fragmentation groups, columns are empirically safest
    masks, and each cell reports the number of languages selecting that mask.
    This makes the distribution easier to read than stacked bars while
    preserving exactly the same underlying data.
    """
    counts = (
        df.groupby(["frag_group", "best_mask"], observed=True)
        .size()
        .unstack(fill_value=0)
    )

    # Preserve the requested fragmentation-group order.
    counts = counts.reindex(labels)

    # Order masks by total number of selecting languages, descending.
    mask_order = counts.sum(axis=0).sort_values(ascending=False).index
    counts = counts.loc[:, mask_order]

    matrix = counts.to_numpy(dtype=float)

    fig, ax = plt.subplots(
        figsize=(args.diversity_width, args.diversity_height)
    )

    image = ax.imshow(
        matrix,
        aspect="auto",
        interpolation="nearest",
    )

    # Annotate every cell with its exact count.
    max_value = max(1.0, float(np.nanmax(matrix)))
    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = int(matrix[row_idx, col_idx])
            ax.text(
                col_idx,
                row_idx,
                str(value),
                ha="center",
                va="center",
                fontsize=args.annotation_size,
                fontweight="bold" if value > 0 else "normal",
                color="white" if value > 0.55 * max_value else "black",
            )

    remove_top_right_spines(ax)

    clean_masks = [
        str(mask).replace(",", ", ")
        for mask in counts.columns
    ]

    ax.set_xticks(np.arange(len(clean_masks)))
    ax.set_xticklabels(clean_masks)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels([f"{label} fragmentation" for label in labels])

    ax.set_xlabel("Empirically safest 3-layer mask (1-indexed)")
    ax.set_ylabel("Effective-fragmentation group")

    # Keep the figure title disabled, matching the current script.
    # ax.set_title(
    #     f"{len(df)} languages choose "
    #     f"{df['best_mask'].nunique()} different decoder subnetworks"
    # )

    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Number of languages")
    colorbar.outline.set_linewidth(args.line_width)

    fig.subplots_adjust(
        left=args.left,
        right=args.right,
        bottom=args.bottom,
        top=0.92,
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            output_dir / f"acl_mask_diversity.{ext}",
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=args.bbox_pad,
            transparent=args.transparent,
        )
    plt.close(fig)

    counts.to_csv(output_dir / "acl_mask_diversity_data.csv")

def main() -> None:
    args = parse_args()
    set_acl_style(args)

    if not args.input_csv.exists():
        raise FileNotFoundError(f"Input CSV does not exist: {args.input_csv}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input_csv)
    validate_columns(df, args)
    df, labels = add_fragmentation_groups(df, args)
    summary = aggregate_groups(df, labels, args)

    summary.to_csv(
        args.output_dir / "acl_morphdrop_motivation_summary.csv",
        index=False,
    )
    make_motivation_figure(df, summary, args, args.output_dir)
    make_mask_diversity_figure(df, labels, args, args.output_dir)

    print(f"Saved figures to: {args.output_dir.resolve()}")
    print("  acl_morphdrop_motivation.pdf")
    print("  acl_morphdrop_motivation.png")
    print("  acl_mask_diversity.pdf")
    print("  acl_mask_diversity.png")


if __name__ == "__main__":
    main()
