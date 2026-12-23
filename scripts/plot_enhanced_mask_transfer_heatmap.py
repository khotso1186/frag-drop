'''
#!/usr/bin/env python3
"""
Enhance the mask-transfer heatmap produced by run_multilingual_mask_sweep.py.

Input files
-----------
1. mask_transfer_matrix_bleu_retention.csv
   Rows = languages
   Columns = candidate mask IDs
   Values = BLEU retention (%)

2. per_language_comparison.csv
   Used to obtain:
   - effective fragmentation rate
   - empirically best mask
   - global mask
   - optional MORPH-DROP mask

Outputs
-------
enhanced_mask_transfer_heatmap.pdf
enhanced_mask_transfer_heatmap.png
enhanced_mask_transfer_heatmap_sorted.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate an ACL-style enhanced language-mask BLEU-retention heatmap."
    )
    p.add_argument("--matrix_csv", required=True, type=Path)
    p.add_argument("--comparison_csv", required=True, type=Path)
    p.add_argument("--output_dir", default=Path("figures"), type=Path)

    # Figure sizing
    # ACL single-column width is approximately 3.3--3.5 inches.
    p.add_argument(
        "--figure_size",
        type=float,
        default=3.45,
        help="Square figure side length in inches.",
    )
    p.add_argument("--dpi", type=int, default=500)

    # Typography
    p.add_argument("--font_family", default="serif")
    p.add_argument("--font_size", type=float, default=7.0)
    p.add_argument("--x_tick_size", type=float, default=5.8)
    p.add_argument("--y_tick_size", type=float, default=5.6)
    p.add_argument("--label_size", type=float, default=7.2)
    p.add_argument("--title_size", type=float, default=7.8)
    p.add_argument("--annotation_size", type=float, default=5.8)
    p.add_argument("--star_size", type=float, default=7.5)
    p.add_argument("--global_label_size", type=float, default=6.0)
    p.add_argument("--colorbar_tick_size", type=float, default=5.8)
    p.add_argument("--colorbar_label_size", type=float, default=6.8)

    # Layout / whitespace
    p.add_argument("--bbox_pad", type=float, default=0.005)
    p.add_argument("--left", type=float, default=0.27)
    p.add_argument("--right", type=float, default=0.86)
    p.add_argument("--bottom", type=float, default=0.22)
    p.add_argument("--top", type=float, default=0.93)

    # Visual controls
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--x_rotation", type=float, default=58.0)
    p.add_argument(
        "--show_title",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the heatmap title. Captions usually make it unnecessary in ACL papers.",
    )
    p.add_argument(
        "--global_label_y",
        type=float,
        default=-0.70,
        help="Vertical location of the Global label in heatmap coordinates.",
    )
    p.add_argument("--show_values", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--show_best_stars", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--outline_global", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--outline_morphdrop", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--show_fragmentation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sort_by_fragmentation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--transparent", action=argparse.BooleanOptionalAction, default=False)

    return p.parse_args()


def set_style(args: argparse.Namespace) -> None:
    plt.rcParams.update(
        {
            "font.family": args.font_family,
            "font.size": args.font_size,
            "axes.labelsize": args.label_size,
            "axes.titlesize": args.title_size,
            "xtick.labelsize": args.x_tick_size,
            "ytick.labelsize": args.y_tick_size,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def normalize_mask(mask: object) -> tuple[int, ...]:
    """Convert strings like '6,7,10', 'L6-7-10', or '[6, 7, 10]' to a tuple."""
    if mask is None or (isinstance(mask, float) and np.isnan(mask)):
        return tuple()
    nums = [int(x) for x in re.findall(r"\d+", str(mask))]
    return tuple(nums)


def normalize_mask_label(mask: object) -> str:
    values = normalize_mask(mask)
    return "{" + ",".join(map(str, values)) + "}" if values else str(mask)


def locate_mask_column(columns: list[str], mask: tuple[int, ...]) -> int | None:
    if not mask:
        return None
    for idx, col in enumerate(columns):
        if normalize_mask(col) == mask:
            return idx
    return None


def main() -> None:
    args = parse_args()
    set_style(args)

    if not args.matrix_csv.exists():
        raise FileNotFoundError(args.matrix_csv)
    if not args.comparison_csv.exists():
        raise FileNotFoundError(args.comparison_csv)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    matrix = pd.read_csv(args.matrix_csv)
    comp = pd.read_csv(args.comparison_csv)

    if "source_lang" not in matrix.columns:
        raise ValueError("Matrix CSV must contain a 'source_lang' column.")
    if "source_lang" not in comp.columns:
        raise ValueError("Comparison CSV must contain a 'source_lang' column.")
    if "fragmentation_rate" not in comp.columns:
        raise ValueError("Comparison CSV must contain 'fragmentation_rate'.")

    required_optional = ["best_mask", "global_mask", "morphdrop_mask"]
    for col in required_optional:
        if col not in comp.columns:
            comp[col] = np.nan

    meta = comp[
        ["source_lang", "fragmentation_rate", "best_mask", "global_mask", "morphdrop_mask"]
    ].drop_duplicates("source_lang")

    plot_df = matrix.merge(meta, on="source_lang", how="left")

    if args.sort_by_fragmentation:
        plot_df = plot_df.sort_values("fragmentation_rate", ascending=True)

    plot_df = plot_df.reset_index(drop=True)

    meta_cols = {
        "source_lang",
        "fragmentation_rate",
        "best_mask",
        "global_mask",
        "morphdrop_mask",
    }
    mask_cols = [c for c in plot_df.columns if c not in meta_cols]

    values = plot_df[mask_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if values.size == 0:
        raise ValueError("No mask columns were found in the transfer matrix.")

    n_lang, n_masks = values.shape

    # Fixed square output suitable for an ACL single column.
    fig, ax = plt.subplots(
        figsize=(args.figure_size, args.figure_size),
        constrained_layout=False,
    )

    im = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
    )

    # X labels: cleaner mask notation.
    clean_mask_labels = [normalize_mask_label(c) for c in mask_cols]
    ax.set_xticks(np.arange(n_masks))
    ax.set_xticklabels(
        clean_mask_labels,
        rotation=args.x_rotation,
        ha="right",
        rotation_mode="anchor",
    )

    # Y labels: language plus effective fragmentation.
    if args.show_fragmentation:
        ylabels = [
            f"{row.source_lang}  ({row.fragmentation_rate:.2f})"
            if pd.notna(row.fragmentation_rate)
            else str(row.source_lang)
            for row in plot_df.itertuples()
        ]
    else:
        ylabels = plot_df["source_lang"].astype(str).tolist()

    ax.set_yticks(np.arange(n_lang))
    ax.set_yticklabels(ylabels)

    ax.set_xlabel(
        "Dropped decoder mask",
        fontsize=args.label_size,
        labelpad=3,
    )
    ylabel = (
        "Evaluation language"
        if args.sort_by_fragmentation
        else "Evaluation language"
    )
    ax.set_ylabel(
        ylabel,
        fontsize=args.label_size,
        labelpad=4,
    )

    # In ACL papers, the caption normally carries the message.
    if args.show_title:
        ax.set_title(
            "BLEU retention across language--mask combinations",
            fontsize=args.title_size,
            pad=4,
        )

    # Add cell values only when explicitly requested.
    if args.show_values:
        midpoint = np.nanmean([np.nanmin(values), np.nanmax(values)])
        for i in range(n_lang):
            for j in range(n_masks):
                value = values[i, j]
                if np.isnan(value):
                    continue
                color = "white" if value < midpoint else "black"
                ax.text(
                    j,
                    i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=args.annotation_size,
                    color=color,
                )

    # Outline the fixed global mask column: {8,9,10}.
    if args.outline_global:
        global_mask = (8, 9, 10)
        global_col = locate_mask_column(mask_cols, global_mask)
        if global_col is not None:
            ax.add_patch(
                Rectangle(
                    (global_col - 0.5, -0.5),
                    1,
                    n_lang,
                    fill=False,
                    edgecolor="red",
                    linewidth=2.0,
                    clip_on=False,
                )
            )
            ax.text(
                global_col,
                args.global_label_y,
                "fixed Deepest Block",
                ha="center",
                va="bottom",
                fontsize=args.global_label_size,
                color="red",
                fontweight="bold",
                clip_on=False,
            )

    # Optionally outline MORPH-DROP-selected cells row by row.
    if args.outline_morphdrop:
        for row_idx, row in plot_df.iterrows():
            col_idx = locate_mask_column(mask_cols, normalize_mask(row["morphdrop_mask"]))
            if col_idx is not None:
                ax.add_patch(
                    Rectangle(
                        (col_idx - 0.5, row_idx - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="cyan",
                        linewidth=1.7,
                    )
                )

    # Clean frame and add subtle cell boundaries.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(
        axis="x",
        top=False,
        right=False,
        labelsize=args.x_tick_size,
        pad=1.5,
    )
    ax.tick_params(
        axis="y",
        top=False,
        right=False,
        labelsize=args.y_tick_size,
        pad=1.5,
    )

    ax.set_xticks(np.arange(-0.5, n_masks, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_lang, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.35, alpha=0.25)
    ax.tick_params(which="minor", bottom=False, left=False)

    colorbar = fig.colorbar(
        im,
        ax=ax,
        pad=0.025,
        fraction=0.055,
        shrink=0.96,
        aspect=28,
    )
    colorbar.set_label(
        "BLEU retention (%)",
        fontsize=args.colorbar_label_size,
        labelpad=3,
    )
    colorbar.ax.tick_params(
        labelsize=args.colorbar_tick_size,
        length=2.5,
        width=0.7,
        pad=1.5,
    )
    colorbar.outline.set_linewidth(0.8)

    fig.subplots_adjust(
        left=args.left,
        right=args.right,
        bottom=args.bottom,
        top=args.top,
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            args.output_dir / f"enhanced_mask_transfer_heatmap.{ext}",
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=args.bbox_pad,
            transparent=args.transparent,
        )

    # Save the sorted matrix actually shown in the figure.
    output_cols = [
        "source_lang",
        "fragmentation_rate",
        "best_mask",
        "global_mask",
        "morphdrop_mask",
        *mask_cols,
    ]
    plot_df[output_cols].to_csv(
        args.output_dir / "enhanced_mask_transfer_heatmap_sorted.csv",
        index=False,
    )

    plt.close(fig)

    print(f"Saved enhanced heatmap to: {args.output_dir.resolve()}")
    print("  enhanced_mask_transfer_heatmap.pdf")
    print("  enhanced_mask_transfer_heatmap.png")
    print("  enhanced_mask_transfer_heatmap_sorted.csv")


if __name__ == "__main__":
    main()
'''





















#!/usr/bin/env python3
"""
Enhance the mask-transfer heatmap produced by run_multilingual_mask_sweep.py.

Input files
-----------
1. mask_transfer_matrix_bleu_retention.csv
   Rows = languages
   Columns = candidate mask IDs
   Values = BLEU retention (%)

2. per_language_comparison.csv
   Used to obtain:
   - effective fragmentation rate
   - empirically best mask
   - global mask
   - optional MORPH-DROP mask

Outputs
-------
enhanced_mask_transfer_heatmap.pdf
enhanced_mask_transfer_heatmap.png
enhanced_mask_transfer_heatmap_sorted.csv
"""

#from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


# Languages already reported in the main quantitative table. They are excluded
# from the heatmap by default so that the figure provides complementary evidence.
DEFAULT_EXCLUDED_LANGUAGES = [
    "sat_Olck",
    "tzm_Tfng",
    "mal_Mlym",
    "pol_Latn",
    "fin_Latn",
    "cat_Latn",
    "hat_Latn",
    "ind_Latn",
]


def normalize_language_code(value: object) -> str:
    """Normalize language identifiers for robust exclusion matching."""
    return str(value).strip().lower().replace("-", "_")


def language_is_excluded(language: object, excluded: set[str]) -> bool:
    """
    Match either the complete language-script code or its language prefix.

    Examples:
      pol_Latn matches pol_Latn and pol
      Sat matches sat_Olck when 'sat' is excluded
    """
    normalized = normalize_language_code(language)
    prefix = normalized.split("_", 1)[0]
    return normalized in excluded or prefix in excluded


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate an ACL-style enhanced language-mask BLEU-retention heatmap."
    )
    p.add_argument("--matrix_csv", required=True, type=Path)
    p.add_argument("--comparison_csv", required=True, type=Path)
    p.add_argument("--output_dir", default=Path("figures"), type=Path)

    # Figure sizing
    # ACL single-column width is approximately 3.3--3.5 inches.
    p.add_argument(
        "--figure_size",
        type=float,
        default=3.45,
        help="Square figure side length in inches.",
    )
    p.add_argument("--dpi", type=int, default=500)

    # Typography
    p.add_argument("--font_family", default="serif")
    p.add_argument("--font_size", type=float, default=7.0)
    p.add_argument("--x_tick_size", type=float, default=5.8)
    p.add_argument("--y_tick_size", type=float, default=5.6)
    p.add_argument("--label_size", type=float, default=7.2)
    p.add_argument("--title_size", type=float, default=7.8)
    p.add_argument("--annotation_size", type=float, default=5.8)
    p.add_argument("--star_size", type=float, default=7.5)
    p.add_argument("--global_label_size", type=float, default=6.0)
    p.add_argument("--colorbar_tick_size", type=float, default=5.8)
    p.add_argument("--colorbar_label_size", type=float, default=6.8)

    # Layout / whitespace
    p.add_argument("--bbox_pad", type=float, default=0.005)
    p.add_argument("--left", type=float, default=0.27)
    p.add_argument("--right", type=float, default=0.86)
    p.add_argument("--bottom", type=float, default=0.22)
    p.add_argument("--top", type=float, default=0.93)

    # Visual controls
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--vmin", type=float, default=None)
    p.add_argument("--vmax", type=float, default=None)
    p.add_argument("--x_rotation", type=float, default=58.0)
    p.add_argument(
        "--show_title",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the heatmap title. Captions usually make it unnecessary in ACL papers.",
    )
    p.add_argument(
        "--global_label_y",
        type=float,
        default=-0.70,
        help="Vertical location of the Global label in heatmap coordinates.",
    )
    p.add_argument("--show_values", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--show_best_stars", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--outline_global", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--outline_morphdrop", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--show_fragmentation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--sort_by_fragmentation", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--transparent", action=argparse.BooleanOptionalAction, default=False)

    # Language filtering
    p.add_argument(
        "--exclude_languages",
        nargs="*",
        default=DEFAULT_EXCLUDED_LANGUAGES,
        help=(
            "Languages to omit from the heatmap. Values may be full language-script "
            "codes such as pol_Latn or language prefixes such as pol. By default, "
            "languages already reported in the main results table are excluded."
        ),
    )
    p.add_argument(
        "--include_all_languages",
        action="store_true",
        help="Ignore --exclude_languages and include every language in the heatmap.",
    )

    return p.parse_args()


def set_style(args: argparse.Namespace) -> None:
    plt.rcParams.update(
        {
            "font.family": args.font_family,
            "font.size": args.font_size,
            "axes.labelsize": args.label_size,
            "axes.titlesize": args.title_size,
            "xtick.labelsize": args.x_tick_size,
            "ytick.labelsize": args.y_tick_size,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
        }
    )


def normalize_mask(mask: object) -> tuple[int, ...]:
    """Convert strings like '6,7,10', 'L6-7-10', or '[6, 7, 10]' to a tuple."""
    if mask is None or (isinstance(mask, float) and np.isnan(mask)):
        return tuple()
    nums = [int(x) for x in re.findall(r"\d+", str(mask))]
    return tuple(nums)


def normalize_mask_label(mask: object) -> str:
    values = normalize_mask(mask)
    return "{" + ",".join(map(str, values)) + "}" if values else str(mask)


def locate_mask_column(columns: list[str], mask: tuple[int, ...]) -> int | None:
    if not mask:
        return None
    for idx, col in enumerate(columns):
        if normalize_mask(col) == mask:
            return idx
    return None


def main() -> None:
    args = parse_args()
    set_style(args)

    if not args.matrix_csv.exists():
        raise FileNotFoundError(args.matrix_csv)
    if not args.comparison_csv.exists():
        raise FileNotFoundError(args.comparison_csv)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    matrix = pd.read_csv(args.matrix_csv)
    comp = pd.read_csv(args.comparison_csv)

    if "source_lang" not in matrix.columns:
        raise ValueError("Matrix CSV must contain a 'source_lang' column.")
    if "source_lang" not in comp.columns:
        raise ValueError("Comparison CSV must contain a 'source_lang' column.")
    if "fragmentation_rate" not in comp.columns:
        raise ValueError("Comparison CSV must contain 'fragmentation_rate'.")

    required_optional = ["best_mask", "global_mask", "morphdrop_mask"]
    for col in required_optional:
        if col not in comp.columns:
            comp[col] = np.nan

    meta = comp[
        ["source_lang", "fragmentation_rate", "best_mask", "global_mask", "morphdrop_mask"]
    ].drop_duplicates("source_lang")

    plot_df = matrix.merge(meta, on="source_lang", how="left")

    # Exclude languages already shown in the main quantitative table.
    if not args.include_all_languages:
        excluded = {
            normalize_language_code(lang)
            for lang in args.exclude_languages
            if str(lang).strip()
        }
        before = len(plot_df)
        plot_df = plot_df[
            ~plot_df["source_lang"].map(
                lambda language: language_is_excluded(language, excluded)
            )
        ].copy()
        removed = before - len(plot_df)
        print(
            f"[filter] removed {removed} language(s) already reported in the table; "
            f"{len(plot_df)} remain for the heatmap."
        )

    if plot_df.empty:
        raise ValueError(
            "No languages remain after filtering. Use --include_all_languages "
            "or provide a smaller --exclude_languages list."
        )

    if args.sort_by_fragmentation:
        plot_df = plot_df.sort_values("fragmentation_rate", ascending=True)

    plot_df = plot_df.reset_index(drop=True)

    meta_cols = {
        "source_lang",
        "fragmentation_rate",
        "best_mask",
        "global_mask",
        "morphdrop_mask",
    }
    mask_cols = [c for c in plot_df.columns if c not in meta_cols]

    values = plot_df[mask_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)

    if values.size == 0:
        raise ValueError("No mask columns were found in the transfer matrix.")

    n_lang, n_masks = values.shape

    # Fixed square output suitable for an ACL single column.
    fig, ax = plt.subplots(
        figsize=(args.figure_size, args.figure_size),
        constrained_layout=False,
    )

    im = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest",
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax,
    )

    # X labels: cleaner mask notation.
    clean_mask_labels = [normalize_mask_label(c) for c in mask_cols]
    ax.set_xticks(np.arange(n_masks))
    ax.set_xticklabels(
        clean_mask_labels,
        rotation=args.x_rotation,
        ha="right",
        rotation_mode="anchor",
    )

    # Y labels: language plus effective fragmentation.
    if args.show_fragmentation:
        ylabels = [
            f"{row.source_lang}  ({row.fragmentation_rate:.2f})"
            if pd.notna(row.fragmentation_rate)
            else str(row.source_lang)
            for row in plot_df.itertuples()
        ]
    else:
        ylabels = plot_df["source_lang"].astype(str).tolist()

    ax.set_yticks(np.arange(n_lang))
    ax.set_yticklabels(ylabels)

    ax.set_xlabel(
        "Dropped decoder mask",
        fontsize=args.label_size,
        labelpad=3,
    )
    ylabel = (
        "Evaluation language"
        if args.sort_by_fragmentation
        else "Evaluation language"
    )
    ax.set_ylabel(
        ylabel,
        fontsize=args.label_size,
        labelpad=4,
    )

    # In ACL papers, the caption normally carries the message.
    if args.show_title:
        ax.set_title(
            "BLEU retention across language--mask combinations",
            fontsize=args.title_size,
            pad=4,
        )

    # Add cell values only when explicitly requested.
    if args.show_values:
        midpoint = np.nanmean([np.nanmin(values), np.nanmax(values)])
        for i in range(n_lang):
            for j in range(n_masks):
                value = values[i, j]
                if np.isnan(value):
                    continue
                color = "white" if value < midpoint else "black"
                ax.text(
                    j,
                    i,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=args.annotation_size,
                    color=color,
                )

    # Outline the fixed global mask column: {8,9,10}.
    if args.outline_global:
        global_mask = (8, 9, 10)
        global_col = locate_mask_column(mask_cols, global_mask)
        if global_col is not None:
            ax.add_patch(
                Rectangle(
                    (global_col - 0.5, -0.5),
                    1,
                    n_lang,
                    fill=False,
                    edgecolor="red",
                    linewidth=2.0,
                    clip_on=False,
                )
            )
            ax.text(
                global_col,
                args.global_label_y,
                "fixed Deepest Block",
                ha="center",
                va="bottom",
                fontsize=args.global_label_size,
                color="red",
                fontweight="bold",
                clip_on=False,
            )

    # Optionally outline MORPH-DROP-selected cells row by row.
    if args.outline_morphdrop:
        for row_idx, row in plot_df.iterrows():
            col_idx = locate_mask_column(mask_cols, normalize_mask(row["morphdrop_mask"]))
            if col_idx is not None:
                ax.add_patch(
                    Rectangle(
                        (col_idx - 0.5, row_idx - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor="cyan",
                        linewidth=1.7,
                    )
                )

    # Clean frame and add subtle cell boundaries.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(
        axis="x",
        top=False,
        right=False,
        labelsize=args.x_tick_size,
        pad=1.5,
    )
    ax.tick_params(
        axis="y",
        top=False,
        right=False,
        labelsize=args.y_tick_size,
        pad=1.5,
    )

    ax.set_xticks(np.arange(-0.5, n_masks, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_lang, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.35, alpha=0.25)
    ax.tick_params(which="minor", bottom=False, left=False)

    colorbar = fig.colorbar(
        im,
        ax=ax,
        pad=0.025,
        fraction=0.055,
        shrink=0.96,
        aspect=28,
    )
    colorbar.set_label(
        "BLEU retention (%)",
        fontsize=args.colorbar_label_size,
        labelpad=3,
    )
    colorbar.ax.tick_params(
        labelsize=args.colorbar_tick_size,
        length=2.5,
        width=0.7,
        pad=1.5,
    )
    colorbar.outline.set_linewidth(0.8)

    fig.subplots_adjust(
        left=args.left,
        right=args.right,
        bottom=args.bottom,
        top=args.top,
    )

    for ext in ("pdf", "png"):
        fig.savefig(
            args.output_dir / f"enhanced_mask_transfer_heatmap.{ext}",
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=args.bbox_pad,
            transparent=args.transparent,
        )

    # Save the sorted matrix actually shown in the figure.
    output_cols = [
        "source_lang",
        "fragmentation_rate",
        "best_mask",
        "global_mask",
        "morphdrop_mask",
        *mask_cols,
    ]
    plot_df[output_cols].to_csv(
        args.output_dir / "enhanced_mask_transfer_heatmap_sorted.csv",
        index=False,
    )

    plt.close(fig)

    print(f"Saved enhanced heatmap to: {args.output_dir.resolve()}")
    print("  enhanced_mask_transfer_heatmap.pdf")
    print("  enhanced_mask_transfer_heatmap.png")
    print("  enhanced_mask_transfer_heatmap_sorted.csv")
    if not args.include_all_languages:
        print("Excluded languages:")
        for language in args.exclude_languages:
            print(f"  {language}")


if __name__ == "__main__":
    main()