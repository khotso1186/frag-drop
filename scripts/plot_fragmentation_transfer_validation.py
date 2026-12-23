#!/usr/bin/env python3
"""
plot_fragmentation_transfer_validation.py
=========================================

Create a single paper-ready motivation figure showing that masks transferred
from nearby fragmentation regimes degrade less than masks associated with more
distant regimes.

The analysis uses one observation per:

    evaluation language x unique physical decoder mask

Repeated donor-language labels that provide the same physical mask are
collapsed. For an evaluation language $u$ and unique mask $M$, fragmentation distance
is the minimum $|F_u-F_\\ell|$ over calibration languages $\\ell$ supplying
that mask. This matches
the nearest-fragmentation retrieval rule used by FRAG-DROP and avoids counting
the same transferred intervention multiple times.

Example
-------
python plot_fragmentation_transfer_validation.py \
  --input cross_language_mask_transfer_bleu_retention.tsv \
  --output_dir results/frag_transfer_validation \
  --score_col bleu_retention \
  --metric_name "BLEU retention (%)"

Outputs
-------
fragmentation_transfer_validation.pdf
fragmentation_transfer_validation.png
unique_mask_transfer_statistics.tsv
fragmentation_transfer_motivation_summary.tsv
fragmentation_transfer_binned_statistics.tsv
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sp


ALIASES = {
    "eval_lang": [
        "eval_lang", "evaluation_lang", "language", "lang", "stem",
        "eval_stem", "target_eval_lang", "test_lang", "test_stem",
    ],
    "donor_lang": [
        "donor_lang", "calibration_lang", "calib_lang", "source_mask_lang",
        "mask_lang", "mask_owner", "donor_stem", "calib_stem",
    ],
    "eval_frag": [
        "eval_frag", "eval_frag_rate", "frag_rate_eval", "test_frag",
        "test_frag_rate", "frag_rate", "fragmentation",
        "source_fragmentation",
    ],
    "donor_frag": [
        "donor_frag", "donor_frag_rate", "calib_frag", "calib_frag_rate",
        "mask_frag", "mask_owner_frag", "fragmentation_donor",
    ],
    "score": [
        "score", "bleu_retention", "chrf_retention", "chrf", "chrf++",
        "chrfpp", "ChrF++", "bleu", "BLEU", "quality", "metric",
        "eval_score",
    ],
    "donor_mask": [
        "donor_mask", "mask", "dropped_layers", "drop_layers",
        "donor_dropped_layers",
    ],
}


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".tsv", ".tab"}:
        df = pd.read_csv(path, sep="\t")
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        try:
            df = pd.read_csv(path, sep="\t")
            if len(df.columns) <= 1:
                raise ValueError("single-column TSV parse")
        except Exception:
            df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def resolve_col(
    df: pd.DataFrame,
    explicit: Optional[str],
    logical_name: str,
    required: bool = True,
) -> Optional[str]:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(
                f"Requested column '{explicit}' for {logical_name}, but the "
                f"available columns are: {list(df.columns)}"
            )
        return explicit

    for candidate in ALIASES[logical_name]:
        if candidate in df.columns:
            return candidate

    if required:
        raise ValueError(
            f"Could not infer required column '{logical_name}'. Available "
            f"columns: {list(df.columns)}"
        )
    return None


def standardize_dataframe(args: argparse.Namespace) -> pd.DataFrame:
    raw = read_table(Path(args.input))

    cols = {
        "eval_lang": resolve_col(raw, args.eval_lang_col, "eval_lang"),
        "donor_lang": resolve_col(raw, args.donor_lang_col, "donor_lang"),
        "eval_frag": resolve_col(raw, args.eval_frag_col, "eval_frag"),
        "donor_frag": resolve_col(raw, args.donor_frag_col, "donor_frag"),
        "score": resolve_col(raw, args.score_col, "score"),
        "donor_mask": resolve_col(raw, args.donor_mask_col, "donor_mask"),
    }

    df = pd.DataFrame({
        "eval_lang": raw[cols["eval_lang"]].astype(str).str.strip(),
        "donor_lang": raw[cols["donor_lang"]].astype(str).str.strip(),
        "eval_frag": pd.to_numeric(raw[cols["eval_frag"]], errors="coerce"),
        "donor_frag": pd.to_numeric(raw[cols["donor_frag"]], errors="coerce"),
        "score": pd.to_numeric(raw[cols["score"]], errors="coerce"),
        "donor_mask": raw[cols["donor_mask"]].astype(str).str.strip(),
    })

    df = df.replace({"nan": "", "None": "", "NaN": ""})
    df = df.dropna(subset=["eval_frag", "donor_frag", "score"])
    df = df[
        (df["eval_lang"] != "")
        & (df["donor_lang"] != "")
        & (df["donor_mask"] != "")
    ].copy()

    if args.lower_is_better:
        df["score"] = -df["score"]

    if df.empty:
        raise ValueError("No valid rows remain after parsing the input table.")
    return df


def parse_mask(value: Any) -> Optional[frozenset[int]]:
    text = str(value).strip()
    if not text or text in {"{}", "∅", "\\varnothing", "nan", "None"}:
        return None
    numbers = re.findall(r"\d+", text)
    if not numbers:
        return None
    return frozenset(int(number) for number in numbers)


def canonical_mask_id(value: Any) -> str:
    mask = parse_mask(value)
    if mask is None:
        return ""
    return "{" + ",".join(map(str, sorted(mask))) + "}"


def add_oracle_and_degradation(
    df: pd.DataFrame,
    oracle_mode: str,
) -> pd.DataFrame:
    out = df.copy()
    best = out.groupby("eval_lang")["score"].max().rename("best_score")

    self_rows = out[out["eval_lang"] == out["donor_lang"]]
    if self_rows.empty:
        self_score = pd.Series(dtype=float, name="self_score")
    else:
        self_score = (
            self_rows.groupby("eval_lang")["score"].max().rename("self_score")
        )

    out = out.merge(best, left_on="eval_lang", right_index=True, how="left")
    out = out.merge(
        self_score,
        left_on="eval_lang",
        right_index=True,
        how="left",
    )

    if oracle_mode == "best":
        out["oracle_score"] = out["best_score"]
    else:
        out["oracle_score"] = out["self_score"].where(
            out["self_score"].notna(), out["best_score"]
        )

    out["pair_frag_distance"] = (
        out["eval_frag"] - out["donor_frag"]
    ).abs()
    out["degradation"] = out["oracle_score"] - out["score"]
    return out


def build_unique_mask_transfer_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse repeated donor languages that supply the same physical mask.

    For each evaluation language and mask, distance is measured to the nearest
    *other* calibration language that supplies that exact mask.
    """
    work = df.copy()
    work["mask_id"] = work["donor_mask"].map(canonical_mask_id)
    work = work[
        (work["mask_id"] != "")
        & (work["eval_lang"] != work["donor_lang"])
    ].copy()

    if work.empty:
        raise ValueError(
            "No valid off-diagonal mask transfers remain. Check donor_mask and "
            "ensure that cross-language transfer rows are present."
        )

    rows: List[Dict[str, Any]] = []
    for (eval_lang, mask_id), sub in work.groupby(
        ["eval_lang", "mask_id"], sort=True
    ):
        nearest_idx = sub["pair_frag_distance"].idxmin()
        nearest = sub.loc[nearest_idx]

        # The physical intervention is identical, so duplicate donor labels are
        # collapsed. Averaging also handles tiny numerical logging differences.
        score = float(sub["score"].mean())
        oracle = float(sub["oracle_score"].iloc[0])

        rows.append({
            "eval_lang": str(eval_lang),
            "mask_id": str(mask_id),
            "nearest_donor_lang": str(nearest["donor_lang"]),
            "eval_frag": float(nearest["eval_frag"]),
            "nearest_donor_frag": float(nearest["donor_frag"]),
            "frag_distance": float(nearest["pair_frag_distance"]),
            "score": score,
            "oracle_score": oracle,
            "degradation": oracle - score,
            "n_languages_providing_mask": int(sub["donor_lang"].nunique()),
            "score_range_within_mask": float(
                sub["score"].max() - sub["score"].min()
            ),
        })

    result = pd.DataFrame(rows)
    if result.empty:
        raise ValueError("Unique-mask transfer table is empty.")
    return result


def safe_spearman(
    x: Sequence[float], y: Sequence[float]
) -> Tuple[float, float, int]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[valid], y_arr[valid]
    if len(x_arr) < 4 or np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return float("nan"), float("nan"), int(len(x_arr))
    rho, p_value = sp.spearmanr(x_arr, y_arr)
    return float(rho), float(p_value), int(len(x_arr))


def safe_pearson(
    x: Sequence[float], y: Sequence[float]
) -> Tuple[float, float, int]:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr, y_arr = x_arr[valid], y_arr[valid]
    if len(x_arr) < 4 or np.std(x_arr) < 1e-12 or np.std(y_arr) < 1e-12:
        return float("nan"), float("nan"), int(len(x_arr))
    r_value, p_value = sp.pearsonr(x_arr, y_arr)
    return float(r_value), float(p_value), int(len(x_arr))


def p_to_text(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "p=n/a"
    if p_value < 0.001:
        return "p<0.001"
    return f"p={p_value:.3f}"


def build_binned_statistics(
    df: pd.DataFrame,
    n_bins: int,
) -> pd.DataFrame:
    out = df.copy()
    out["distance_bin"] = pd.qcut(
        out["frag_distance"], q=n_bins, duplicates="drop"
    )
    binned = (
        out.groupby("distance_bin", observed=True)
        .agg(
            mean_distance=("frag_distance", "mean"),
            median_distance=("frag_distance", "median"),
            mean_degradation=("degradation", "mean"),
            median_degradation=("degradation", "median"),
            std_degradation=("degradation", "std"),
            n=("degradation", "size"),
        )
        .reset_index()
    )
    binned["sem"] = binned["std_degradation"] / np.sqrt(
        binned["n"].clip(lower=1)
    )
    binned["ci95"] = 1.96 * binned["sem"]
    return binned


def resolve_font_sizes(args: argparse.Namespace) -> Dict[str, float]:
    """
    Resolve figure text sizes.

    --font_size acts as a global override. Any component-specific option that
    is explicitly supplied takes precedence over the global value.
    """
    global_size = args.font_size

    def pick(specific: Optional[float], fallback: float) -> float:
        if specific is not None:
            return float(specific)
        if global_size is not None:
            return float(global_size)
        return float(fallback)

    common_axis = args.axis_label_font_size

    return {
        "title": pick(args.title_font_size, 15.0),
        "x_label": (
            float(args.x_label_font_size)
            if args.x_label_font_size is not None
            else pick(common_axis, 13.0)
        ),
        "y_label": (
            float(args.y_label_font_size)
            if args.y_label_font_size is not None
            else pick(common_axis, 13.0)
        ),
        "ticks": pick(args.tick_font_size, 11.0),
        "annotation": pick(args.annotation_font_size, 10.5),
        "legend": pick(args.legend_font_size, 9.0),
    }


def make_figure(
    mask_transfer: pd.DataFrame,
    binned: pd.DataFrame,
    out_dir: Path,
    metric_name: str,
    args: argparse.Namespace,
) -> None:
    plot_df = mask_transfer[
        np.isfinite(mask_transfer["frag_distance"])
        & np.isfinite(mask_transfer["degradation"])
    ].copy()

    x = plot_df["frag_distance"].to_numpy(dtype=float)
    y = plot_df["degradation"].to_numpy(dtype=float)

    rho, p_s, n = safe_spearman(x, y)
    r_value, p_p, _ = safe_pearson(x, y)

    font_sizes = resolve_font_sizes(args)

    fig, ax = plt.subplots(figsize=(args.figure_width, args.figure_height))

    ax.scatter(
        x,
        y,
        s=args.point_size,
        alpha=args.point_alpha,
        edgecolors="white",
        linewidths=0.35,
        color="#0072B2",
        rasterized=True,
        label="Unique mask transfers",
        zorder=2,
    )

    if np.std(x) > 1e-12 and np.std(y) > 1e-12:
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(float(x.min()), float(x.max()), 300)
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color="#D55E00",
            linestyle="--",
            linewidth=args.line_width,
            label="Linear trend",
            zorder=3,
        )

    ax.errorbar(
        binned["mean_distance"],
        binned["mean_degradation"],
        yerr=binned["ci95"],
        fmt="o-",
        markersize=args.bin_marker_size,
        linewidth=args.bin_line_width,
        capsize=3.5,
        color="#E69F00",
        markeredgecolor="black",
        markeredgewidth=0.45,
        label="Distance-bin mean ± 95% CI",
        zorder=5,
    )

    annotation = (
        f"Unique mask transfers: $n={n}$\n"
        f"Spearman $\\rho={rho:.2f}$, {p_to_text(p_s)}\n"
        f"Pearson $r={r_value:.2f}$, {p_to_text(p_p)}"
    )
    ax.text(
        0.03,
        0.97,
        annotation,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=font_sizes["annotation"],
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="white",
            edgecolor="#bdbdbd",
            linewidth=0.9,
            alpha=0.95,
        ),
    )

    ax.set_xlabel(
        "Nearest-mask fragmentation distance "
        "$\\min_{\\ell:M_\\ell=M}|F_u-F_\\ell|$",
        fontsize=font_sizes["x_label"],
    )
    ax.set_ylabel(
        f"Transfer degradation in {metric_name}",
        fontsize=font_sizes["y_label"],
    )

    if args.title:
        ax.set_title(args.title, fontsize=font_sizes["title"], pad=args.title_pad)

    ax.tick_params(axis="both", labelsize=font_sizes["ticks"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(False)

    if args.show_legend:
        ax.legend(
            loc=args.legend_location,
            frameon=False,
            fontsize=font_sizes["legend"],
        )

    fig.tight_layout(pad=0.35)
    for extension in ("pdf", "png"):
        fig.savefig(
            out_dir / f"fragmentation_transfer_validation.{extension}",
            dpi=args.dpi,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    plt.close(fig)


def write_tsv(path: Path, df: pd.DataFrame) -> None:
    df.to_csv(path, sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a single motivation figure for fragmentation-based "
            "decoder-mask transfer."
        )
    )
    parser.add_argument("--input", required=True, help="Long-format TSV/CSV input.")
    parser.add_argument("--output_dir", required=True, help="Output directory.")
    parser.add_argument(
        "--metric_name", default="BLEU retention (%)",
        help="Metric name used in the y-axis label.",
    )
    parser.add_argument(
        "--oracle_mode", choices=["self_or_best", "best"],
        default="self_or_best",
    )
    parser.add_argument("--lower_is_better", action="store_true")

    parser.add_argument("--eval_lang_col", default=None)
    parser.add_argument("--donor_lang_col", default=None)
    parser.add_argument("--eval_frag_col", default=None)
    parser.add_argument("--donor_frag_col", default=None)
    parser.add_argument("--score_col", default="bleu_retention")
    parser.add_argument("--donor_mask_col", default="donor_mask")

    parser.add_argument("--n_bins", type=int, default=6)
    parser.add_argument("--figure_width", type=float, default=7.6)
    parser.add_argument("--figure_height", type=float, default=5.2)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--point_size", type=float, default=31.0)
    parser.add_argument("--point_alpha", type=float, default=0.30)
    parser.add_argument("--line_width", type=float, default=2.0)
    parser.add_argument("--bin_line_width", type=float, default=2.2)
    parser.add_argument("--bin_marker_size", type=float, default=6.5)
    parser.add_argument("--title", default="Farther fragmentation implies worse mask transfer")
    # Font-size controls.
    #
    # --font_size changes every text element at once. Individual options below
    # override it when supplied.
    parser.add_argument(
        "--font_size",
        type=float,
        default=None,
        help="Global font size for title, labels, ticks, annotation, and legend.",
    )
    parser.add_argument(
        "--title_font_size",
        type=float,
        default=None,
        help="Title font size. Overrides --font_size.",
    )
    parser.add_argument(
        "--axis_label_font_size",
        type=float,
        default=None,
        help=(
            "Backward-compatible common size for both axis labels. "
            "Used only when the corresponding x/y option is not supplied."
        ),
    )
    parser.add_argument(
        "--x_label_font_size",
        type=float,
        default=None,
        help="X-axis label font size. Overrides --axis_label_font_size and --font_size.",
    )
    parser.add_argument(
        "--y_label_font_size",
        type=float,
        default=None,
        help="Y-axis label font size. Overrides --axis_label_font_size and --font_size.",
    )
    parser.add_argument(
        "--tick_font_size",
        type=float,
        default=None,
        help="X- and y-axis tick-label font size. Overrides --font_size.",
    )
    parser.add_argument(
        "--annotation_font_size",
        type=float,
        default=None,
        help="Correlation annotation font size. Overrides --font_size.",
    )
    parser.add_argument(
        "--legend_font_size",
        type=float,
        default=None,
        help="Legend font size. Overrides --font_size.",
    )
    parser.add_argument(
        "--title_pad",
        type=float,
        default=8.0,
        help="Padding between the title and axes, in points.",
    )
    parser.add_argument("--legend_location", default="lower right")
    parser.add_argument("--show_legend", action="store_true", default=True)
    parser.add_argument("--no_legend", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.no_legend:
        args.show_legend = False

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pair_df = standardize_dataframe(args)
    pair_df = add_oracle_and_degradation(pair_df, args.oracle_mode)
    mask_transfer = build_unique_mask_transfer_table(pair_df)
    binned = build_binned_statistics(mask_transfer, args.n_bins)

    rho, p_s, n = safe_spearman(
        mask_transfer["frag_distance"], mask_transfer["degradation"]
    )
    r_value, p_p, _ = safe_pearson(
        mask_transfer["frag_distance"], mask_transfer["degradation"]
    )

    bin_rho, bin_p_s, bin_n = safe_spearman(
        binned["mean_distance"], binned["mean_degradation"]
    )
    bin_r, bin_p_p, _ = safe_pearson(
        binned["mean_distance"], binned["mean_degradation"]
    )

    summary = pd.DataFrame([
        {
            "analysis_unit": "evaluation_language_x_unique_physical_mask",
            "distance_definition": "nearest calibration language supplying mask",
            "n": n,
            "n_eval_languages": int(mask_transfer["eval_lang"].nunique()),
            "n_unique_masks": int(mask_transfer["mask_id"].nunique()),
            "spearman_rho": rho,
            "spearman_p": p_s,
            "pearson_r": r_value,
            "pearson_p": p_p,
        },
        {
            "analysis_unit": "equal_frequency_distance_bin_means",
            "distance_definition": "mean nearest-mask distance within bin",
            "n": bin_n,
            "n_eval_languages": np.nan,
            "n_unique_masks": np.nan,
            "spearman_rho": bin_rho,
            "spearman_p": bin_p_s,
            "pearson_r": bin_r,
            "pearson_p": bin_p_p,
        },
    ])

    write_tsv(out_dir / "unique_mask_transfer_statistics.tsv", mask_transfer)
    write_tsv(out_dir / "fragmentation_transfer_binned_statistics.tsv", binned)
    write_tsv(out_dir / "fragmentation_transfer_validation_summary.tsv", summary)

    make_figure(mask_transfer, binned, out_dir, args.metric_name, args)

    print("[done] unique-mask correlation")
    print(f"  Spearman rho={rho:.4f}, p={p_s:.6g}, n={n}")
    print(f"  Pearson  r={r_value:.4f}, p={p_p:.6g}, n={n}")
    print("[done] wrote")
    print(f"  {out_dir / 'fragmentation_transfer_validation.pdf'}")
    print(f"  {out_dir / 'fragmentation_transfer_validation.png'}")
    print(f"  {out_dir / 'unique_mask_transfer_statistics.tsv'}")
    print(f"  {out_dir / 'fragmentation_transfer_validation_summary.tsv'}")
    print(f"  {out_dir / 'fragmentation_transfer_binned_statistics.tsv'}")


if __name__ == "__main__":
    main()