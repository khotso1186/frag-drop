#!/usr/bin/env python3
"""Defensive validation figure for fragmentation-indexed decoder-mask transfer.

The script performs leave-one-language-out donor retrieval over a cross-language
mask-transfer table and produces a reviewer-facing three-panel figure:

(A) mean transfer degradation for fragmentation retrieval and plausible controls;
(B) paired per-language improvement over the strongest non-fragmentation control;
(C) residual fragmentation-distance association after adjusting for available
    confounders such as source-token length, full-depth quality, script, and family.

Required information (column aliases are accepted):
  evaluation language, donor/calibration language, donor mask, transferred score,
  full-depth evaluation score, evaluation fragmentation, donor fragmentation.

Optional columns enable stronger controls:
  evaluation/donor mean source tokens, source words, vocabulary coverage,
  script, language family, and donor calibration retention.

The eight paper-table languages are excluded from both evaluation and donor roles
by default, preventing leakage from the headline evaluation table.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError as exc:
    raise SystemExit("scipy is required: pip install scipy") from exc


DEFAULT_EXCLUDE = (
    "sat_Olck,tzm_Tfng,mal_Mlym,pol_Latn,fin_Latn,cat_Latn,hat_Latn,ind_Latn"
)

ALIASES: Dict[str, Sequence[str]] = {
    "eval_lang": ("eval_lang", "evaluation_language", "target_source_lang", "recipient_lang", "test_lang", "language"),
    "donor_lang": ("donor_lang", "calibration_language", "source_lang", "mask_language", "train_lang"),
    "mask": ("mask", "donor_mask", "drop_mask", "dropped_layers", "layer_mask"),
    "score": ("score", "transfer_score", "chrf", "bleu", "metric_score", "pruned_score"),
    "retention": ("retention", "bleu_retention", "chrf_retention", "score_retention", "metric_retention"),
    "full_score": ("full_score", "full_depth_score", "baseline_score", "oracle_full_score", "reference_score"),
    "eval_frag": ("eval_frag", "evaluation_fragmentation", "recipient_frag", "test_frag", "frag_eval", "fragmentation_eval"),
    "donor_frag": ("donor_frag", "donor_fragmentation", "calibration_frag", "source_frag", "frag_donor", "fragmentation_donor"),
    "eval_tokens": ("eval_tokens", "eval_mean_tokens", "evaluation_mean_tokens", "recipient_tokens", "source_tokens_eval", "mean_source_tokens_eval"),
    "donor_tokens": ("donor_tokens", "donor_mean_tokens", "calibration_mean_tokens", "source_tokens_donor", "mean_source_tokens_donor"),
    "eval_words": ("eval_words", "eval_mean_words", "evaluation_mean_words", "mean_source_words_eval"),
    "donor_words": ("donor_words", "donor_mean_words", "calibration_mean_words", "mean_source_words_donor"),
    "eval_vocab": ("eval_vocab", "eval_vocab_coverage", "evaluation_vocab_coverage", "vocab_coverage_eval"),
    "donor_vocab": ("donor_vocab", "donor_vocab_coverage", "calibration_vocab_coverage", "vocab_coverage_donor"),
    "eval_script": ("eval_script", "evaluation_script", "recipient_script", "script_eval"),
    "donor_script": ("donor_script", "calibration_script", "source_script", "script_donor"),
    "eval_family": ("eval_family", "evaluation_family", "recipient_family", "family_eval"),
    "donor_family": ("donor_family", "calibration_family", "source_family", "family_donor"),
    "donor_cal_retention": ("donor_cal_retention", "calibration_retention", "donor_quality_retention", "donor_self_retention"),
}


@dataclass(frozen=True)
class RetrievalResult:
    method: str
    eval_lang: str
    donor_lang: str
    mask: str
    degradation: float
    retention: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--input", required=True, type=Path, help="Cross-language transfer TSV/CSV.")
    p.add_argument("--output_dir", type=Path, required=True)
    p.add_argument("--score_col", default=None, help="Explicit transferred-score or retention column; aliases used otherwise.")
    p.add_argument("--retention_col", default=None, help="Explicit retention column, e.g. bleu_retention. Values may be fractions or percentages.")
    p.add_argument("--metric_name", default="ChrF++")
    p.add_argument("--exclude_languages", default=DEFAULT_EXCLUDE,
                   help="Comma-separated languages excluded from evaluation and donor roles.")
    p.add_argument("--random_repeats", type=int, default=2000)
    p.add_argument("--bootstrap_repeats", type=int, default=4000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--font_size", type=float, default=9.0)
    p.add_argument("--fig_width", type=float, default=7.2)
    p.add_argument("--fig_height", type=float, default=2.65)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--title", default="")
    return p.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep)
    if df.empty:
        raise ValueError(f"Input table is empty: {path}")
    return df


def normalized(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.strip().lower()).strip("_")


def resolve_columns(
    df: pd.DataFrame,
    explicit_score: Optional[str],
    explicit_retention: Optional[str] = None,
) -> Dict[str, str]:
    """Resolve flexible input schemas.

    Two score schemas are supported:
      1. A direct retention column such as ``bleu_retention``; or
      2. A transferred score plus its corresponding full-depth score.

    Direct retention may be encoded either as a fraction in [0, 1] or as a
    percentage in [0, 100].
    """
    norm_to_original = {normalized(c): c for c in df.columns}
    resolved: Dict[str, str] = {}

    for canonical, aliases in ALIASES.items():
        candidates = list(aliases)
        if canonical == "score" and explicit_score:
            candidates.insert(0, explicit_score)
        if canonical == "retention" and explicit_retention:
            candidates.insert(0, explicit_retention)
        for alias in candidates:
            key = normalized(alias)
            if key in norm_to_original:
                resolved[canonical] = norm_to_original[key]
                break

    base_required = {"eval_lang", "donor_lang", "mask", "eval_frag", "donor_frag"}
    missing = sorted(base_required - set(resolved))

    has_direct_retention = "retention" in resolved
    has_raw_scores = "score" in resolved and "full_score" in resolved
    if not has_direct_retention and not has_raw_scores:
        missing.append("retention OR (score + full_score)")

    if missing:
        lines = []
        for m in missing:
            if m in ALIASES:
                lines.append(f"  {m}: one of {ALIASES[m]}")
            else:
                lines.append(
                    "  score information: provide a direct retention column "
                    f"from {ALIASES['retention']}, or both score {ALIASES['score']} "
                    f"and full_score {ALIASES['full_score']}"
                )
        raise ValueError(
            "Missing required columns:\n" + "\n".join(lines) +
            f"\nAvailable columns: {list(df.columns)}"
        )
    return resolved


def standardize(df: pd.DataFrame, cols: Dict[str, str]) -> pd.DataFrame:
    out = pd.DataFrame({k: df[v] for k, v in cols.items()})
    for c in ("score", "full_score", "retention", "eval_frag", "donor_frag",
              "eval_tokens", "donor_tokens", "eval_words", "donor_words",
              "eval_vocab", "donor_vocab", "donor_cal_retention"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    out["eval_lang"] = out["eval_lang"].astype(str)
    out["donor_lang"] = out["donor_lang"].astype(str)
    out["mask"] = out["mask"].astype(str)
    out = out.dropna(subset=["eval_frag", "donor_frag"]).copy()

    if "retention" in out:
        out = out.dropna(subset=["retention"]).copy()
        # Accept either fractions (e.g., 0.954) or percentages (e.g., 95.4).
        finite = out["retention"].replace([np.inf, -np.inf], np.nan).dropna()
        if finite.empty:
            raise ValueError("The resolved retention column contains no finite values.")
        if finite.median() > 1.5:
            out["retention"] = out["retention"] / 100.0
    else:
        out = out.dropna(subset=["score", "full_score"]).copy()
        out = out[out["full_score"] > 0].copy()
        out["retention"] = out["score"] / out["full_score"]

    out = out[np.isfinite(out["retention"])].copy()
    if out.empty:
        raise ValueError("No valid rows remain after constructing retention.")
    out["degradation"] = 1.0 - out["retention"]
    out["frag_distance"] = (out["eval_frag"] - out["donor_frag"]).abs()
    for lhs, rhs, name in (
        ("eval_tokens", "donor_tokens", "token_distance"),
        ("eval_words", "donor_words", "word_distance"),
        ("eval_vocab", "donor_vocab", "vocab_distance"),
    ):
        if lhs in out and rhs in out:
            out[name] = (out[lhs] - out[rhs]).abs()
    if "eval_script" in out and "donor_script" in out:
        out["script_mismatch"] = (out["eval_script"].astype(str) != out["donor_script"].astype(str)).astype(float)
    if "eval_family" in out and "donor_family" in out:
        out["family_mismatch"] = (out["eval_family"].astype(str) != out["donor_family"].astype(str)).astype(float)
    if "full_score" in out:
        donor_full = out.groupby("donor_lang")["full_score"].transform("median")
        out["full_score_distance"] = (out["full_score"] - donor_full).abs()
    return out


def best_row(group: pd.DataFrame, key: str, rng: np.random.Generator) -> pd.Series:
    m = group[key].min()
    candidates = group[np.isclose(group[key], m, equal_nan=False)]
    if "donor_cal_retention" in candidates and candidates["donor_cal_retention"].notna().any():
        candidates = candidates[candidates["donor_cal_retention"] == candidates["donor_cal_retention"].max()]
    return candidates.sort_values(["donor_lang", "mask"]).iloc[0]


def global_best_mask(train: pd.DataFrame) -> str:
    return (train.groupby("mask", as_index=False)["retention"].mean()
                 .sort_values(["retention", "mask"], ascending=[False, True]).iloc[0]["mask"])


def retrieve_all(df: pd.DataFrame, repeats: int, rng: np.random.Generator) -> pd.DataFrame:
    records: List[RetrievalResult] = []
    eval_langs = sorted(df["eval_lang"].unique())
    optional = []
    if "token_distance" in df: optional.append(("Nearest source-token length", "token_distance"))
    if "word_distance" in df: optional.append(("Nearest source-word length", "word_distance"))
    if "vocab_distance" in df: optional.append(("Nearest vocabulary coverage", "vocab_distance"))
    if "script_mismatch" in df: optional.append(("Same script", "script_mismatch"))
    if "family_mismatch" in df: optional.append(("Same family", "family_mismatch"))

    for ev in eval_langs:
        g = df[df["eval_lang"] == ev].copy()
        g = g[g["donor_lang"] != ev]
        if g.empty:
            continue
        train = df[(df["eval_lang"] != ev) & (df["donor_lang"] != ev)]

        choices: List[Tuple[str, pd.Series]] = [("Nearest fragmentation", best_row(g, "frag_distance", rng))]
        for method, key in optional:
            choices.append((method, best_row(g, key, rng)))

        if not train.empty:
            gm = global_best_mask(train)
            gg = g[g["mask"] == gm]
            if not gg.empty:
                choices.append(("Globally best mask", gg.sort_values(["degradation", "donor_lang"]).iloc[0]))

        # Random donor is averaged over repeats for each evaluation language.
        idx = rng.integers(0, len(g), size=repeats)
        rand = g.iloc[idx]
        records.append(RetrievalResult("Random donor", ev, "<random>", "<random>",
                                       float(rand["degradation"].mean()), float(rand["retention"].mean())))
        for method, row in choices:
            records.append(RetrievalResult(method, ev, str(row["donor_lang"]), str(row["mask"]),
                                           float(row["degradation"]), float(row["retention"])))
    return pd.DataFrame([r.__dict__ for r in records])


def bootstrap_mean_ci(values: np.ndarray, repeats: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    values = values[np.isfinite(values)]
    mean = float(values.mean())
    if len(values) < 2:
        return mean, mean, mean
    draws = rng.choice(values, size=(repeats, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return mean, float(lo), float(hi)


def residualized_analysis(df: pd.DataFrame) -> Dict[str, object]:
    confounders = [c for c in ("token_distance", "word_distance", "vocab_distance",
                                "full_score_distance", "script_mismatch", "family_mismatch") if c in df]
    use = df[["eval_lang", "frag_distance", "degradation"] + confounders].dropna().copy()
    if len(use) < max(12, len(confounders) + 5):
        return {"available": False, "reason": "too few complete rows"}

    Xc = np.ones((len(use), 1 + len(confounders)))
    if confounders:
        raw = use[confounders].to_numpy(float)
        scale = raw.std(axis=0)
        scale[scale == 0] = 1.0
        Xc[:, 1:] = (raw - raw.mean(axis=0)) / scale
    y = use["degradation"].to_numpy(float)
    x = use["frag_distance"].to_numpy(float)
    y_resid = y - Xc @ np.linalg.lstsq(Xc, y, rcond=None)[0]
    x_resid = x - Xc @ np.linalg.lstsq(Xc, x, rcond=None)[0]
    slope, intercept, r, p, _ = stats.linregress(x_resid, y_resid)
    return {"available": True, "data": use, "x": x_resid, "y": y_resid,
            "slope": float(slope), "intercept": float(intercept), "r": float(r),
            "p": float(p), "confounders": confounders}


def plot_figure(results: pd.DataFrame, raw: pd.DataFrame, args: argparse.Namespace,
                rng: np.random.Generator) -> Dict[str, object]:
    plt.rcParams.update({
        "font.size": args.font_size,
        "axes.labelsize": args.font_size,
        "xtick.labelsize": args.font_size - 0.5,
        "ytick.labelsize": args.font_size - 0.5,
        "legend.fontsize": args.font_size - 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 3, figsize=(args.fig_width, args.fig_height), constrained_layout=True)
    if args.title:
        fig.suptitle(args.title)

    # Panel A: baseline comparison.
    preferred_order = ["Nearest fragmentation", "Nearest source-token length", "Nearest source-word length",
                       "Nearest vocabulary coverage", "Same family", "Same script",
                       "Globally best mask", "Random donor"]
    methods = [m for m in preferred_order if m in set(results["method"])]
    summary = []
    for m in methods:
        vals = results.loc[results.method == m, "degradation"].to_numpy(float) * 100
        mean, lo, hi = bootstrap_mean_ci(vals, args.bootstrap_repeats, rng)
        summary.append((m, mean, lo, hi, len(vals)))
    sdf = pd.DataFrame(summary, columns=["method", "mean", "lo", "hi", "n"])
    x = np.arange(len(sdf))
    axes[0].bar(x, sdf["mean"], yerr=[sdf["mean"] - sdf["lo"], sdf["hi"] - sdf["mean"]],
                capsize=2.5, linewidth=0.7, edgecolor="black")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace("Nearest ", "Nearest\n").replace("Globally ", "Global\n") for m in sdf.method],
                            rotation=35, ha="right")
    axes[0].set_ylabel(f"{args.metric_name} retention loss (pp) ↓")
    axes[0].set_title("(a) Retrieval controls", loc="left", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: paired language-level difference against strongest non-fragmentation control.
    wide = results.pivot(index="eval_lang", columns="method", values="degradation")
    candidates = [m for m in methods if m != "Nearest fragmentation"]
    if candidates and "Nearest fragmentation" in wide:
        control_means = wide[candidates].mean().sort_values()
        control = control_means.index[0]
        delta = (wide[control] - wide["Nearest fragmentation"]) * 100
        delta = delta.dropna().sort_values()
        y = np.arange(len(delta))
        axes[1].barh(y, delta.values, edgecolor="black", linewidth=0.5)
        axes[1].axvline(0, color="black", linewidth=0.8)
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(delta.index)
        axes[1].set_xlabel("Fragmentation gain (pp) →")
        wins = int((delta > 0).sum())
        axes[1].set_title(f"(b) Paired vs. {control}\nWins: {wins}/{len(delta)}", loc="left", fontweight="bold")
        axes[1].grid(axis="x", alpha=0.25)
    else:
        control = None
        delta = pd.Series(dtype=float)
        axes[1].text(0.5, 0.5, "No non-fragmentation\ncontrol available", ha="center", va="center",
                     transform=axes[1].transAxes)
        axes[1].set_axis_off()

    # Panel C: confounder-adjusted association.
    residual = residualized_analysis(raw)
    if residual["available"]:
        xr = np.asarray(residual["x"])
        yr = np.asarray(residual["y"]) * 100
        axes[2].scatter(xr, yr, s=13, alpha=0.55, edgecolors="none")
        xx = np.linspace(xr.min(), xr.max(), 100)
        axes[2].plot(xx, (residual["intercept"] + residual["slope"] * xx) * 100, linewidth=1.4)
        axes[2].set_xlabel("Residual fragmentation distance")
        axes[2].set_ylabel("Residual retention loss (pp)")
        ptxt = "<0.001" if residual["p"] < 0.001 else f"={residual['p']:.3f}"
        axes[2].set_title(f"(c) Adjusted association\n$r$={residual['r']:.2f}, $p${ptxt}", loc="left", fontweight="bold")
        axes[2].grid(alpha=0.25)
    else:
        axes[2].text(0.5, 0.5, "Insufficient optional metadata\nfor adjusted analysis", ha="center", va="center",
                     transform=axes[2].transAxes)
        axes[2].set_axis_off()

    for ax in axes:
        if ax.axison:
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    out_pdf = args.output_dir / "fragmentation_transfer_defensive_validation.pdf"
    out_png = args.output_dir / "fragmentation_transfer_defensive_validation.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)

    return {
        "comparison_summary": sdf,
        "paired_control": control,
        "paired_delta": delta,
        "residual": residual,
        "pdf": str(out_pdf),
        "png": str(out_png),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    original = read_table(args.input)
    cols = resolve_columns(original, args.score_col, args.retention_col)
    data = standardize(original, cols)
    excluded = {x.strip() for x in args.exclude_languages.split(",") if x.strip()}
    if excluded:
        data = data[(~data.eval_lang.isin(excluded)) & (~data.donor_lang.isin(excluded))].copy()
    if data.empty:
        raise ValueError("No rows remain after filtering excluded languages.")

    results = retrieve_all(data, args.random_repeats, rng)
    if results.empty:
        raise ValueError("No valid leave-one-language-out retrieval results could be constructed.")
    plotted = plot_figure(results, data, args, rng)

    results.to_csv(args.output_dir / "retrieval_method_language_results.tsv", sep="\t", index=False)
    plotted["comparison_summary"].to_csv(args.output_dir / "retrieval_method_summary.tsv", sep="\t", index=False)
    if len(plotted["paired_delta"]):
        plotted["paired_delta"].rename("fragmentation_gain_pp").to_csv(
            args.output_dir / "fragmentation_paired_gains.tsv", sep="\t", header=True)

    residual = plotted["residual"]
    report = {
        "input": str(args.input),
        "resolved_columns": cols,
        "excluded_languages": sorted(excluded),
        "n_transfer_rows": int(len(data)),
        "n_evaluation_languages": int(data.eval_lang.nunique()),
        "n_donor_languages": int(data.donor_lang.nunique()),
        "paired_control": plotted["paired_control"],
        "adjusted_analysis": ({
            "available": True,
            "confounders": residual["confounders"],
            "r": residual["r"],
            "p": residual["p"],
            "slope": residual["slope"],
        } if residual["available"] else residual),
        "outputs": {"pdf": plotted["pdf"], "png": plotted["png"]},
    }
    (args.output_dir / "fragmentation_transfer_defense_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
