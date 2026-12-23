#!/usr/bin/env python3
"""
scripts/plot_zero_shot_seq2seq_efficiency.py
============================================

Plot zero-shot seq2seq quality/efficiency tradeoffs from JSON/CSV outputs
written by evaluate_hf_seq2seq_zero_shot.py.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--output_dir", default="")
    p.add_argument("--reference_strategy", default="full_depth")
    p.add_argument("--metric", default="chrf", choices=["chrf", "bleu"])
    return p.parse_args()


def load_records(eval_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(eval_dir.glob("*_scores.json")):
        with open(p, "r", encoding="utf-8") as f:
            r = json.load(f)
        flat = {k: v for k, v in r.items() if isinstance(v, (str, int, float, bool)) or v is None}
        rows.append(flat)
    if not rows:
        csvs = sorted(eval_dir.glob("eval_summary_seed*.csv"))
        if csvs:
            return pd.read_csv(csvs[-1])
        raise FileNotFoundError(f"No *_scores.json or eval_summary_seed*.csv found in {eval_dir}")
    return pd.DataFrame(rows)


def save_bar(df, x, y, title, ylabel, out):
    plt.figure(figsize=(max(6, 1.2 * len(df)), 3.6))
    plt.bar(df[x].astype(str), df[y])
    plt.xticks(rotation=25, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=300)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


def save_scatter(df, x, y, title, xlabel, ylabel, out, ref=None):
    plt.figure(figsize=(5.0, 3.8))
    for _, r in df.iterrows():
        plt.scatter(r[x], r[y], s=55)
        plt.annotate(str(r["strategy"]), (r[x], r[y]), xytext=(4, 4), textcoords="offset points", fontsize=8)
    if ref is not None:
        plt.axhline(ref, linestyle=":", linewidth=1)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out.with_suffix(".png"), dpi=300)
    plt.savefig(out.with_suffix(".pdf"))
    plt.close()


def main():
    args = parse_args()
    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.output_dir) if args.output_dir else eval_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_records(eval_dir)
    df = df.sort_values("strategy")
    df.to_csv(out_dir / "zero_shot_seq2seq_efficiency_summary.csv", index=False)

    metric = args.metric
    ref_rows = df[df["strategy"] == args.reference_strategy]
    ref_metric = float(ref_rows[metric].iloc[0]) if len(ref_rows) else None

    columns = {
        "overall_examples_per_second": "Overall examples / sec",
        "actual_inference_time_sec": "Inference time (s)",
        "mean_generated_tokens_per_example": "Generated tokens / example",
        "mean_active_encoder_layers": "Active encoder layers",
        "mean_active_decoder_layers": "Active decoder layers",
        "estimated_overall_flops_saved_frac": "Estimated overall FLOPs saved",
        "peak_gpu_allocated_mb": "Peak GPU memory (MB)",
    }
    for col, label in columns.items():
        if col in df.columns:
            save_bar(df, "strategy", col, col, label, out_dir / f"{col}_by_strategy")

    if "overall_examples_per_second" in df.columns:
        save_scatter(
            df,
            "overall_examples_per_second",
            metric,
            f"{metric.upper()} vs throughput",
            "Overall examples / sec",
            metric.upper(),
            out_dir / f"{metric}_vs_throughput",
            ref=ref_metric,
        )

    if "estimated_overall_flops_saved_frac" in df.columns:
        save_scatter(
            df,
            "estimated_overall_flops_saved_frac",
            metric,
            f"{metric.upper()} vs estimated FLOPs saved",
            "Estimated overall FLOPs saved fraction",
            metric.upper(),
            out_dir / f"{metric}_vs_flops_saved",
            ref=ref_metric,
        )

    if ref_metric is not None:
        df[f"delta_{metric}_vs_ref_plot"] = df[metric] - ref_metric
        if "estimated_overall_flops_saved_frac" in df.columns:
            save_scatter(
                df,
                "estimated_overall_flops_saved_frac",
                f"delta_{metric}_vs_ref_plot",
                f"Δ{metric.upper()} vs estimated FLOPs saved",
                "Estimated overall FLOPs saved fraction",
                f"Δ{metric.upper()} vs {args.reference_strategy}",
                out_dir / f"delta_{metric}_vs_flops_saved",
            )

    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()
