#!/usr/bin/env python3
"""
End-to-end multilingual decoder-mask sweep for MORPH-DROP analysis.

The experiment fixes a decoder budget (e.g. drop 3 of 12 layers), evaluates
many legal masks for every language, and produces:
  * every mask/language result,
  * each language's empirical best mask,
  * the best single global mask,
  * MORPH-DROP regret and mask overlap relative to the empirical optimum,
  * fragmentation and optional stabilization-depth diagnostics,
  * publication-ready CSV/JSON/PDF/PNG outputs.

The worker calls evaluate_hf_seq2seq_zero_shot.py in a fresh subprocess per
mask.  This is deliberate: static physical pruning is irreversible within a
model instance, and fresh processes prevent CUDA allocator/model-state leakage
between masks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint_dir", required=True, help="Raw HF seq2seq checkpoint directory.")
    p.add_argument("--languages_csv", required=True,
                   help="CSV with source_lang,test_file,lang_pair and optional target_lang, raw_fragmentation_rate, premium_corpus, or fragmentation_rate. The resolved fragmentation_rate is effective fragmentation = raw fragmentation × corpus tokenization premium.")
    p.add_argument("--output_dir", default="mask_sweep_results")
    p.add_argument("--evaluator", default="", help="Path to evaluate_hf_seq2seq_zero_shot.py; defaults to this script directory.")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--backbone", default="nllb-600m")
    p.add_argument("--model_family", default="nllb", choices=["auto", "nllb", "m2m100", "mbart", "mt5", "t5"])
    p.add_argument("--dataset", default="jw300", choices=["jw300", "flores200"])
    p.add_argument("--context_len", type=int, default=1)
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--eval_max_examples", type=int, default=0,
                   help="0 evaluates the full file; use a smaller number for a preliminary sweep.")
    p.add_argument("--profile_warmup_batches", type=int, default=2)
    p.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--force_cpu", action="store_true")

    p.add_argument("--n_decoder_layers", type=int, default=12)
    p.add_argument("--drop_layers", type=int, default=3)
    p.add_argument("--protect_first_n", type=int, default=2)
    p.add_argument("--protect_last_n", type=int, default=1)
    p.add_argument("--candidate_start_frac", type=float, default=0.50)
    p.add_argument("--candidate_layers", default="",
                   help="Optional explicit 1-indexed legal layer list, e.g. 7,8,9,10,11.")
    p.add_argument("--sweep", default="exhaustive", choices=["exhaustive", "sample"])
    p.add_argument("--max_masks", type=int, default=100)
    p.add_argument("--include_masks", default="",
                   help="Semicolon-separated masks always included, e.g. '8,9,10;7,9,11'.")
    p.add_argument("--global_fixed_mask", default="8,9,10",
                   help="1-indexed manual fixed baseline. Used when --global_mask_selector=manual.")
    p.add_argument("--global_mask_selector", default="manual",
                   choices=["manual", "empirical", "angular"],
                   help=("How to choose the global comparison mask: manual uses --global_fixed_mask; "
                         "empirical selects the best mean development-set utility from the sweep; "
                         "angular uses a multilingual Gromov angular-distance calibration."))
    p.add_argument("--global_angular_mask_path", default="",
                   help="Optional precomputed global-angular JSON. If absent with selector=angular, it is generated automatically.")
    p.add_argument("--global_angular_calibrator", default="",
                   help="Path to calibrate_global_angular_blockdrop.py; defaults to this script directory.")
    p.add_argument("--angular_max_samples_per_language", type=int, default=256)
    p.add_argument("--angular_batch_size", type=int, default=8)
    p.add_argument("--angular_max_source_length", type=int, default=256)
    p.add_argument("--angular_max_target_length", type=int, default=128)
    p.add_argument("--angular_token_position", default="mean", choices=["mean", "last_nonpad"])
    p.add_argument("--angular_aggregation", default="macro_mean", choices=["macro_mean", "macro_median"])
    p.add_argument("--morphdrop_mask_path", default="",
                   help="Premium MORPH-DROP JSON. Existing masks are matched to sweep results.")
    p.add_argument("--layer_curves_path", default="",
                   help="Optional TSV/CSV containing language and stabilization-depth columns.")
    p.add_argument("--fragmentation_max_examples", type=int, default=1000,
                   help="Maximum parallel examples used to estimate raw fragmentation and corpus tokenization premium.")
    p.add_argument("--fragmentation_max_length", type=int, default=512,
                   help="Maximum source/target tokenization length used for fragmentation statistics.")
    p.add_argument("--no_auto_fragmentation", action="store_true",
                   help="Do not compute missing effective fragmentation statistics from the checkpoint tokenizer.")

    p.add_argument("--length_penalty", type=float, default=0.10,
                   help="Utility penalty per percentage point of positive output-length inflation.")
    p.add_argument("--memory_weight", type=float, default=0.05,
                   help="Utility reward per percentage point of activation-memory reduction.")
    p.add_argument("--min_bleu_retention", type=float, default=0.0,
                   help="Optional feasibility threshold in percent; 0 disables it.")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--keep_worker_outputs", action="store_true")
    p.add_argument("--verbose_workers", action="store_true")

    # Calibration-time reporting
    p.add_argument(
        "--timing_bootstrap_samples",
        type=int,
        default=10000,
        help="Bootstrap resamples used for the 95%% CI of mean calibration time.",
    )
    p.add_argument(
        "--timing_confidence",
        type=float,
        default=0.95,
        help="Confidence level used for calibration-time intervals.",
    )
    return p.parse_args()


def parse_mask(text: str) -> tuple[int, ...]:
    if not str(text).strip():
        return tuple()
    return tuple(sorted({int(x.strip()) for x in str(text).split(",") if x.strip()}))


def mask_id(mask: Iterable[int]) -> str:
    return "L" + "-".join(str(x) for x in mask)


def mask_json(mask: Iterable[int], lang: str, n_layers: int, args: argparse.Namespace) -> dict[str, Any]:
    mask = list(mask)
    return {
        "method": "Controlled Decoder Mask Sweep",
        "description": "One-language, one-mask artifact generated by run_multilingual_mask_sweep.py.",
        "n_layers": n_layers,
        "indexing": "1-indexed",
        "target_keep_frac": (n_layers - len(mask)) / n_layers,
        "actual_mean_keep_frac": (n_layers - len(mask)) / n_layers,
        "protected": {"first_n": args.protect_first_n, "last_n": args.protect_last_n},
        "candidate_layers": legal_layers(args),
        "policy": "controlled_mask_sweep",
        "language_masks": {lang: mask},
        "language_stats": {lang: {"drop_count": len(mask), "keep_count": n_layers - len(mask)}},
    }


def legal_layers(args: argparse.Namespace) -> list[int]:
    if args.candidate_layers.strip():
        layers = list(parse_mask(args.candidate_layers))
    else:
        first_legal = max(
            1 + int(args.protect_first_n),
            1 + int(math.floor(args.candidate_start_frac * args.n_decoder_layers)),
        )
        last_legal = args.n_decoder_layers - int(args.protect_last_n)
        layers = list(range(first_legal, last_legal + 1)) if last_legal >= first_legal else []
    protected_low = set(range(1, args.protect_first_n + 1))
    protected_high = set(range(args.n_decoder_layers - args.protect_last_n + 1, args.n_decoder_layers + 1))
    layers = sorted({x for x in layers if 1 <= x <= args.n_decoder_layers and x not in protected_low | protected_high})
    if len(layers) < args.drop_layers:
        raise ValueError(f"Only {len(layers)} legal layers {layers}, cannot drop {args.drop_layers}.")
    return layers


def enumerate_masks(args: argparse.Namespace) -> list[tuple[int, ...]]:
    legal = legal_layers(args)
    all_masks = list(itertools.combinations(legal, args.drop_layers))
    rng = random.Random(args.seed)
    if args.sweep == "sample" and len(all_masks) > args.max_masks:
        masks = rng.sample(all_masks, args.max_masks)
    else:
        masks = all_masks[:args.max_masks] if args.max_masks > 0 else all_masks
    for item in args.include_masks.split(";"):
        m = parse_mask(item)
        if m:
            if len(m) != args.drop_layers or not set(m).issubset(legal):
                raise ValueError(f"Included mask {m} is invalid; legal={legal}, drop_layers={args.drop_layers}.")
            masks.append(m)
    fixed = parse_mask(args.global_fixed_mask)
    if fixed:
        if len(fixed) != args.drop_layers or not set(fixed).issubset(legal):
            raise ValueError(f"Global fixed mask {fixed} is invalid; legal={legal}.")
        masks.append(fixed)
    return sorted(set(tuple(sorted(m)) for m in masks))



def read_global_angular_mask(path: Path) -> tuple[int, ...]:
    """Read a 1-indexed decoder block from a global-angular calibration JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = [
        payload.get("global_mask"),
        payload.get("masks", {}).get("decoder") if isinstance(payload.get("masks"), dict) else None,
        payload.get("stacks", {}).get("decoder", {}).get("skip_layers")
        if isinstance(payload.get("stacks"), dict) else None,
    ]
    for value in candidates:
        if value:
            return tuple(sorted(int(x) for x in value))
    raise ValueError(f"No decoder/global mask found in angular JSON: {path}")


def resolve_global_angular_mask(
    args: argparse.Namespace,
    out: Path,
    checkpoint: Path,
) -> tuple[tuple[int, ...], Path]:
    """Load or automatically calibrate the multilingual Gromov global mask."""
    if args.global_angular_mask_path:
        mask_path = Path(args.global_angular_mask_path).resolve()
        if not mask_path.exists():
            raise FileNotFoundError(mask_path)
    else:
        mask_path = out / "global_gromov_angular_mask.json"

    if not mask_path.exists() or not args.resume:
        calibrator = (
            Path(args.global_angular_calibrator).resolve()
            if args.global_angular_calibrator
            else Path(__file__).with_name("calibrate_global_angular_blockdrop.py").resolve()
        )
        if not calibrator.exists():
            raise FileNotFoundError(
                f"Global angular calibrator not found: {calibrator}. "
                "Place calibrate_global_angular_blockdrop.py beside this sweep script "
                "or pass --global_angular_calibrator."
            )
        cmd = [
            args.python, str(calibrator),
            "--model_name_or_path", str(checkpoint),
            "--languages_csv", str(Path(args.languages_csv).resolve()),
            "--output", str(mask_path),
            "--model_family", args.model_family,
            "--drop_layers", str(args.drop_layers),
            "--protect_first_n", str(args.protect_first_n),
            "--protect_last_n", str(args.protect_last_n),
            "--candidate_start_frac", str(args.candidate_start_frac),
            "--max_samples_per_language", str(args.angular_max_samples_per_language),
            "--batch_size", str(args.angular_batch_size),
            "--max_source_length", str(args.angular_max_source_length),
            "--max_target_length", str(args.angular_max_target_length),
            "--token_position", args.angular_token_position,
            "--aggregation", args.angular_aggregation,
            "--torch_dtype", args.torch_dtype,
            "--seed", str(args.seed),
            "--local_files_only",
        ]
        if args.candidate_layers.strip():
            cmd += ["--candidate_layers", args.candidate_layers]
        if args.force_cpu:
            cmd += ["--device", "cpu"]
        print("[mask-sweep] calibrating multilingual Gromov global mask")
        print("[mask-sweep]", " ".join(cmd))
        subprocess.run(cmd, check=True)

    mask = read_global_angular_mask(mask_path)
    legal = set(legal_layers(args))
    if len(mask) != args.drop_layers or not set(mask).issubset(legal):
        raise ValueError(
            f"Angular mask {mask} is incompatible with sweep budget/legal layers: "
            f"drop_layers={args.drop_layers}, legal={sorted(legal)}"
        )
    print(f"[mask-sweep] Gromov global angular mask={mask} from {mask_path}")
    return mask, mask_path


def load_languages(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"source_lang", "test_file", "lang_pair"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"languages_csv is missing columns: {sorted(missing)}")
    if "target_lang" not in df.columns:
        df["target_lang"] = "eng_Latn"

    # ``fragmentation_rate`` remains the canonical downstream field, but it now
    # means effective fragmentation, matching the original MORPH-DROP analysis:
    #     effective_frag = raw_frag * premium_corpus
    # where raw_frag = source subwords / source whitespace words and
    # premium_corpus = source subwords / target subwords on the parallel corpus.
    for col in [
        "raw_fragmentation_rate",
        "premium_corpus",
        "effective_fragmentation_rate",
        "fragmentation_rate",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    for c in ["source_lang", "target_lang", "test_file", "lang_pair"]:
        df[c] = df[c].astype(str)
    return df


def _token_count(tokenizer: Any, texts: list[str], max_length: int, *, target: bool = False) -> int:
    """Count non-special subword IDs for a list of texts in stable batches."""
    total = 0
    batch_size = 128
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        if target:
            try:
                enc = tokenizer(
                    text_target=chunk,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_length,
                    padding=False,
                )
            except (TypeError, ValueError, KeyError):
                # Older tokenizers may not support text_target reliably.
                if hasattr(tokenizer, "as_target_tokenizer"):
                    with tokenizer.as_target_tokenizer():
                        enc = tokenizer(
                            chunk,
                            add_special_tokens=False,
                            truncation=True,
                            max_length=max_length,
                            padding=False,
                        )
                else:
                    enc = tokenizer(
                        chunk,
                        add_special_tokens=False,
                        truncation=True,
                        max_length=max_length,
                        padding=False,
                    )
        else:
            enc = tokenizer(
                chunk,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
                padding=False,
            )
        total += sum(len(ids) for ids in enc["input_ids"])
    return int(total)


def compute_missing_fragmentation(langs: pd.DataFrame, checkpoint: Path, args: argparse.Namespace) -> pd.DataFrame:
    """Resolve effective fragmentation using the original MORPH-DROP formula.

    For each parallel corpus/language:

        raw_frag = source_subword_tokens / source_whitespace_words
        premium_corpus = source_subword_tokens / target_subword_tokens
        effective_frag = raw_frag * premium_corpus

    The downstream ``fragmentation_rate`` column is intentionally overwritten
    with ``effective_frag`` so all correlations, plots, and summaries use the
    same burden definition as the old MORPH-DROP codebase. The three component
    columns are also preserved in ``resolved_languages.csv`` for auditing.
    """
    out = langs.copy()

    # Reconstruct from user-supplied components when possible, even when
    # automatic tokenization is disabled.
    supplied_eff = pd.to_numeric(out["effective_fragmentation_rate"], errors="coerce")
    supplied_raw = pd.to_numeric(out["raw_fragmentation_rate"], errors="coerce")
    supplied_premium = pd.to_numeric(out["premium_corpus"], errors="coerce")
    reconstructed = supplied_raw * supplied_premium
    supplied_eff = supplied_eff.where(supplied_eff.notna(), reconstructed)
    out["effective_fragmentation_rate"] = supplied_eff
    out["fragmentation_rate"] = supplied_eff

    if args.no_auto_fragmentation:
        missing = out["fragmentation_rate"].isna().sum()
        if missing:
            print(f"[warning] {missing} languages have no effective fragmentation; "
                  "provide raw_fragmentation_rate and premium_corpus, or remove --no_auto_fragmentation")
        return out

    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        print(f"[warning] transformers unavailable; cannot auto-compute effective fragmentation: {exc}")
        return out

    tokenizer = AutoTokenizer.from_pretrained(
        str(checkpoint), use_fast=True, local_files_only=True
    )

    for idx, row in out.iterrows():
        # Keep a fully supplied effective value. Otherwise compute all components
        # together from the same parallel sample for internal consistency.
        if pd.notna(out.at[idx, "effective_fragmentation_rate"]):
            print(
                f"[effective-fragmentation] {row['source_lang']}: "
                f"using supplied effective={float(out.at[idx, 'effective_fragmentation_rate']):.4f}"
            )
            continue

        path = Path(str(row["test_file"]))
        if not path.exists():
            print(f"[warning] test file missing; effective fragmentation remains blank: {path}")
            continue

        try:
            frame = pd.read_csv(path, sep="\t")
            if "input" not in frame.columns or "target" not in frame.columns:
                raise ValueError("parallel file must contain both 'input' and 'target' columns")

            pairs = frame[["input", "target"]].dropna().head(args.fragmentation_max_examples)
            src_texts = pairs["input"].astype(str).tolist()
            tgt_texts = pairs["target"].astype(str).tolist()
            if not src_texts:
                raise ValueError("no valid parallel examples")

            if hasattr(tokenizer, "src_lang"):
                tokenizer.src_lang = str(row["source_lang"])
            if hasattr(tokenizer, "tgt_lang"):
                tokenizer.tgt_lang = str(row["target_lang"])

            src_words = sum(max(1, len(text.split())) for text in src_texts)
            src_tokens = _token_count(
                tokenizer, src_texts, args.fragmentation_max_length, target=False
            )
            tgt_tokens = _token_count(
                tokenizer, tgt_texts, args.fragmentation_max_length, target=True
            )

            raw_frag = float(src_tokens / src_words) if src_words else float("nan")
            premium = float(src_tokens / tgt_tokens) if tgt_tokens else float("nan")
            effective = (
                float(raw_frag * premium)
                if np.isfinite(raw_frag) and np.isfinite(premium)
                else float("nan")
            )

            out.at[idx, "raw_fragmentation_rate"] = raw_frag
            out.at[idx, "premium_corpus"] = premium
            out.at[idx, "effective_fragmentation_rate"] = effective
            out.at[idx, "fragmentation_rate"] = effective

            print(
                f"[effective-fragmentation] {row['source_lang']}: "
                f"raw={raw_frag:.4f} premium={premium:.4f} "
                f"effective={effective:.4f} ({len(src_texts)} parallel examples)"
            )
        except Exception as exc:
            print(f"[warning] failed to compute effective fragmentation for {row['source_lang']}: {exc}")

    return out

def ensure_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target.resolve(), target_is_directory=True)


def prepare_runs_roots(out: Path, checkpoint: Path, seed: int, epoch: str) -> tuple[Path, Path]:
    work = out / "_work"
    full_root = work / "runs_full"
    mask_root = work / "runs_mask"
    ensure_link(full_root / "full_depth" / f"seed_{seed}" / epoch, checkpoint)
    ensure_link(mask_root / "morphdrop_premium" / f"seed_{seed}" / epoch, checkpoint)
    return full_root, mask_root


def worker_command(
    args: argparse.Namespace,
    evaluator: Path,
    runs_root: Path,
    lang: pd.Series,
    eval_root: Path,
    mask_path: Path | None,
) -> list[str]:
    cmd = [
        args.python, str(evaluator),
        "--runs_dir", str(runs_root),
        "--backbone", args.backbone,
        "--model_family", args.model_family,
        "--test_file", str(lang.test_file),
        "--source_lang", str(lang.source_lang),
        "--target_lang", str(lang.target_lang),
        "--lang_pair", str(lang.lang_pair),
        "--dataset", args.dataset,
        "--context_len", str(args.context_len),
        "--epoch_subdir", args.epoch_subdir,
        "--seed", str(args.seed),
        "--batch_size", str(args.batch_size),
        "--num_beams", str(args.num_beams),
        "--max_new_tokens", str(args.max_new_tokens),
        "--eval_max_examples", str(args.eval_max_examples),
        "--profile_warmup_batches", str(args.profile_warmup_batches),
        "--torch_dtype", args.torch_dtype,
        "--eval_output_dir", str(eval_root),
        "--morphdrop_execution", "static",
        "--morphdrop_drop_scope", "decoder",
        "--morphdrop_protect_first_n", str(args.protect_first_n),
        "--morphdrop_protect_last_n", str(args.protect_last_n),
        "--morphdrop_candidate_start_frac", str(args.candidate_start_frac),
        "--no_morphdrop_nearest_language_fallback",
        "--num_trials", "0",
    ]
    if args.force_cpu:
        cmd.append("--force_cpu")
    if mask_path is None:
        cmd += ["--reference_strategy", "full_depth"]
    else:
        cmd += [
            "--reference_strategy", "morphdrop_premium",
            "--morphdrop_mode", "premium_calibrated",
            "--morphdrop_mask_path", str(mask_path),
        ]
    return cmd


def score_path(eval_root: Path, lang: pd.Series, strategy: str, args: argparse.Namespace) -> Path:
    return eval_root / str(lang.lang_pair) / args.dataset / f"ctx{args.context_len}" / f"{strategy}_seed{args.seed}_scores.json"


def run_worker(cmd: list[str], expected: Path, log_path: Path, args: argparse.Namespace) -> dict[str, Any]:
    if args.resume and expected.exists():
        return json.loads(expected.read_text(encoding="utf-8"))
    print("[mask-sweep]", " ".join(cmd), flush=True)
    if args.dry_run:
        return {}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log_path.write_text(proc.stdout, encoding="utf-8")
    if args.verbose_workers:
        print(proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-40:])
        raise RuntimeError(f"Worker failed ({proc.returncode}). Log: {log_path}\n{tail}")
    if not expected.exists():
        raise FileNotFoundError(f"Worker succeeded but score file is missing: {expected}")
    return json.loads(expected.read_text(encoding="utf-8"))


def flatten_result(rec: dict[str, Any], lang: pd.Series, mask: tuple[int, ...] | None, kind: str) -> dict[str, Any]:
    eff = rec.get("efficiency", {}) or {}
    out = {
        "source_lang": lang.source_lang,
        "target_lang": lang.target_lang,
        "lang_pair": lang.lang_pair,
        "test_file": lang.test_file,
        "fragmentation_rate": getattr(lang, "fragmentation_rate", np.nan),
        "result_kind": kind,
        "mask": "" if mask is None else ",".join(map(str, mask)),
        "mask_id": "full_depth" if mask is None else mask_id(mask),
        "bleu": float(rec.get("bleu", np.nan)),
        "chrf": float(rec.get("chrf", np.nan)),
        "generated_tokens_per_example": float(eff.get("mean_generated_tokens_per_example", rec.get("mean_generated_tokens_per_example", np.nan))),
        "source_tokens_per_example": float(eff.get("mean_source_tokens_per_example", rec.get("mean_source_tokens_per_example", np.nan))),
        "examples_per_second": float(eff.get("overall_examples_per_second", rec.get("overall_examples_per_second", np.nan))),
        "inference_time_sec": float(eff.get("actual_inference_time_sec", rec.get("actual_inference_time_sec", np.nan))),
        "peak_gpu_allocated_mb": float(eff.get("peak_gpu_allocated_mb", rec.get("peak_gpu_allocated_mb", np.nan))),
        "peak_activation_gpu_allocated_mb": float(eff.get("peak_activation_gpu_allocated_mb", rec.get("peak_activation_gpu_allocated_mb", np.nan))),
        "active_decoder_layers": float(eff.get("mean_active_decoder_layers", rec.get("mean_active_decoder_layers", np.nan))),
        "active_encoder_layers": float(eff.get("mean_active_encoder_layers", rec.get("mean_active_encoder_layers", np.nan))),
    }
    return out


def enrich_against_full(results: pd.DataFrame, full: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    fcols = [
        "source_lang", "bleu", "chrf", "generated_tokens_per_example",
        "peak_gpu_allocated_mb", "peak_activation_gpu_allocated_mb", "inference_time_sec",
    ]
    f = full[fcols].rename(columns={c: f"full_{c}" for c in fcols if c != "source_lang"})
    d = results.merge(f, on="source_lang", how="left")
    d["bleu_retention_pct"] = 100 * d["bleu"] / d["full_bleu"]
    d["chrf_retention_pct"] = 100 * d["chrf"] / d["full_chrf"]
    d["bleu_loss"] = d["full_bleu"] - d["bleu"]
    d["length_ratio"] = d["generated_tokens_per_example"] / d["full_generated_tokens_per_example"]
    d["length_inflation_pct"] = 100 * (d["length_ratio"] - 1)
    # Prefer activation memory when available; otherwise use total allocated memory.
    active_ok = d["peak_activation_gpu_allocated_mb"].notna() & d["full_peak_activation_gpu_allocated_mb"].notna() & (d["full_peak_activation_gpu_allocated_mb"] > 0)
    d["memory_metric"] = np.where(active_ok, d["peak_activation_gpu_allocated_mb"], d["peak_gpu_allocated_mb"])
    d["full_memory_metric"] = np.where(active_ok, d["full_peak_activation_gpu_allocated_mb"], d["full_peak_gpu_allocated_mb"])
    d["memory_reduction_pct"] = 100 * (1 - d["memory_metric"] / d["full_memory_metric"])
    d["speedup"] = d["full_inference_time_sec"] / d["inference_time_sec"]
    positive_inflation = d["length_inflation_pct"].clip(lower=0)
    d["utility"] = d["bleu_retention_pct"] - args.length_penalty * positive_inflation + args.memory_weight * d["memory_reduction_pct"]
    if args.min_bleu_retention > 0:
        d.loc[d["bleu_retention_pct"] < args.min_bleu_retention, "utility"] = -1e9
    return d


def read_morphdrop_masks(path: str) -> dict[str, tuple[int, ...]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = payload.get("language_masks", payload.get("skip_layers_by_language", {}))
    indexing = str(payload.get("indexing", "1-indexed")).lower()
    out = {}
    for lang, mask in raw.items():
        vals = tuple(sorted(int(x) for x in mask))
        if indexing.startswith("0"):
            vals = tuple(x + 1 for x in vals)
        out[str(lang)] = vals
    return out


def jaccard(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa | sb else 1.0


def optional_stabilization(path: str) -> pd.DataFrame:
    if not path or not Path(path).exists():
        return pd.DataFrame(columns=["source_lang", "stabilization_depth"])
    sep = "\t" if str(path).lower().endswith((".tsv", ".txt")) else ","
    df = pd.read_csv(path, sep=sep)
    lang_cols = [c for c in ["source_lang", "language", "lang", "src_lang"] if c in df.columns]
    depth_cols = [c for c in ["stabilization_depth", "l_drop", "depth_score", "DS", "safe_drop_boundary"] if c in df.columns]
    if not lang_cols or not depth_cols:
        print(f"[warning] Could not identify language/depth columns in {path}; skipping stabilization analysis.")
        return pd.DataFrame(columns=["source_lang", "stabilization_depth"])
    out = df[[lang_cols[0], depth_cols[0]]].copy()
    out.columns = ["source_lang", "stabilization_depth"]
    return out.groupby("source_lang", as_index=False)["stabilization_depth"].mean()


def spearman(x: pd.Series, y: pd.Series) -> float:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 3:
        return float("nan")
    return float(pair.iloc[:, 0].rank().corr(pair.iloc[:, 1].rank()))



def bootstrap_mean_ci(
    values: pd.Series | np.ndarray,
    *,
    n_boot: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval for a sample mean."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return float(vals[0]), float(vals[0])
    if not (0.0 < confidence < 1.0):
        raise ValueError("--timing_confidence must lie strictly between 0 and 1.")
    if n_boot < 100:
        raise ValueError("--timing_bootstrap_samples must be at least 100.")

    rng = np.random.default_rng(seed)
    sample_idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boot_means = vals[sample_idx].mean(axis=1)
    alpha = 1.0 - confidence
    return (
        float(np.quantile(boot_means, alpha / 2.0)),
        float(np.quantile(boot_means, 1.0 - alpha / 2.0)),
    )


def calibration_time_report(
    timing_df: pd.DataFrame,
    langs: pd.DataFrame,
    out: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """
    Aggregate mask-sweep calibration time per language.

    Calibration time is defined as the summed wall-clock duration of all mask
    evaluations for a language. Full-depth reference evaluation is reported
    separately because it is not part of selecting the language's mask.

    For the across-language mean, report SD, median, IQR, and a bootstrap
    confidence interval. A p-value for whether mean time differs from zero is
    intentionally omitted because calibration time is necessarily positive and
    such a test is not scientifically informative. Instead, a Spearman test
    assesses whether calibration time is associated with fragmentation rate.
    """
    if timing_df.empty:
        return {}

    timing_df = timing_df.copy()
    timing_df.to_csv(out / "worker_timing_detail.csv", index=False)

    mask_timing = timing_df[timing_df["phase"] == "mask_calibration"].copy()
    full_timing = timing_df[timing_df["phase"] == "full_depth_reference"].copy()

    per_language = (
        mask_timing.groupby("source_lang", as_index=False)
        .agg(
            calibration_time_sec=("wall_time_sec", "sum"),
            mean_mask_time_sec=("wall_time_sec", "mean"),
            sd_mask_time_sec=("wall_time_sec", "std"),
            median_mask_time_sec=("wall_time_sec", "median"),
            min_mask_time_sec=("wall_time_sec", "min"),
            max_mask_time_sec=("wall_time_sec", "max"),
            n_masks_completed=("mask_id", "nunique"),
        )
    )

    if not full_timing.empty:
        full_summary = (
            full_timing.groupby("source_lang", as_index=False)
            .agg(full_depth_reference_time_sec=("wall_time_sec", "sum"))
        )
        per_language = per_language.merge(
            full_summary, on="source_lang", how="left"
        )
    else:
        per_language["full_depth_reference_time_sec"] = np.nan

    language_meta = langs[
        ["source_lang", "fragmentation_rate"]
    ].drop_duplicates("source_lang")
    per_language = per_language.merge(
        language_meta, on="source_lang", how="left"
    )
    per_language["calibration_time_min"] = (
        per_language["calibration_time_sec"] / 60.0
    )
    per_language["calibration_time_hours"] = (
        per_language["calibration_time_sec"] / 3600.0
    )
    per_language["mean_mask_time_min"] = (
        per_language["mean_mask_time_sec"] / 60.0
    )
    per_language = per_language.sort_values("source_lang")
    per_language.to_csv(
        out / "calibration_time_by_language.csv", index=False
    )

    values = per_language["calibration_time_sec"].dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return {}

    confidence = float(args.timing_confidence)
    ci_lo, ci_hi = bootstrap_mean_ci(
        values,
        n_boot=int(args.timing_bootstrap_samples),
        confidence=confidence,
        seed=int(args.seed),
    )

    q1, q3 = np.quantile(values, [0.25, 0.75])
    mean_sec = float(np.mean(values))
    sd_sec = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    sem_sec = sd_sec / math.sqrt(len(values)) if len(values) > 1 else 0.0

    # Meaningful inferential test: is calibration time associated with
    # source-side fragmentation across languages?
    corr_frame = per_language[
        ["fragmentation_rate", "calibration_time_sec"]
    ].dropna()
    if (
        len(corr_frame) >= 4
        and corr_frame["fragmentation_rate"].nunique() > 1
        and corr_frame["calibration_time_sec"].nunique() > 1
    ):
        from scipy import stats as scipy_stats

        rho, rho_p = scipy_stats.spearmanr(
            corr_frame["fragmentation_rate"],
            corr_frame["calibration_time_sec"],
        )
        pearson_r, pearson_p = scipy_stats.pearsonr(
            corr_frame["fragmentation_rate"],
            corr_frame["calibration_time_sec"],
        )
        rho = float(rho)
        rho_p = float(rho_p)
        pearson_r = float(pearson_r)
        pearson_p = float(pearson_p)
        corr_n = int(len(corr_frame))
    else:
        rho = rho_p = pearson_r = pearson_p = float("nan")
        corr_n = int(len(corr_frame))

    report = {
        "definition": (
            "Per-language calibration time is the sum of wall-clock durations "
            "for all completed candidate-mask evaluations; full-depth reference "
            "time is excluded and reported separately."
        ),
        "n_languages": int(len(values)),
        "n_masks_expected_per_language": int(len(enumerate_masks(args))),
        "mean_calibration_time_sec": mean_sec,
        "mean_calibration_time_min": mean_sec / 60.0,
        "mean_calibration_time_hours": mean_sec / 3600.0,
        "sd_calibration_time_sec": sd_sec,
        "sem_calibration_time_sec": sem_sec,
        "median_calibration_time_sec": float(np.median(values)),
        "q1_calibration_time_sec": float(q1),
        "q3_calibration_time_sec": float(q3),
        "iqr_calibration_time_sec": float(q3 - q1),
        "min_calibration_time_sec": float(np.min(values)),
        "max_calibration_time_sec": float(np.max(values)),
        "confidence_level": confidence,
        "bootstrap_samples": int(args.timing_bootstrap_samples),
        "bootstrap_mean_ci_sec": [ci_lo, ci_hi],
        "bootstrap_mean_ci_min": [ci_lo / 60.0, ci_hi / 60.0],
        "fragmentation_time_association": {
            "n_languages": corr_n,
            "spearman_rho": rho,
            "spearman_p": rho_p,
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
        },
        "inference_note": (
            "No one-sample significance test against zero is reported because "
            "runtime is necessarily positive; the bootstrap CI quantifies "
            "uncertainty in the mean. The reported p-values test association "
            "between fragmentation and calibration time."
        ),
    }

    (out / "calibration_time_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    summary_table = pd.DataFrame(
        [
            {
                "n_languages": report["n_languages"],
                "mean_time_min": report["mean_calibration_time_min"],
                "sd_time_min": report["sd_calibration_time_sec"] / 60.0,
                "median_time_min": report["median_calibration_time_sec"] / 60.0,
                "q1_time_min": report["q1_calibration_time_sec"] / 60.0,
                "q3_time_min": report["q3_calibration_time_sec"] / 60.0,
                "ci_level": confidence,
                "mean_ci_lo_min": report["bootstrap_mean_ci_min"][0],
                "mean_ci_hi_min": report["bootstrap_mean_ci_min"][1],
                "fragmentation_time_spearman_rho": rho,
                "fragmentation_time_spearman_p": rho_p,
                "fragmentation_time_pearson_r": pearson_r,
                "fragmentation_time_pearson_p": pearson_p,
            }
        ]
    )
    summary_table.to_csv(
        out / "calibration_time_summary.csv", index=False
    )

    print("\n[calibration-time] across-language report")
    print(
        f"  mean = {mean_sec / 60.0:.2f} min "
        f"(SD {sd_sec / 60.0:.2f})"
    )
    print(
        f"  median = {np.median(values) / 60.0:.2f} min "
        f"(IQR {q1 / 60.0:.2f}--{q3 / 60.0:.2f})"
    )
    print(
        f"  {100 * confidence:.1f}% bootstrap CI for mean = "
        f"[{ci_lo / 60.0:.2f}, {ci_hi / 60.0:.2f}] min"
    )
    if np.isfinite(rho):
        print(
            f"  fragmentation vs time: Spearman rho={rho:.3f}, "
            f"p={rho_p:.4g}, n={corr_n}"
        )

    return report

def make_plots(out: Path, comparison: pd.DataFrame, matrix: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    # 1) Main paired bar figure: global fixed vs best vs MORPH-DROP.
    plot = comparison.sort_values(["fragmentation_rate", "source_lang"], na_position="last").reset_index(drop=True)
    x = np.arange(len(plot))
    width = 0.26
    fig, ax = plt.subplots(figsize=(max(8.2, 0.75 * len(plot)), 5.5))
    ax.bar(x - width, plot["global_bleu_retention_pct"], width, label="Global fixed mask")
    ax.bar(x, plot["best_bleu_retention_pct"], width, label="Empirical best mask")
    if plot["morphdrop_bleu_retention_pct"].notna().any():
        ax.bar(x + width, plot["morphdrop_bleu_retention_pct"], width, label="MORPH-DROP mask")
    labels = []
    for r in plot.itertuples():
        frag = "?" if not np.isfinite(r.fragmentation_rate) else f"{r.fragmentation_rate:.2f}"
        labels.append(f"{r.source_lang}\nFrag={frag}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.axhline(100, linestyle="--", linewidth=1)
    ax.set_ylabel("BLEU retention vs. Full Depth (%)")
    ax.set_xlabel("Language, ordered by measured fragmentation rate")
    ax.set_title("One global decoder mask is not optimal across languages")
    ax.grid(True, axis="y", linewidth=0.5, alpha=0.3)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(out / "figure_best_global_morphdrop.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "figure_best_global_morphdrop.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2) Mask-transfer heatmap.
    if not matrix.empty:
        vals = matrix.set_index("source_lang")
        fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * vals.shape[1]), max(4.5, 0.42 * vals.shape[0])))
        im = ax.imshow(vals.to_numpy(), aspect="auto")
        ax.set_xticks(np.arange(vals.shape[1]))
        ax.set_xticklabels(vals.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(np.arange(vals.shape[0]))
        ax.set_yticklabels(vals.index, fontsize=8)
        ax.set_xlabel("Dropped decoder mask (1-indexed)")
        ax.set_ylabel("Evaluation language")
        ax.set_title("BLEU retention for every language–mask combination")
        fig.colorbar(im, ax=ax, label="BLEU retention (%)")
        fig.tight_layout()
        fig.savefig(out / "figure_mask_transfer_heatmap.png", dpi=300, bbox_inches="tight")
        fig.savefig(out / "figure_mask_transfer_heatmap.pdf", bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    evaluator = Path(args.evaluator).resolve() if args.evaluator else Path(__file__).with_name("evaluate_hf_seq2seq_zero_shot.py").resolve()
    checkpoint = Path(args.checkpoint_dir).resolve()
    if not evaluator.exists():
        raise FileNotFoundError(evaluator)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)

    langs = load_languages(args.languages_csv)
    langs = compute_missing_fragmentation(langs, checkpoint, args)
    langs.to_csv(out / "resolved_languages.csv", index=False)

    angular_mask: tuple[int, ...] = tuple()
    angular_mask_path: Path | None = None
    if args.global_mask_selector == "angular":
        angular_mask, angular_mask_path = resolve_global_angular_mask(args, out, checkpoint)
        # Reuse the existing include/enumeration logic so the literature-backed
        # global mask is guaranteed to be evaluated even in sampled sweeps.
        args.global_fixed_mask = ",".join(map(str, angular_mask))
    elif args.global_mask_selector == "empirical":
        # Empty manual mask means the post-sweep empirical global optimum is used.
        args.global_fixed_mask = ""

    masks = enumerate_masks(args)
    print(f"[mask-sweep] legal layers={legal_layers(args)}; evaluating {len(masks)} masks × {len(langs)} languages")
    print(f"[mask-sweep] masks={[mask_id(m) for m in masks]}")

    full_root, mask_root = prepare_runs_roots(out, checkpoint, args.seed, args.epoch_subdir)
    logs = out / "logs"
    workers = out / "worker_outputs"
    mask_dir = out / "generated_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)

    full_rows: list[dict[str, Any]] = []
    result_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []

    # Full-depth reference once per language.
    for _, lang in langs.iterrows():
        eval_root = workers / "full_depth" / lang.source_lang
        expected = score_path(eval_root, lang, "full_depth", args)
        cmd = worker_command(args, evaluator, full_root, lang, eval_root, None)
        expected_existed_before = expected.exists()
        started = time.perf_counter()
        rec = run_worker(
            cmd,
            expected,
            logs / lang.source_lang / "full_depth.log",
            args,
        )
        wall_time = time.perf_counter() - started
        if rec:
            full_rows.append(flatten_result(rec, lang, None, "full_depth"))
            timing_rows.append({
                "source_lang": str(lang.source_lang),
                "phase": "full_depth_reference",
                "mask_id": "full_depth",
                "mask": "",
                "wall_time_sec": float(wall_time),
                "resumed_from_existing_output": bool(
                    args.resume and expected_existed_before
                ),
            })

    # Controlled mask sweep.
    for _, lang in langs.iterrows():
        for mask in masks:
            mid = mask_id(mask)
            mpath = mask_dir / f"{lang.source_lang}__{mid}.json"
            if not mpath.exists() or not args.resume:
                mpath.write_text(json.dumps(mask_json(mask, lang.source_lang, args.n_decoder_layers, args), indent=2), encoding="utf-8")
            eval_root = workers / "masks" / lang.source_lang / mid
            expected = score_path(eval_root, lang, "morphdrop_premium", args)
            cmd = worker_command(args, evaluator, mask_root, lang, eval_root, mpath)
            expected_existed_before = expected.exists()
            started = time.perf_counter()
            rec = run_worker(
                cmd,
                expected,
                logs / lang.source_lang / f"{mid}.log",
                args,
            )
            wall_time = time.perf_counter() - started
            if rec:
                result_rows.append(
                    flatten_result(rec, lang, mask, "mask_sweep")
                )
                timing_rows.append({
                    "source_lang": str(lang.source_lang),
                    "phase": "mask_calibration",
                    "mask_id": str(mid),
                    "mask": ",".join(map(str, mask)),
                    "wall_time_sec": float(wall_time),
                    "resumed_from_existing_output": bool(
                        args.resume and expected_existed_before
                    ),
                })

    if args.dry_run:
        print("[mask-sweep] dry run complete")
        return

    timing_df = pd.DataFrame(timing_rows)

    # Wall-clock timings from resumed outputs are file-loading times rather than
    # true calibration runtimes. Exclude them from inferential summaries while
    # retaining them in the detailed audit file.
    timing_for_summary = timing_df[
        ~timing_df["resumed_from_existing_output"].fillna(False)
    ].copy() if not timing_df.empty else timing_df

    timing_report = calibration_time_report(
        timing_for_summary,
        langs,
        out,
        args,
    )

    full_df = pd.DataFrame(full_rows)
    raw_df = pd.DataFrame(result_rows)
    enriched = enrich_against_full(raw_df, full_df, args)
    full_df.to_csv(out / "full_depth_results.csv", index=False)
    enriched.to_csv(out / "all_mask_results.csv", index=False)

    # Best per language according to the declared utility.
    best_idx = enriched.groupby("source_lang")["utility"].idxmax()
    best = enriched.loc[best_idx].copy().sort_values("source_lang")
    best = best.rename(columns={c: f"best_{c}" for c in best.columns if c not in {"source_lang", "fragmentation_rate"}})

    # Best global mask: highest mean utility across languages.
    global_scores = enriched.groupby(["mask", "mask_id"], as_index=False).agg(
        mean_utility=("utility", "mean"),
        mean_bleu_retention_pct=("bleu_retention_pct", "mean"),
        mean_memory_reduction_pct=("memory_reduction_pct", "mean"),
        mean_length_inflation_pct=("length_inflation_pct", "mean"),
        n_languages=("source_lang", "nunique"),
    )
    global_scores = global_scores[global_scores["n_languages"] == langs["source_lang"].nunique()].sort_values("mean_utility", ascending=False)
    global_scores.to_csv(out / "global_mask_ranking.csv", index=False)
    empirical_global_mask = parse_mask(global_scores.iloc[0]["mask"]) if len(global_scores) else tuple()
    requested_global_mask = parse_mask(args.global_fixed_mask)
    if args.global_mask_selector == "empirical":
        chosen_global_mask = empirical_global_mask
    elif args.global_mask_selector == "angular":
        chosen_global_mask = angular_mask
    else:
        chosen_global_mask = requested_global_mask
    if not chosen_global_mask:
        raise RuntimeError("No global mask was selected")

    global_rows = enriched[enriched["mask"] == ",".join(map(str, chosen_global_mask))].copy()
    global_rows = global_rows.rename(columns={c: f"global_{c}" for c in global_rows.columns if c not in {"source_lang", "fragmentation_rate"}})

    morph_masks = read_morphdrop_masks(args.morphdrop_mask_path)
    morph_rows = []
    for lang, mask in morph_masks.items():
        hit = enriched[(enriched.source_lang == lang) & (enriched["mask"] == ",".join(map(str, mask)))]
        if len(hit):
            row = hit.iloc[0].copy()
            row["morphdrop_mask_expected"] = ",".join(map(str, mask))
            morph_rows.append(row)
    morph = pd.DataFrame(morph_rows)
    if not morph.empty:
        morph = morph.rename(columns={c: f"morphdrop_{c}" for c in morph.columns if c not in {"source_lang", "fragmentation_rate"}})

    comparison = best.merge(global_rows, on=["source_lang", "fragmentation_rate"], how="left")
    if not morph.empty:
        comparison = comparison.merge(morph, on=["source_lang", "fragmentation_rate"], how="left")

    # Always materialize the complete MORPH-DROP schema. A partial or empty
    # MORPH-DROP mask file may yield no matching rows for the languages in the
    # current sweep. Downstream analysis must then produce NaNs rather than
    # raising KeyError (for example on morphdrop_bleu).
    morph_source_columns = [
        c for c in enriched.columns
        if c not in {"source_lang", "fragmentation_rate"}
    ]
    for c in morph_source_columns:
        morph_col = f"morphdrop_{c}"
        if morph_col not in comparison.columns:
            comparison[morph_col] = np.nan
    if "morphdrop_mask_expected" not in comparison.columns:
        comparison["morphdrop_mask_expected"] = np.nan

    comparison["best_mask_tuple"] = comparison["best_mask"].fillna("").map(parse_mask)
    comparison["global_mask_tuple"] = comparison["global_mask"].fillna("").map(parse_mask)
    comparison["morphdrop_mask_tuple"] = comparison["morphdrop_mask"].fillna("").map(parse_mask)
    comparison["global_regret_bleu"] = comparison["best_bleu"] - comparison["global_bleu"]
    comparison["morphdrop_regret_bleu"] = comparison["best_bleu"] - comparison["morphdrop_bleu"]
    comparison["best_global_jaccard"] = [jaccard(a, b) for a, b in zip(comparison.best_mask_tuple, comparison.global_mask_tuple)]
    comparison["best_morphdrop_jaccard"] = [jaccard(a, b) if b else np.nan for a, b in zip(comparison.best_mask_tuple, comparison.morphdrop_mask_tuple)]

    stab = optional_stabilization(args.layer_curves_path)
    comparison = comparison.merge(stab, on="source_lang", how="left")
    comparison.drop(columns=["best_mask_tuple", "global_mask_tuple", "morphdrop_mask_tuple"], inplace=True)
    comparison.to_csv(out / "per_language_comparison.csv", index=False)

    # Transfer matrix with every language × mask.
    matrix = enriched.pivot(index="source_lang", columns="mask_id", values="bleu_retention_pct").reset_index()
    matrix.to_csv(out / "mask_transfer_matrix_bleu_retention.csv", index=False)

    correlations = {
        "fragmentation_vs_global_regret_spearman": spearman(comparison.fragmentation_rate, comparison.global_regret_bleu),
        "fragmentation_vs_best_mask_mean_layer_spearman": spearman(
            comparison.fragmentation_rate,
            comparison.best_mask.fillna("").map(lambda s: np.mean(parse_mask(s)) if parse_mask(s) else np.nan),
        ),
        "stabilization_vs_global_regret_spearman": spearman(comparison.stabilization_depth, comparison.global_regret_bleu),
        "fragmentation_vs_morphdrop_regret_spearman": spearman(comparison.fragmentation_rate, comparison.morphdrop_regret_bleu),
    }

    summary = {
        "n_languages": int(langs.source_lang.nunique()),
        "n_masks": int(len(masks)),
        "n_decoder_layers": args.n_decoder_layers,
        "drop_layers": args.drop_layers,
        "legal_layers": legal_layers(args),
        "global_mask_selector": args.global_mask_selector,
        "requested_global_fixed_mask": list(requested_global_mask),
        "gromov_global_angular_mask": list(angular_mask),
        "gromov_global_angular_mask_path": str(angular_mask_path) if angular_mask_path else None,
        "empirical_best_global_mask": list(empirical_global_mask),
        "comparison_global_mask": list(chosen_global_mask),
        "mean_global_regret_bleu": float(comparison.global_regret_bleu.mean()),
        "mean_morphdrop_regret_bleu": float(comparison.morphdrop_regret_bleu.mean()) if comparison.morphdrop_regret_bleu.notna().any() else None,
        "mean_best_global_jaccard": float(comparison.best_global_jaccard.mean()),
        "mean_best_morphdrop_jaccard": float(comparison.best_morphdrop_jaccard.mean()) if comparison.best_morphdrop_jaccard.notna().any() else None,
        "correlations": correlations,
        "calibration_time": timing_report,
        "utility": {
            "definition": "BLEU retention - length_penalty*positive length inflation + memory_weight*memory reduction",
            "length_penalty": args.length_penalty,
            "memory_weight": args.memory_weight,
            "min_bleu_retention": args.min_bleu_retention,
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_plots(out, comparison, matrix)

    if not args.keep_worker_outputs:
        shutil.rmtree(workers, ignore_errors=True)
        shutil.rmtree(out / "_work", ignore_errors=True)

    print("\n[mask-sweep] completed")
    print(f"  all results       : {out / 'all_mask_results.csv'}")
    print(f"  language summary  : {out / 'per_language_comparison.csv'}")
    print(f"  global ranking    : {out / 'global_mask_ranking.csv'}")
    print(f"  transfer matrix   : {out / 'mask_transfer_matrix_bleu_retention.csv'}")
    print(f"  summary            : {out / 'summary.json'}")
    print(f"  calibration timing : {out / 'calibration_time_by_language.csv'}")
    print(f"  timing summary     : {out / 'calibration_time_summary.json'}")
    print(f"  global selector    : {args.global_mask_selector}")
    print(f"  comparison mask    : {list(chosen_global_mask)}")
    if angular_mask_path:
        print(f"  angular calibration: {angular_mask_path}")
    print(f"  main figure        : {out / 'figure_best_global_morphdrop.pdf'}")


if __name__ == "__main__":
    main()