#!/usr/bin/env python3
"""Matched CULL-MT-style greedy decoder-layer calibration for the LADBC/FRAG-DROP codebase.

This is ADDITIVE: it does not modify any existing LADBC source file.

The implementation adapts only CULL-MT's greedy *layer-identification* procedure
for a fair, training-free comparison with FRAG-DROP:
  1. Start with no decoder layers removed.
  2. At each step, tentatively add each remaining legal layer to the removal set.
  3. Evaluate every tentative model on the SAME held-out calibration TSV.
  4. Permanently select the candidate with the best translation-quality score.
  5. Repeat until exactly K decoder layers are selected.

No healing / LoRA / knowledge distillation is performed.  The objective defaults
to ChrF++ so the selection metric is matched to FRAG-DROP.  Use a calibration
split that is DISJOINT from the final test split.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable


def parse_layers(text: str) -> tuple[int, ...]:
    vals = sorted({int(x.strip()) for x in str(text).split(",") if x.strip()})
    return tuple(vals)


def mask_id(mask: Iterable[int]) -> str:
    vals = tuple(sorted(int(x) for x in mask))
    return "L" + "-".join(map(str, vals)) if vals else "full"


def ensure_link(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.exists() or link.is_symlink():
        if link.is_symlink() and link.resolve() == target.resolve():
            return
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    os.symlink(target.resolve(), link, target_is_directory=True)




def extract_throughput(rec: dict) -> float | None:
    """Return generated-token throughput (tokens/s) from an evaluator score record.

    Prefer a directly logged token-throughput field when the evaluator provides
    one. Otherwise derive the exact generated-token rate from
    examples/s * mean generated tokens/example.
    """
    eff = rec.get("efficiency", {}) or {}
    for key in (
        "generated_tokens_per_second",
        "overall_generated_tokens_per_second",
        "overall_tokens_per_second",
        "tokens_per_second",
    ):
        value = eff.get(key)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass

    eps = eff.get("overall_examples_per_second")
    gen = eff.get("mean_generated_tokens_per_example")
    if eps is None or gen is None:
        return None
    try:
        return float(eps) * float(gen)
    except (TypeError, ValueError):
        return None

def make_mask_payload(mask: tuple[int, ...], source_lang: str, n_decoder_layers: int) -> dict:
    """Create the existing premium-calibrated mask format expected by LADBC.

    `language_masks` is deliberately 1-indexed; LADBC's existing loader converts
    these indices to 0-indexed module positions.
    """
    return {
        "method": "CULL-MT-style greedy decoder-layer pruning (matched baseline)",
        "description": (
            "Adapted training-free CULL-MT greedy layer identification. "
            "Same model, candidate pool, calibration examples, objective, and fixed K as FRAG-DROP."
        ),
        "indexing": "1-indexed",
        "n_decoder_layers": int(n_decoder_layers),
        "policy": "cull_mt_greedy_matched",
        "language_masks": {str(source_lang): list(mask)},
        "language_stats": {
            str(source_lang): {
                "drop_count": len(mask),
                "keep_count": int(n_decoder_layers) - len(mask),
            }
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--calibration_file", required=True,
                   help="DISJOINT held-out calibration TSV with columns input,target.")
    p.add_argument("--source_lang", required=True, help="FLORES/NLLB source code, e.g. deu_Latn.")
    p.add_argument("--target_lang", default="eng_Latn")
    p.add_argument("--lang_pair", required=True, help="Filesystem id, e.g. deu_en.")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--evaluator", default="scripts/evaluate_hf_seq2seq_zero_shot.py")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--backbone", default="nllb-600m")
    p.add_argument("--model_family", default="nllb")
    p.add_argument("--dataset", default="flores200", choices=["flores200", "jw300"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epoch_subdir", default="raw")

    p.add_argument("--n_decoder_layers", type=int, default=12)
    p.add_argument("--drop_layers", type=int, default=3)
    p.add_argument("--candidate_layers", default="6,7,8,9,10",
                   help="1-indexed candidate decoder layers. MUST match FRAG-DROP for a fair comparison.")
    p.add_argument("--objective", default="chrf", choices=["chrf", "bleu"],
                   help="Use chrf for the matched FRAG-DROP comparison.")

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--eval_max_examples", type=int, default=350,
                   help="Number of calibration examples. Set 0 to use the whole calibration TSV.")
    p.add_argument("--profile_warmup_batches", type=int, default=0)
    p.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verbose_workers", action="store_true")
    return p.parse_args()


def score_file(root: Path, lang_pair: str, dataset: str, strategy: str, seed: int) -> Path:
    return root / lang_pair / dataset / "ctx1" / f"{strategy}_seed{seed}_scores.json"


def run_candidate(
    args: argparse.Namespace,
    out: Path,
    runs_root: Path,
    mask: tuple[int, ...],
) -> dict:
    mid = mask_id(mask)
    mask_dir = out / "candidate_masks"
    mask_dir.mkdir(parents=True, exist_ok=True)
    mask_path = mask_dir / f"{mid}.json"
    if not mask_path.exists() or not args.resume:
        mask_path.write_text(
            json.dumps(make_mask_payload(mask, args.source_lang, args.n_decoder_layers), indent=2),
            encoding="utf-8",
        )

    eval_root = out / "candidate_evaluations" / mid
    expected = score_file(eval_root, args.lang_pair, args.dataset, "cull_mt_premium", args.seed)
    if args.resume and expected.exists():
        return json.loads(expected.read_text(encoding="utf-8"))

    cmd = [
        args.python, str(Path(args.evaluator).resolve()),
        "--runs_dir", str(runs_root),
        "--backbone", args.backbone,
        "--model_family", args.model_family,
        "--test_file", str(Path(args.calibration_file).resolve()),
        "--source_lang", args.source_lang,
        "--target_lang", args.target_lang,
        "--lang_pair", args.lang_pair,
        "--dataset", args.dataset,
        "--context_len", "1",
        "--epoch_subdir", args.epoch_subdir,
        "--seed", str(args.seed),
        "--batch_size", str(args.batch_size),
        "--num_beams", str(args.num_beams),
        "--max_new_tokens", str(args.max_new_tokens),
        "--eval_max_examples", str(args.eval_max_examples),
        "--profile_warmup_batches", str(args.profile_warmup_batches),
        "--torch_dtype", args.torch_dtype,
        "--eval_output_dir", str(eval_root),
        "--reference_strategy", "cull_mt_premium",
        "--morphdrop_execution", "static",
        "--morphdrop_drop_scope", "decoder",
        "--morphdrop_mode", "premium_calibrated",
        "--morphdrop_mask_path", str(mask_path),
        "--no_morphdrop_nearest_language_fallback",
        "--num_trials", "0",
    ]
    if args.force_cpu:
        cmd.append("--force_cpu")

    log = out / "logs" / f"{mid}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    elapsed = time.perf_counter() - started
    log.write_text(proc.stdout, encoding="utf-8")
    if args.verbose_workers:
        print(proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-60:])
        raise RuntimeError(f"Candidate {mid} failed. See {log}\n{tail}")
    if not expected.exists():
        raise FileNotFoundError(f"Evaluator finished but score file is missing: {expected}")
    rec = json.loads(expected.read_text(encoding="utf-8"))
    rec["calibration_wall_time_sec"] = elapsed
    return rec


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(args.checkpoint_dir).resolve()
    calibration_file = Path(args.calibration_file).resolve()
    evaluator = Path(args.evaluator).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if not calibration_file.exists():
        raise FileNotFoundError(calibration_file)
    if not evaluator.exists():
        raise FileNotFoundError(evaluator)

    candidates = parse_layers(args.candidate_layers)
    if len(candidates) < args.drop_layers:
        raise ValueError(f"candidate_layers={candidates} cannot support drop_layers={args.drop_layers}")
    if any(x < 1 or x > args.n_decoder_layers for x in candidates):
        raise ValueError(f"Candidate layers must be within 1..{args.n_decoder_layers}: {candidates}")

    # Existing evaluator discovers policies by directory name.  The substring
    # 'premium' intentionally activates the existing premium_calibrated loader.
    runs_root = out / "_runs"
    ensure_link(runs_root / "cull_mt_premium" / f"seed_{args.seed}" / args.epoch_subdir, checkpoint)

    selected: tuple[int, ...] = tuple()
    history: list[dict] = []
    total_started = time.perf_counter()

    print(f"[CULL-MT] candidates={list(candidates)} K={args.drop_layers} objective={args.objective}")
    for step in range(1, args.drop_layers + 1):
        step_rows: list[dict] = []
        remaining = [l for l in candidates if l not in selected]
        for layer in remaining:
            tentative = tuple(sorted(selected + (layer,)))
            rec = run_candidate(args, out, runs_root, tentative)
            value = float(rec[args.objective])
            row = {
                "step": step,
                "candidate_added": layer,
                "tentative_mask": list(tentative),
                "objective": args.objective,
                "objective_value": value,
                "bleu": float(rec.get("bleu", float("nan"))),
                "chrf": float(rec.get("chrf", float("nan"))),
                "throughput_tokens_per_second": extract_throughput(rec),
                "calibration_wall_time_sec": float(rec.get("calibration_wall_time_sec", float("nan"))),
            }
            step_rows.append(row)
            history.append(row)
            tp = row["throughput_tokens_per_second"]
            tp_text = f" throughput={tp:.2f} tok/s" if tp is not None else " throughput=n/a"
            print(f"  step={step} try={tentative} {args.objective}={value:.4f}{tp_text}")

        # CULL-MT rule: remove the layer that gives the highest MT quality after
        # deletion (equivalently, the smallest quality drop from the current model).
        winner = max(step_rows, key=lambda r: (r["objective_value"], -r["candidate_added"]))
        selected = tuple(int(x) for x in winner["tentative_mask"])
        print(f"[CULL-MT] step {step} winner={selected} {args.objective}={winner['objective_value']:.4f}")

    total_time = time.perf_counter() - total_started
    final_payload = make_mask_payload(selected, args.source_lang, args.n_decoder_layers)
    final_payload.update({
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "lang_pair": args.lang_pair,
        "calibration_file": str(calibration_file),
        "objective": args.objective,
        "drop_layers": args.drop_layers,
        "candidate_layers": list(candidates),
        "selected_mask": list(selected),
        "total_calibration_wall_time_sec": total_time,
        "healing": False,
        "comparison_scope": "decoder-only fixed-K training-free matched baseline",
    })
    (out / "cull_mt_mask.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    (out / "calibration_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # CSV without requiring pandas.
    import csv
    with (out / "calibration_history.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["step", "candidate_added", "tentative_mask", "objective", "objective_value", "bleu", "chrf", "throughput_tokens_per_second", "calibration_wall_time_sec"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in history:
            rr = dict(r)
            rr["tentative_mask"] = ",".join(map(str, rr["tentative_mask"]))
            w.writerow(rr)

    print(f"[CULL-MT] FINAL mask={selected}")
    print(f"[CULL-MT] wrote {out / 'cull_mt_mask.json'}")


if __name__ == "__main__":
    main()
