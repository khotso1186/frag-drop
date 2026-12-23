#!/usr/bin/env python3
"""Run matched CULL-MT-style baselines over multiple FRAG-DROP directions.

Input CSV columns:
  source_lang,target_lang,lang_pair,calibration_file,test_file

For each direction this script:
  A) runs matched greedy CULL-MT calibration on the DISJOINT calibration file;
  B) evaluates Full Depth and the selected CULL-MT decoder mask on the test file;
  C) writes one aggregate summary CSV.

No existing LADBC file is modified.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path




def extract_throughput(eff: dict) -> float | None:
    """Return generated-token throughput (tokens/s) from evaluator efficiency metrics."""
    eff = eff or {}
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--languages_csv", required=True)
    p.add_argument("--output_dir", default="cull_mt_baseline_results")
    p.add_argument("--calibrator", default="scripts/cull_mt_baseline/calibrate_cull_mt_greedy.py")
    p.add_argument("--evaluator", default="scripts/evaluate_hf_seq2seq_zero_shot.py")
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--backbone", default="nllb-600m")
    p.add_argument("--model_family", default="nllb")
    p.add_argument("--dataset", default="flores200", choices=["flores200", "jw300"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument("--n_decoder_layers", type=int, default=12)
    p.add_argument("--drop_layers", type=int, default=3)
    p.add_argument("--candidate_layers", default="6,7,8,9,10")
    p.add_argument("--objective", default="chrf", choices=["chrf", "bleu"])
    p.add_argument("--calibration_max_examples", type=int, default=350)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--test_max_examples", type=int, default=0)
    p.add_argument("--profile_warmup_batches", type=int, default=2)
    p.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--force_cpu", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--verbose_workers", action="store_true")
    return p.parse_args()


def read_languages(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    required = {"source_lang", "target_lang", "lang_pair", "calibration_file", "test_file"}
    if not rows:
        raise ValueError(f"No rows in {path}")
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"{path} missing columns: {sorted(missing)}")
    return rows


def run(cmd: list[str], log: Path, verbose: bool) -> None:
    print("[cull-run]", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout, encoding="utf-8")
    if verbose:
        print(proc.stdout)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-80:])
        raise RuntimeError(f"Command failed ({proc.returncode}). See {log}\n{tail}")


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    checkpoint = Path(args.checkpoint_dir).resolve()
    languages_csv = Path(args.languages_csv).resolve()
    out = Path(args.output_dir).resolve()
    calibrator = Path(args.calibrator).resolve()
    evaluator = Path(args.evaluator).resolve()
    for p in [checkpoint, languages_csv, calibrator, evaluator]:
        if not p.exists():
            raise FileNotFoundError(p)
    out.mkdir(parents=True, exist_ok=True)

    rows = read_languages(languages_csv)
    aggregate: list[dict] = []

    for row in rows:
        src = row["source_lang"]
        tgt = row["target_lang"]
        pair = row["lang_pair"]
        cal_file = Path(row["calibration_file"])
        test_file = Path(row["test_file"])
        if not cal_file.is_absolute():
            cal_file = (root / cal_file).resolve()
        if not test_file.is_absolute():
            test_file = (root / test_file).resolve()
        if not cal_file.exists():
            raise FileNotFoundError(f"Calibration file for {pair}: {cal_file}")
        if not test_file.exists():
            raise FileNotFoundError(f"Test file for {pair}: {test_file}")
        if cal_file.resolve() == test_file.resolve():
            raise ValueError(f"Calibration and test file MUST be disjoint for {pair}; both resolve to {cal_file}")

        lang_out = out / pair
        mask_file = lang_out / "calibration" / "cull_mt_mask.json"
        if not (args.resume and mask_file.exists()):
            cmd = [
                args.python, str(calibrator),
                "--checkpoint_dir", str(checkpoint),
                "--calibration_file", str(cal_file),
                "--source_lang", src,
                "--target_lang", tgt,
                "--lang_pair", pair,
                "--output_dir", str(lang_out / "calibration"),
                "--evaluator", str(evaluator),
                "--backbone", args.backbone,
                "--model_family", args.model_family,
                "--dataset", args.dataset,
                "--seed", str(args.seed),
                "--epoch_subdir", args.epoch_subdir,
                "--n_decoder_layers", str(args.n_decoder_layers),
                "--drop_layers", str(args.drop_layers),
                "--candidate_layers", args.candidate_layers,
                "--objective", args.objective,
                "--batch_size", str(args.batch_size),
                "--num_beams", str(args.num_beams),
                "--max_new_tokens", str(args.max_new_tokens),
                "--eval_max_examples", str(args.calibration_max_examples),
                "--torch_dtype", args.torch_dtype,
            ]
            if args.force_cpu:
                cmd.append("--force_cpu")
            if args.resume:
                cmd.append("--resume")
            if args.verbose_workers:
                cmd.append("--verbose_workers")
            run(cmd, lang_out / "logs" / "calibration_driver.log", args.verbose_workers)

        if not mask_file.exists():
            raise FileNotFoundError(mask_file)
        mask_payload = json.loads(mask_file.read_text(encoding="utf-8"))

        # One evaluator call contains both Full Depth and the CULL-MT policy, so
        # decoding settings and hardware are exactly matched.
        runs_root = lang_out / "_test_runs"
        ensure_link(runs_root / "full_depth" / f"seed_{args.seed}" / args.epoch_subdir, checkpoint)
        ensure_link(runs_root / "cull_mt_premium" / f"seed_{args.seed}" / args.epoch_subdir, checkpoint)
        eval_root = lang_out / "test_evaluation"

        expected = eval_root / pair / args.dataset / "ctx1" / f"cull_mt_premium_seed{args.seed}_scores.json"
        if not (args.resume and expected.exists()):
            cmd = [
                args.python, str(evaluator),
                "--runs_dir", str(runs_root),
                "--backbone", args.backbone,
                "--model_family", args.model_family,
                "--test_file", str(test_file),
                "--source_lang", src,
                "--target_lang", tgt,
                "--lang_pair", pair,
                "--dataset", args.dataset,
                "--context_len", "1",
                "--epoch_subdir", args.epoch_subdir,
                "--seed", str(args.seed),
                "--batch_size", str(args.batch_size),
                "--num_beams", str(args.num_beams),
                "--max_new_tokens", str(args.max_new_tokens),
                "--eval_max_examples", str(args.test_max_examples),
                "--profile_warmup_batches", str(args.profile_warmup_batches),
                "--torch_dtype", args.torch_dtype,
                "--eval_output_dir", str(eval_root),
                "--reference_strategy", "full_depth",
                "--morphdrop_execution", "static",
                "--morphdrop_drop_scope", "decoder",
                "--morphdrop_mode", "premium_calibrated",
                "--morphdrop_mask_path", str(mask_file),
                "--no_morphdrop_nearest_language_fallback",
                "--num_trials", "0",
            ]
            if args.force_cpu:
                cmd.append("--force_cpu")
            run(cmd, lang_out / "logs" / "test_evaluation.log", args.verbose_workers)

        rec = json.loads(expected.read_text(encoding="utf-8"))
        eff = rec.get("efficiency", {}) or {}
        full_path = eval_root / pair / args.dataset / "ctx1" / f"full_depth_seed{args.seed}_scores.json"
        full = json.loads(full_path.read_text(encoding="utf-8"))
        full_eff = full.get("efficiency", {}) or {}
        throughput = extract_throughput(eff)
        full_throughput = extract_throughput(full_eff)
        throughput_speedup_pct = (
            100.0 * (throughput / full_throughput - 1.0)
            if throughput is not None and full_throughput not in (None, 0.0)
            else None
        )
        aggregate.append({
            "source_lang": src,
            "target_lang": tgt,
            "lang_pair": pair,
            "method": "CULL-MT-Greedy (adapted, no healing)",
            "mask": ",".join(map(str, mask_payload["selected_mask"])),
            "candidate_layers": args.candidate_layers,
            "drop_layers": args.drop_layers,
            "calibration_examples_max": args.calibration_max_examples,
            "objective": args.objective,
            "bleu": rec.get("bleu"),
            "chrf": rec.get("chrf"),
            "full_bleu": full.get("bleu"),
            "full_chrf": full.get("chrf"),
            "chrf_retention_pct": (100.0 * float(rec.get("chrf", 0.0)) / float(full.get("chrf", 1.0))) if float(full.get("chrf", 0.0)) else None,
            "generated_tokens_per_example": eff.get("mean_generated_tokens_per_example"),
            "full_generated_tokens_per_example": full_eff.get("mean_generated_tokens_per_example"),
            "examples_per_second": eff.get("overall_examples_per_second"),
            "full_examples_per_second": full_eff.get("overall_examples_per_second"),
            "throughput_tokens_per_second": throughput,
            "full_throughput_tokens_per_second": full_throughput,
            "throughput_speedup_pct": throughput_speedup_pct,
            "peak_gpu_allocated_mb": eff.get("peak_gpu_allocated_mb"),
            "full_peak_gpu_allocated_mb": full_eff.get("peak_gpu_allocated_mb"),
            "active_decoder_layers": eff.get("mean_active_decoder_layers"),
            "calibration_file": str(cal_file),
            "test_file": str(test_file),
        })

    summary = out / "cull_mt_baseline_summary.csv"
    fields = list(aggregate[0].keys()) if aggregate else []
    with summary.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(aggregate)
    print(f"[cull-run] wrote {summary}")


if __name__ == "__main__":
    main()
