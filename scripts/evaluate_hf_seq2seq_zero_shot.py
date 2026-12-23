#!/usr/bin/env python3
"""
scripts/evaluate_hf_seq2seq_zero_shot.py
========================================

Zero-shot inference-only evaluation for raw Hugging Face encoder-decoder MT
models under the same policy-folder style used by the existing pipeline.

This script is additive: it does not modify the original evaluate.py pipeline.
It supports raw checkpoints prepared by:
  scripts/prepare_zero_shot_seq2seq_policy_checkpoints.py

Supported families:
  - NLLB-200
  - M2M-100
  - mBART-50
  - mT5/T5-style text-to-text models

Layer-dropping ablations:
  --morphdrop_drop_scope encoder
  --morphdrop_drop_scope decoder
  --morphdrop_drop_scope both

Policy folder names:
  full_depth          -> no dropping
  uniform_random_*    -> uniform_random
  uniform_fixed_drop  -> uniform_fixed
  global_rc_drop      -> global_rc
  morphdrop_premium   -> premium_calibrated
  morphdrop           -> mask_json/heuristic
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")
for lg in ["pytorch_lightning", "lightning", "huggingface_hub", "transformers"]:
    logging.getLogger(lg).setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import sacrebleu
import torch
from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer

from ladbc.training.morphdrop import build_morphdrop, batch_frag_rate as morphdrop_batch_frag


FLORES_TO_SHORT = {
    "eng_Latn": "en",
    "tur_Latn": "tr",
    "deu_Latn": "de",
    "fra_Latn": "fr",
    "spa_Latn": "es",
    "ita_Latn": "it",
    "por_Latn": "pt",
    "rus_Cyrl": "ru",
    "arb_Arab": "ar",
    "zho_Hans": "zh",
    "jpn_Jpan": "ja",
    "kor_Hang": "ko",
    "vie_Latn": "vi",
    "ind_Latn": "id",
    "swh_Latn": "sw",
    "hin_Deva": "hi",
    "urd_Arab": "ur",
}

MBART50_CODES = {
    "en": "en_XX", "tr": "tr_TR", "de": "de_DE", "fr": "fr_XX", "es": "es_XX",
    "it": "it_IT", "pt": "pt_XX", "ru": "ru_RU", "ar": "ar_AR", "zh": "zh_CN",
    "ja": "ja_XX", "ko": "ko_KR", "hi": "hi_IN",
}

LANG_NAMES = {
    "en": "English", "tr": "Turkish", "de": "German", "fr": "French", "es": "Spanish",
    "it": "Italian", "pt": "Portuguese", "ru": "Russian", "ar": "Arabic", "zh": "Chinese",
    "ja": "Japanese", "ko": "Korean", "vi": "Vietnamese", "id": "Indonesian",
    "sw": "Swahili", "hi": "Hindi", "ur": "Urdu",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--runs_dir", required=True)
    p.add_argument("--backbone", default="")
    p.add_argument("--model_family", default="auto", choices=["auto", "nllb", "m2m100", "mbart", "mt5", "t5"])
    p.add_argument("--test_file", required=True)
    p.add_argument("--source_lang", required=True)
    p.add_argument("--target_lang", default="eng_Latn")
    p.add_argument("--lang_pair", required=True)
    p.add_argument("--dataset", required=True, choices=["jw300", "flores200"])
    p.add_argument("--context_len", type=int, default=1)
    p.add_argument("--reference_strategy", default="full_depth")
    p.add_argument("--eval_output_dir", default="eval_zero_shot_seq2seq")
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--num_trials", type=int, default=1000)
    p.add_argument("--eval_max_examples", type=int, default=0)
    p.add_argument("--profile_warmup_batches", type=int, default=2)
    p.add_argument("--morphdrop_execution", type=str, default="static", choices=["static", "dynamic"],
                   help="static physically removes selected layers once per strategy (recommended for latency/memory); dynamic swaps layers per batch.")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--force_cpu", action="store_true")

    # mT5/T5 prompt template. {src_lang}, {tgt_lang}, {src_name}, {tgt_name}, {text}
    p.add_argument(
        "--text2text_prompt_template",
        default="translate {src_name} to {tgt_name}: {text}",
        help="Prompt template used for mT5/T5-style text-to-text models.",
    )

    # MORPH-DROP settings; kept compatible with the original pipeline.
    p.add_argument("--morphdrop_mask_path", type=str, default="")
    p.add_argument("--morphdrop_global_rc_path", type=str, default="mda_validation/layer_curves.tsv")
    p.add_argument("--morphdrop_mode", type=str, default="heuristic",
                   choices=["heuristic", "mask_json", "uniform_fixed", "uniform_random", "global_rc", "premium_calibrated", "angular_block", "deepest_block"])
    p.add_argument("--morphdrop_low", type=float, default=1.5)
    p.add_argument("--morphdrop_mid", type=float, default=2.0)
    p.add_argument("--morphdrop_high", type=float, default=2.5)
    p.add_argument("--morphdrop_keep_low", type=float, default=0.58)
    p.add_argument("--morphdrop_keep_mid", type=float, default=0.67)
    p.add_argument("--morphdrop_keep_high", type=float, default=0.83)
    p.add_argument("--morphdrop_keep_vhigh", type=float, default=1.0)
    p.add_argument("--morphdrop_protect_first_n", type=int, default=2)
    p.add_argument("--morphdrop_protect_last_n", type=int, default=1)
    p.add_argument("--morphdrop_candidate_start_frac", type=float, default=0.50)
    p.add_argument("--morphdrop_uniform_drop_prob", type=float, default=0.20)
    p.add_argument("--morphdrop_uniform_keep_frac", type=float, default=0.9167)
    p.add_argument("--morphdrop_uniform_seed", type=int, default=42)
    p.add_argument("--uniform_fixed_keep_frac", "--morphdrop_uniform_fixed_keep_frac", dest="uniform_fixed_keep_frac", type=float, default=None,
                   help="Uniform-FixedDrop only: fraction of layers to keep. Separate from MORPH-DROP/Uniform-RandomDrop. Falls back to --morphdrop_uniform_keep_frac if omitted.")
    p.add_argument("--uniform_fixed_drop_layers", "--morphdrop_uniform_fixed_drop_layers", dest="uniform_fixed_drop_layers", type=int, default=None,
                   help="Uniform-FixedDrop only: exact number of layers to drop. Overrides --uniform_fixed_keep_frac.")
    p.add_argument("--uniform_fixed_strategy", "--morphdrop_uniform_fixed_strategy", dest="uniform_fixed_strategy", type=str, default="top",
                   choices=["top", "bottom", "middle", "alternate"],
                   help="Uniform-FixedDrop only: Sajjad-style position strategy for fixed layer removal.")
    p.add_argument("--uniform_fixed_protect_first_n", "--morphdrop_uniform_fixed_protect_first_n", dest="uniform_fixed_protect_first_n", type=int, default=0,
                   help="Uniform-FixedDrop only: protect this many lowest layers.")
    p.add_argument("--uniform_fixed_protect_last_n", "--morphdrop_uniform_fixed_protect_last_n", dest="uniform_fixed_protect_last_n", type=int, default=1,
                   help="Uniform-FixedDrop only: protect this many highest layers.")
    p.add_argument("--uniform_fixed_candidate_start_frac", "--morphdrop_uniform_fixed_candidate_start_frac", dest="uniform_fixed_candidate_start_frac", type=float, default=0.0,
                   help="Uniform-FixedDrop only: earliest candidate layer fraction.")
    p.add_argument("--angular_block_mask_path", "--morphdrop_angular_block_mask_path", dest="angular_block_mask_path", type=str, default="",
                   help="Gromov et al. angular-block baseline: JSON mask from calibrate_angular_blockdrop.py.")
    p.add_argument("--angular_block_drop_layers", "--morphdrop_angular_block_drop_layers", dest="angular_block_drop_layers", type=int, default=None,
                   help="Gromov et al. angular/deepest block baseline: exact number of contiguous layers to drop.")
    p.add_argument("--angular_block_keep_frac", "--morphdrop_angular_block_keep_frac", dest="angular_block_keep_frac", type=float, default=None,
                   help="Gromov et al. angular/deepest block baseline: fraction of layers to keep if drop_layers is not set.")
    p.add_argument("--angular_block_protect_first_n", "--morphdrop_angular_block_protect_first_n", dest="angular_block_protect_first_n", type=int, default=0,
                   help="Gromov et al. block baseline: protect this many shallow layers.")
    p.add_argument("--angular_block_protect_last_n", "--morphdrop_angular_block_protect_last_n", dest="angular_block_protect_last_n", type=int, default=1,
                   help="Gromov et al. block baseline: protect this many final layers; default protects the final layer.")
    p.add_argument("--angular_block_candidate_start_frac", "--morphdrop_angular_block_candidate_start_frac", dest="angular_block_candidate_start_frac", type=float, default=0.0,
                   help="Gromov et al. block baseline: earliest legal block start as fraction of depth.")
    p.add_argument("--angular_block_fallback", "--morphdrop_angular_block_fallback", dest="angular_block_fallback", type=str, default="deepest", choices=["deepest", "error"],
                   help="If angular_block has no valid mask, fall back to deepest_block or raise an error.")
    p.add_argument("--morphdrop_premium_default", type=float, default=1.0)
    p.add_argument("--no_morphdrop_nearest_language_fallback", action="store_true")
    p.add_argument("--morphdrop_drop_scope", type=str, default="encoder", choices=["encoder", "decoder", "both"])
    p.add_argument("--morphdrop_apply_to_decoder", action="store_true", help="Alias for --morphdrop_drop_scope both.")
    p.add_argument("--morphdrop_decoder_protect_first_n", type=int, default=None)
    p.add_argument("--morphdrop_decoder_protect_last_n", type=int, default=None)
    p.add_argument("--morphdrop_decoder_candidate_start_frac", type=float, default=None)
    return p.parse_args()


def device_from_args(args: argparse.Namespace) -> torch.device:
    if args.force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def dtype_from_args(args: argparse.Namespace):
    if args.torch_dtype == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.torch_dtype]


def cuda_sync(device: torch.device) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def discover_checkpoints_for_seed(runs_dir: str, epoch_subdir: str, seed: int) -> dict[str, str]:
    found: dict[str, str] = {}
    root = Path(runs_dir)
    for strategy_dir in sorted(root.iterdir()):
        if not strategy_dir.is_dir():
            continue
        strategy = strategy_dir.name
        seed_dir = strategy_dir / f"seed_{seed}"
        if not seed_dir.exists():
            alts = sorted(
                [d for d in strategy_dir.iterdir() if d.is_dir() and d.name.startswith("seed_")],
                key=lambda d: int(d.name.split("_")[-1]),
            )
            if not alts:
                continue
            seed_dir = alts[0]
        ckpt = seed_dir / epoch_subdir
        if ckpt.exists():
            found[strategy] = str(ckpt)
    return found


def morphdrop_args_for_strategy(args: argparse.Namespace, strategy: str) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(args))
    name = strategy.lower()

    if name in {"full_depth", "full", "random", "sort", "packing", "dynamic_padding", "bucket_only"}:
        ns.use_morphdrop = False
        return ns

    ns.use_morphdrop = True
    if "uniform_random" in name:
        ns.morphdrop_mode = "uniform_random"
    elif "uniform_fixed" in name or name == "uniform_drop":
        ns.morphdrop_mode = "uniform_fixed"
    elif "global_rc" in name:
        ns.morphdrop_mode = "global_rc"
        ns.morphdrop_mask_path = getattr(ns, "morphdrop_global_rc_path", "mda_validation/layer_curves.tsv")
    elif "angular" in name or "similarity" in name or "gromov" in name:
        ns.morphdrop_mode = "angular_block"
        if getattr(ns, "angular_block_mask_path", ""):
            ns.morphdrop_mask_path = ns.angular_block_mask_path
    elif "deepest" in name or "simple_block" in name:
        ns.morphdrop_mode = "deepest_block"
    elif "premium" in name or "pc_morphdrop" in name:
        ns.morphdrop_mode = "premium_calibrated"
    elif "morphdrop" in name:
        ns.morphdrop_mode = "mask_json" if getattr(ns, "morphdrop_mask_path", "") else "heuristic"
    else:
        ns.use_morphdrop = False
    return ns


def load_test_data(path: str) -> tuple[list[str], list[str]]:
    df = pd.read_csv(path, sep="\t")
    if "input" not in df.columns or "target" not in df.columns:
        raise ValueError(f"{path} must contain columns 'input' and 'target'")
    df = df.dropna(subset=["input", "target"])
    return df["input"].astype(str).tolist(), df["target"].astype(str).tolist()


def short_lang(code: str) -> str:
    if code in FLORES_TO_SHORT:
        return FLORES_TO_SHORT[code]
    if "_" in code:
        return code.split("_", 1)[0].lower()
    return code.lower()


def lang_name(code: str) -> str:
    return LANG_NAMES.get(short_lang(code), short_lang(code))


def infer_model_family(args: argparse.Namespace, ckpt_dir: str) -> str:
    if args.model_family != "auto":
        return args.model_family
    try:
        cfg = AutoConfig.from_pretrained(ckpt_dir, trust_remote_code=args.trust_remote_code, local_files_only=True)
        mt = str(getattr(cfg, "model_type", "")).lower()
    except Exception:
        mt = ""
    b = (args.backbone or ckpt_dir).lower()
    blob = f"{b} {mt}"
    if "nllb" in blob:
        return "nllb"
    if "m2m" in blob:
        return "m2m100"
    if "mbart" in blob:
        return "mbart"
    if "mt5" in blob:
        return "mt5"
    if "t5" in blob:
        return "t5"
    return "nllb"  # sensible default for your current pipeline


def set_tokenizer_language(tokenizer, family: str, source_lang: str, target_lang: str) -> None:
    src_short = short_lang(source_lang)
    tgt_short = short_lang(target_lang)

    if family == "nllb":
        try:
            tokenizer.src_lang = source_lang
            tokenizer.tgt_lang = target_lang
        except Exception:
            pass
    elif family == "m2m100":
        try:
            tokenizer.src_lang = src_short
            tokenizer.tgt_lang = tgt_short
        except Exception:
            pass
    elif family == "mbart":
        try:
            tokenizer.src_lang = MBART50_CODES.get(src_short, source_lang)
            tokenizer.tgt_lang = MBART50_CODES.get(tgt_short, target_lang)
        except Exception:
            pass


def forced_bos_id(tokenizer, family: str, target_lang: str) -> int | None:
    tgt_short = short_lang(target_lang)
    candidates = []
    if family == "nllb":
        candidates = [target_lang, tgt_short]
    elif family == "m2m100":
        if hasattr(tokenizer, "get_lang_id"):
            try:
                return int(tokenizer.get_lang_id(tgt_short))
            except Exception:
                pass
        candidates = [tgt_short, target_lang]
    elif family == "mbart":
        candidates = [MBART50_CODES.get(tgt_short, target_lang), target_lang, tgt_short]
    else:
        return None

    for tok in candidates:
        try:
            tid = tokenizer.convert_tokens_to_ids(tok)
            if tid is not None and int(tid) >= 0 and tid != getattr(tokenizer, "unk_token_id", None):
                return int(tid)
        except Exception:
            pass
    return None


def maybe_prompt_sources(sources: list[str], family: str, args: argparse.Namespace) -> list[str]:
    if family not in {"mt5", "t5"}:
        return sources
    src_name = lang_name(args.source_lang)
    tgt_name = lang_name(args.target_lang)
    return [
        args.text2text_prompt_template.format(
            src_lang=args.source_lang,
            tgt_lang=args.target_lang,
            src_name=src_name,
            tgt_name=tgt_name,
            text=s,
        )
        for s in sources
    ]


def load_model(ckpt_dir: str, args: argparse.Namespace, device: torch.device):
    family = infer_model_family(args, ckpt_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        ckpt_dir,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
        local_files_only=True,
    )
    set_tokenizer_language(tokenizer, family, args.source_lang, args.target_lang)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSeq2SeqLM.from_pretrained(
        ckpt_dir,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=dtype_from_args(args),
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    return tokenizer, model, family


def sum_nonpad_lengths(x: torch.Tensor, pad_token_id: int | None) -> tuple[int, int, list[int]]:
    if pad_token_id is None:
        lens = [int(x.shape[-1])] * int(x.shape[0])
    else:
        lens = x.ne(pad_token_id).sum(dim=1).detach().cpu().tolist()
        lens = [int(v) for v in lens]
    return int(sum(lens)), int(sum(v * v for v in lens)), lens


def get_encoder(model):
    if hasattr(model, "get_encoder"):
        try:
            return model.get_encoder()
        except Exception:
            pass
    if hasattr(model, "model") and hasattr(model.model, "encoder"):
        return model.model.encoder
    if hasattr(model, "encoder"):
        return model.encoder
    return None


def infer_dims(model) -> dict[str, int]:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return {}
    d_model = getattr(cfg, "d_model", None) or getattr(cfg, "hidden_size", None) or getattr(cfg, "model_dim", None)
    enc_ffn = getattr(cfg, "encoder_ffn_dim", None) or getattr(cfg, "ffn_dim", None) or getattr(cfg, "d_ff", None)
    dec_ffn = getattr(cfg, "decoder_ffn_dim", None) or getattr(cfg, "ffn_dim", None) or getattr(cfg, "d_ff", None)
    if d_model and not enc_ffn:
        enc_ffn = 4 * int(d_model)
    if d_model and not dec_ffn:
        dec_ffn = 4 * int(d_model)
    return {
        "d_model": int(d_model or 0),
        "encoder_ffn_dim": int(enc_ffn or 0),
        "decoder_ffn_dim": int(dec_ffn or 0),
        "encoder_layers": int(getattr(cfg, "encoder_layers", 0) or getattr(cfg, "num_encoder_layers", 0) or getattr(cfg, "num_layers", 0) or 0),
        "decoder_layers": int(getattr(cfg, "decoder_layers", 0) or getattr(cfg, "num_decoder_layers", 0) or getattr(cfg, "num_layers", 0) or 0),
        "vocab_size": int(getattr(cfg, "vocab_size", 0) or 0),
    }


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b and b > 0 else 0.0


def estimate_flops(model, totals, full_enc, active_enc, full_dec, active_dec, num_beams):
    dims = infer_dims(model)
    d = dims.get("d_model", 0)
    enc_ffn = dims.get("encoder_ffn_dim", 0)
    dec_ffn = dims.get("decoder_ffn_dim", 0)
    vocab = dims.get("vocab_size", 0)
    if d <= 0 or enc_ffn <= 0 or dec_ffn <= 0:
        return {"estimated_flops_available": False}

    src_tok = float(totals.get("source_tokens", 0))
    gen_tok = float(totals.get("generated_tokens", 0))
    src_sq = float(totals.get("source_tokens_squared_sum", 0))
    gen_sq = float(totals.get("generated_tokens_squared_sum", 0))
    src_x_gen = float(totals.get("source_x_generated_tokens_sum", 0))
    beam = max(1, int(num_beams))

    enc_per_layer = (8.0 * src_tok * d * d) + (4.0 * src_sq * d) + (4.0 * src_tok * d * enc_ffn)
    full_encoder = float(full_enc) * enc_per_layer
    used_encoder = float(active_enc) * enc_per_layer

    dec_linear_ffn = (16.0 * gen_tok * d * d) + (4.0 * gen_tok * d * dec_ffn)
    dec_attention = (4.0 * gen_sq * d) + (4.0 * src_x_gen * d)
    dec_per_layer = float(beam) * (dec_linear_ffn + dec_attention)
    full_decoder = float(full_dec) * dec_per_layer
    used_decoder = float(active_dec) * dec_per_layer
    lm_head = float(beam) * (2.0 * gen_tok * d * vocab) if vocab > 0 else 0.0

    full_total = full_encoder + full_decoder + lm_head
    used_total = used_encoder + used_decoder + lm_head
    saved = max(0.0, full_total - used_total)
    return {
        "estimated_flops_available": True,
        "flops_estimator": "algorithmic_seq2seq_estimate",
        "estimated_full_encoder_flops": full_encoder,
        "estimated_used_encoder_flops": used_encoder,
        "estimated_full_decoder_generation_flops": full_decoder,
        "estimated_used_decoder_generation_flops": used_decoder,
        "estimated_lm_head_flops": lm_head,
        "estimated_full_inference_flops": full_total,
        "estimated_used_inference_flops": used_total,
        "estimated_saved_inference_flops": saved,
        "estimated_encoder_flops_saved_frac": safe_div(full_encoder - used_encoder, full_encoder),
        "estimated_decoder_flops_saved_frac": safe_div(full_decoder - used_decoder, full_decoder),
        "estimated_overall_flops_saved_frac": safe_div(saved, full_total),
        "estimated_used_inference_tflops": used_total / 1e12,
        "estimated_full_inference_tflops": full_total / 1e12,
    }


def parameter_stats(model) -> dict[str, int]:
    total = sum(int(p.numel()) for p in model.parameters())
    trainable = sum(int(p.numel()) for p in model.parameters() if p.requires_grad)
    return {"model_parameters": total, "trainable_parameters": trainable}


def memory_stats(device: torch.device) -> dict[str, float]:
    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        return {"peak_gpu_allocated_mb": 0.0, "peak_gpu_reserved_mb": 0.0}
    return {
        "peak_gpu_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
    }


def build_dropper(model, ns):
    if not getattr(ns, "use_morphdrop", False):
        return None
    return build_morphdrop(
        model=model,
        enabled=True,
        mask_path=getattr(ns, "morphdrop_mask_path", ""),
        mode=getattr(ns, "morphdrop_mode", "heuristic"),
        low=getattr(ns, "morphdrop_low", 1.5),
        mid=getattr(ns, "morphdrop_mid", 2.0),
        high=getattr(ns, "morphdrop_high", 2.5),
        keep_frac_low=getattr(ns, "morphdrop_keep_low", 0.58),
        keep_frac_mid=getattr(ns, "morphdrop_keep_mid", 0.67),
        keep_frac_high=getattr(ns, "morphdrop_keep_high", 0.83),
        keep_frac_vhigh=getattr(ns, "morphdrop_keep_vhigh", 1.0),
        protect_first_n=getattr(ns, "morphdrop_protect_first_n", 2),
        protect_last_n=getattr(ns, "morphdrop_protect_last_n", 1),
        candidate_start_frac=getattr(ns, "morphdrop_candidate_start_frac", 0.50),
        uniform_drop_prob=getattr(ns, "morphdrop_uniform_drop_prob", 0.20),
        uniform_keep_frac=getattr(ns, "morphdrop_uniform_keep_frac", 0.9167),
        uniform_seed=getattr(ns, "morphdrop_uniform_seed", 42),
        uniform_fixed_keep_frac=getattr(ns, "uniform_fixed_keep_frac", None),
        uniform_fixed_drop_layers=getattr(ns, "uniform_fixed_drop_layers", None),
        uniform_fixed_strategy=getattr(ns, "uniform_fixed_strategy", "top"),
        uniform_fixed_protect_first_n=getattr(ns, "uniform_fixed_protect_first_n", 0),
        uniform_fixed_protect_last_n=getattr(ns, "uniform_fixed_protect_last_n", 1),
        uniform_fixed_candidate_start_frac=getattr(ns, "uniform_fixed_candidate_start_frac", 0.0),
        angular_block_mask_path=getattr(ns, "angular_block_mask_path", ""),
        angular_block_drop_layers=getattr(ns, "angular_block_drop_layers", None),
        angular_block_keep_frac=getattr(ns, "angular_block_keep_frac", None),
        angular_block_protect_first_n=getattr(ns, "angular_block_protect_first_n", 0),
        angular_block_protect_last_n=getattr(ns, "angular_block_protect_last_n", 1),
        angular_block_candidate_start_frac=getattr(ns, "angular_block_candidate_start_frac", 0.0),
        angular_block_fallback=getattr(ns, "angular_block_fallback", "deepest"),
        premium_default=getattr(ns, "morphdrop_premium_default", 1.0),
        nearest_language_fallback=not getattr(ns, "no_morphdrop_nearest_language_fallback", False),
        drop_scope=("both" if getattr(ns, "morphdrop_apply_to_decoder", False) else getattr(ns, "morphdrop_drop_scope", "encoder")),
        apply_to_decoder=getattr(ns, "morphdrop_apply_to_decoder", False),
        decoder_protect_first_n=getattr(ns, "morphdrop_decoder_protect_first_n", None),
        decoder_protect_last_n=getattr(ns, "morphdrop_decoder_protect_last_n", None),
        decoder_candidate_start_frac=getattr(ns, "morphdrop_decoder_candidate_start_frac", None),
    )


@torch.no_grad()
def translate_batch(texts, tokenizer, model, family, dropper, args, device):
    prompts = maybe_prompt_sources(texts, family, args)
    t0 = time.perf_counter()
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
    tokenization_time = time.perf_counter() - t0

    src_tokens, src_sq, src_lens = sum_nonpad_lengths(enc["input_ids"], tokenizer.pad_token_id)
    frag = morphdrop_batch_frag(texts, enc["input_ids"], pad_token_id=tokenizer.pad_token_id)

    gen_kwargs: dict[str, Any] = dict(
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        return_dict_in_generate=True,
    )
    bos = forced_bos_id(tokenizer, family, args.target_lang)
    if bos is not None:
        gen_kwargs["forced_bos_token_id"] = bos

    ctx = (lambda: dropper.adapt(frag, [args.source_lang] * len(texts))) if dropper is not None else torch.no_grad
    encoder = get_encoder(model)

    encoder_time = 0.0
    decoder_time = 0.0
    used_split = False
    fallback = ""

    if encoder is not None:
        try:
            with ctx():
                cuda_sync(device)
                e0 = time.perf_counter()
                encoder_outputs = encoder(
                    input_ids=enc["input_ids"],
                    attention_mask=enc.get("attention_mask"),
                    return_dict=True,
                )
                cuda_sync(device)
                encoder_time = time.perf_counter() - e0

                cuda_sync(device)
                d0 = time.perf_counter()
                out = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc.get("attention_mask"),
                    encoder_outputs=encoder_outputs,
                    **gen_kwargs,
                )
                cuda_sync(device)
                decoder_time = time.perf_counter() - d0
            used_split = True
            gen_time = encoder_time + decoder_time
        except Exception as exc:
            fallback = f"{type(exc).__name__}:{exc}"
            cuda_sync(device)
            g0 = time.perf_counter()
            with ctx():
                out = model.generate(**enc, **gen_kwargs)
            cuda_sync(device)
            gen_time = time.perf_counter() - g0
    else:
        fallback = "encoder_not_found"
        cuda_sync(device)
        g0 = time.perf_counter()
        with ctx():
            out = model.generate(**enc, **gen_kwargs)
        cuda_sync(device)
        gen_time = time.perf_counter() - g0

    seqs = out.sequences
    gen_tokens, gen_sq, gen_lens = sum_nonpad_lengths(seqs, tokenizer.pad_token_id)
    src_x_gen = int(sum(s * g for s, g in zip(src_lens, gen_lens)))
    hyps = tokenizer.batch_decode(seqs, skip_special_tokens=True)

    return hyps, {
        "batch_examples": len(texts),
        "source_tokens": int(src_tokens),
        "generated_tokens": int(gen_tokens),
        "total_tokens": int(src_tokens + gen_tokens),
        "source_tokens_squared_sum": int(src_sq),
        "generated_tokens_squared_sum": int(gen_sq),
        "source_x_generated_tokens_sum": int(src_x_gen),
        "tokenization_time_sec": float(tokenization_time),
        "encoder_time_sec": float(encoder_time),
        "decoder_time_sec": float(decoder_time),
        "generation_time_sec": float(gen_time),
        "batch_wall_time_sec": float(tokenization_time + gen_time),
        "frag_rate": float(frag),
        "used_split_encoder_path": bool(used_split),
        "split_encoder_fallback_reason": fallback,
    }


def score_translations(hyps, refs):
    bleu = max(
        sacrebleu.corpus_bleu(hyps, [refs]).score,
        sacrebleu.corpus_bleu(hyps, [refs], tokenize="spm").score,
    )
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    return bleu, chrf


def corpus_metric(name, hyps, refs):
    if name == "bleu":
        return score_translations(hyps, refs)[0]
    if name == "chrf":
        return score_translations(hyps, refs)[1]
    raise ValueError(name)


def paired_approx_rand_test(base, prop, refs, metric="chrf", num_trials=1000, seed=42):
    rng = random.Random(seed)
    base_score = corpus_metric(metric, base, refs)
    prop_score = corpus_metric(metric, prop, refs)
    observed = prop_score - base_score
    count = 0
    n = len(refs)
    for _ in range(num_trials):
        a, b = [], []
        for i in range(n):
            if rng.random() < 0.5:
                a.append(prop[i]); b.append(base[i])
            else:
                a.append(base[i]); b.append(prop[i])
        if corpus_metric(metric, a, refs) - corpus_metric(metric, b, refs) >= observed:
            count += 1
    return {"baseline": base_score, "proposed": prop_score, "delta": observed, "p_value": (count + 1) / (num_trials + 1)}


def sig_stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def save_json(x, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(x, f, indent=2)


def save_translations(hyps, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for h in hyps:
            f.write(h.strip() + "\n")


def save_summary_csv(records, path):
    if not records:
        return
    keys = []
    for r in records:
        for k, v in r.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                if k not in keys:
                    keys.append(k)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in keys})


def format_efficiency(m):
    return (
        f"overall_ex/s={m.get('overall_examples_per_second', 0):.2f}  "
        f"overall_tok/s={m.get('overall_total_tokens_per_second', 0):.1f}  "
        f"gen_tok/ex={m.get('mean_generated_tokens_per_example', 0):.1f}  "
        f"dec_ms/tok={m.get('decoder_ms_per_generated_token', 0):.3f}  "
        f"time={m.get('actual_inference_time_sec', 0):.2f}s  "
        f"enc={m.get('actual_encoder_time_sec', 0):.2f}s  "
        f"dec={m.get('actual_decoder_time_sec', 0):.2f}s  "
        f"enc_layers={m.get('mean_active_encoder_layers', 0):.2f}  "
        f"dec_layers={m.get('mean_active_decoder_layers', 0):.2f}  "
        f"enc_saved≈{100*m.get('approx_encoder_layer_flops_saved_frac', 0):.1f}%  "
        f"dec_saved≈{100*m.get('approx_decoder_layer_flops_saved_frac', 0):.1f}%  "
        f"overall_saved≈{100*m.get('estimated_overall_flops_saved_frac', 0):.1f}%  "
        f"TFLOPs≈{m.get('estimated_used_inference_tflops', 0):.3f}  "
        f"peak_mem={m.get('peak_gpu_allocated_mb', 0):.0f}MB"
    )


@torch.no_grad()
def generate_translations(ckpt, args, strategy_args, sources, device):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    load_t0 = time.perf_counter()
    tokenizer, model, family = load_model(ckpt, args, device)

    load_time = time.perf_counter() - load_t0

    # Deployment overhead for physically constructing the pruned model.
    physical_pruning_time_sec = 0.0
    physical_pruning_time_min = 0.0
    
    
    
    
    
    
    
    dims = infer_dims(model)
    n_enc = dims.get("encoder_layers", 0)
    n_dec = dims.get("decoder_layers", 0)

    dropper = build_dropper(model, strategy_args)
    if dropper is not None:
        # Preserve original depths for reporting; static pruning updates the
        # manager's active depths but these variables remain the full-depth reference.
        n_enc = getattr(dropper, "n_encoder_layers", n_enc)
        n_dec = getattr(dropper, "n_decoder_layers", n_dec)

        if str(getattr(args, "morphdrop_execution", "static")).lower() == "static":
            # This evaluator handles one language pair at a time, so a single
            # representative mask is valid for the entire run. Physical pruning
            # removes parameters and Python-loop iterations; per-batch identity
            # replacement cannot realize parameter-memory savings.
            probe_texts = sources[:max(1, min(len(sources), args.batch_size))]
            probe_prompts = maybe_prompt_sources(probe_texts, family, args)
            probe = tokenizer(
                probe_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
            )
            probe_frag = morphdrop_batch_frag(
                probe_texts, probe["input_ids"], pad_token_id=tokenizer.pad_token_id
            )






            #report = dropper.materialize_static(probe_frag, [args.source_lang] * len(probe_texts))
            #print(f"    [execution] static physical pruning: {report}", flush=True)

            report = dropper.materialize_static(
                probe_frag,
                [args.source_lang] * len(probe_texts),
            )

            physical_pruning_time_sec = float(
                report.get("physical_pruning_time_sec", 0.0)
            )
            physical_pruning_time_min = float(
                report.get("physical_pruning_time_min", 0.0)
            )

            print(
                f"    [execution] static physical pruning: {report}",
                flush=True,
            )

            print(
                f"    [deployment-overhead] "
                f"physical_pruning_time="
                f"{physical_pruning_time_sec:.6f}s "
                f"({physical_pruning_time_min:.6f} min)",
                flush=True,
            )
























            del probe
            gc.collect()
            if torch.cuda.is_available() and str(device).startswith("cuda"):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        else:
            print("    [execution] dynamic per-batch layer replacement", flush=True)

    warm = max(0, int(args.profile_warmup_batches))
    if warm > 0 and len(sources) > 0:
        warm_n = min(len(sources), warm * args.batch_size)
        print(f"    [warmup] running {warm_n} examples before timed profiling", flush=True)
        for i in range(0, warm_n, args.batch_size):
            _h, _m = translate_batch(sources[i:i + args.batch_size], tokenizer, model, family, dropper, args, device)
        cuda_sync(device)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        if dropper is not None and hasattr(dropper, "reset_stats"):
            dropper.reset_stats()

    totals = {
        "n_examples": 0, "n_batches": 0,
        "source_tokens": 0, "generated_tokens": 0, "total_tokens": 0,
        "source_tokens_squared_sum": 0, "generated_tokens_squared_sum": 0,
        "source_x_generated_tokens_sum": 0,
        "tokenization_time_sec": 0.0, "encoder_time_sec": 0.0, "decoder_time_sec": 0.0,
        "generation_time_sec": 0.0, "batch_wall_time_sec": 0.0,
        "split_encoder_batches": 0,
    }
    frag_rates = []
    fallbacks = []
    hyps = []

    eval_t0 = time.perf_counter()
    for i in range(0, len(sources), args.batch_size):
        batch = sources[i:i + args.batch_size]
        h, bm = translate_batch(batch, tokenizer, model, family, dropper, args, device)
        hyps.extend(h)
        totals["n_examples"] += int(bm["batch_examples"])
        totals["n_batches"] += 1
        for k in ["source_tokens", "generated_tokens", "total_tokens",
                  "source_tokens_squared_sum", "generated_tokens_squared_sum", "source_x_generated_tokens_sum"]:
            totals[k] += int(bm[k])
        for k in ["tokenization_time_sec", "encoder_time_sec", "decoder_time_sec", "generation_time_sec", "batch_wall_time_sec"]:
            totals[k] += float(bm.get(k, 0.0))
        if bm.get("used_split_encoder_path", False):
            totals["split_encoder_batches"] += 1
        if bm.get("split_encoder_fallback_reason"):
            fallbacks.append(str(bm["split_encoder_fallback_reason"]))
        frag_rates.append(float(bm.get("frag_rate", 0.0)))
        done = min(i + args.batch_size, len(sources))
        if done % 500 == 0 or done == len(sources):
            print(f"    {done}/{len(sources)} examples translated", flush=True)

    eval_wall = time.perf_counter() - eval_t0
    md = dropper.epoch_stats() if dropper is not None else {}

    if dropper is None:
        mean_enc_skip = 0.0
        mean_enc_active = float(n_enc)
        mean_dec_skip = 0.0
        mean_dec_active = float(n_dec)
        enc_saved = dec_saved = pct_reduced = 0.0
    else:
        mean_enc_skip = float(md.get("morphdrop_mean_skipped_encoder_layers", md.get("morphdrop_mean_skipped_layers", 0.0)))
        mean_enc_active = float(md.get("morphdrop_mean_active_encoder_layers", max(0.0, n_enc - mean_enc_skip)))
        mean_dec_skip = float(md.get("morphdrop_mean_skipped_decoder_layers", 0.0))
        mean_dec_active = float(md.get("morphdrop_mean_active_decoder_layers", max(0.0, n_dec - mean_dec_skip)))
        enc_saved = float(md.get("morphdrop_encoder_flops_saved", safe_div(mean_enc_skip, max(1, n_enc))))
        dec_saved = float(md.get("morphdrop_decoder_flops_saved", safe_div(mean_dec_skip, max(1, n_dec))))
        pct_reduced = float(md.get("morphdrop_pct_batches_reduced", 0.0))

    gen_time = float(totals["generation_time_sec"])
    wall_time = float(totals["batch_wall_time_sec"])
    enc_time = float(totals["encoder_time_sec"])
    dec_time = float(totals["decoder_time_sec"])
    gen_tok = float(totals["generated_tokens"])
    src_tok = float(totals["source_tokens"])
    n_ex = float(max(1, totals["n_examples"]))

    flops = estimate_flops(model, totals, n_enc, mean_enc_active, n_dec, mean_dec_active, args.num_beams)
    used_flops = float(flops.get("estimated_used_inference_flops", 0.0) or 0.0)
    full_flops = float(flops.get("estimated_full_inference_flops", 0.0) or 0.0)

    enc_layer_tok = src_tok * max(mean_enc_active, 0.0)
    dec_layer_tok = gen_tok * max(mean_dec_active, 0.0)
    full_enc_layer_tok = src_tok * max(n_enc, 0.0)
    full_dec_layer_tok = gen_tok * max(n_dec, 0.0)

    perf = {
        "model_family": family,
        "n_examples": int(totals["n_examples"]),
        "n_batches": int(totals["n_batches"]),
        "batch_size": int(args.batch_size),
        "num_beams": int(args.num_beams),
        "max_new_tokens": int(args.max_new_tokens),
        "morphdrop_execution": str(getattr(args, "morphdrop_execution", "static")),
        "model_load_time_sec": round(load_time, 4),
        "physical_pruning_time_sec": round(physical_pruning_time_sec, 6),
        "physical_pruning_time_min": round(physical_pruning_time_min, 6),
        "eval_wall_time_sec": round(eval_wall, 4),
        "tokenization_time_sec": round(float(totals["tokenization_time_sec"]), 4),
        "actual_encoder_time_sec": round(enc_time, 4),
        "actual_decoder_time_sec": round(dec_time, 4),
        "generation_time_sec": round(gen_time, 4),
        "actual_generation_time_sec": round(gen_time, 4),
        "actual_inference_time_sec": round(wall_time, 4),
        "overall_examples_per_second": round(safe_div(totals["n_examples"], wall_time), 4),
        "generation_examples_per_second": round(safe_div(totals["n_examples"], gen_time), 4),
        "overall_source_tokens_per_second": round(safe_div(totals["source_tokens"], wall_time), 4),
        "overall_generated_tokens_per_second": round(safe_div(totals["generated_tokens"], wall_time), 4),
        "overall_total_tokens_per_second": round(safe_div(totals["total_tokens"], wall_time), 4),
        "generated_tokens_per_second": round(safe_div(totals["generated_tokens"], gen_time), 4),
        "decoder_examples_per_second": round(safe_div(totals["n_examples"], dec_time), 4),
        "encoder_examples_per_second": round(safe_div(totals["n_examples"], enc_time), 4),
        "overall_latency_ms_per_example": round(1000.0 * safe_div(wall_time, totals["n_examples"]), 4),
        "decoder_ms_per_generated_token": round(1000.0 * safe_div(dec_time, gen_tok), 6),
        "decoder_ms_per_layer_token": round(1000.0 * safe_div(dec_time, dec_layer_tok), 8),
        "encoder_ms_per_source_token": round(1000.0 * safe_div(enc_time, src_tok), 6),
        "encoder_ms_per_layer_token": round(1000.0 * safe_div(enc_time, enc_layer_tok), 8),
        "source_tokens": int(totals["source_tokens"]),
        "generated_tokens": int(totals["generated_tokens"]),
        "total_tokens": int(totals["total_tokens"]),
        "mean_source_tokens_per_example": round(safe_div(totals["source_tokens"], n_ex), 4),
        "mean_generated_tokens_per_example": round(safe_div(totals["generated_tokens"], n_ex), 4),
        "generated_to_source_token_ratio": round(safe_div(totals["generated_tokens"], totals["source_tokens"]), 6),
        "mean_frag_rate": round(float(np.mean(frag_rates)) if frag_rates else 0.0, 4),
        "n_encoder_layers": int(n_enc),
        "n_decoder_layers": int(n_dec),
        "mean_skipped_encoder_layers": round(mean_enc_skip, 4),
        "mean_active_encoder_layers": round(mean_enc_active, 4),
        "mean_skipped_decoder_layers": round(mean_dec_skip, 4),
        "mean_active_decoder_layers": round(mean_dec_active, 4),
        "approx_encoder_layer_flops_saved_frac": round(enc_saved, 6),
        "approx_decoder_layer_flops_saved_frac": round(dec_saved, 6),
        "approx_total_layer_flops_saved_frac": round(safe_div(mean_enc_skip + mean_dec_skip, max(1, n_enc + n_dec)), 6),
        "encoder_layer_token_units": round(enc_layer_tok, 4),
        "decoder_layer_token_units": round(dec_layer_tok, 4),
        "total_layer_token_units": round(enc_layer_tok + dec_layer_tok, 4),
        "encoder_layer_token_saved_frac": round(safe_div(full_enc_layer_tok - enc_layer_tok, full_enc_layer_tok), 6),
        "decoder_layer_token_saved_frac": round(safe_div(full_dec_layer_tok - dec_layer_tok, full_dec_layer_tok), 6),
        "pct_batches_with_layer_drop": round(pct_reduced, 4),
        "split_encoder_generate_path": bool(totals["split_encoder_batches"] == totals["n_batches"]),
        "split_encoder_batches": int(totals["split_encoder_batches"]),
        "split_encoder_fallback_count": int(len(fallbacks)),
        "split_encoder_first_fallback_reason": fallbacks[0] if fallbacks else "",
        "estimated_tflops_per_second": round(safe_div(used_flops, gen_time) / 1e12, 6),
        "estimated_overall_tflops_per_second": round(safe_div(used_flops, wall_time) / 1e12, 6),
        "estimated_full_tflops_per_second": round(safe_div(full_flops, gen_time) / 1e12, 6),
        **flops,
        **parameter_stats(model),
        **memory_stats(device),
    }

    for k, v in md.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            perf[k] = v

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hyps, perf


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = device_from_args(args)

    print(f"\n{'='*70}")
    print("  HF Seq2Seq Zero-shot MT Evaluation")
    print(f"  Backbone  : {args.backbone}")
    print(f"  Family    : {args.model_family}")
    print(f"  Lang pair : {args.lang_pair}  ({args.source_lang} → {args.target_lang})")
    print(f"  Dataset   : {args.dataset}  ctx={args.context_len}")
    print(f"  Epoch     : {args.epoch_subdir}   Seed: {args.seed}")
    print(f"  Test file : {args.test_file}")
    print(f"{'='*70}\n")

    ckpts = discover_checkpoints_for_seed(args.runs_dir, args.epoch_subdir, args.seed)
    if not ckpts:
        print(f"[ERROR] No checkpoints found under {args.runs_dir}")
        return

    print(f"Discovered {len(ckpts)} strategy checkpoints:")
    for s, p in sorted(ckpts.items()):
        print(f"  {s:<22} → {p}")

    ref = args.reference_strategy if args.reference_strategy in ckpts else sorted(ckpts)[0]
    if ref != args.reference_strategy:
        print(f"[WARNING] Reference strategy {args.reference_strategy!r} not found; using {ref!r}")

    sources, refs = load_test_data(args.test_file)
    if args.eval_max_examples > 0:
        sources = sources[:args.eval_max_examples]
        refs = refs[:args.eval_max_examples]
    print(f"\nLoaded {len(sources)} test examples from {args.test_file}")

    out_dir = os.path.join(args.eval_output_dir, args.lang_pair, args.dataset, f"ctx{args.context_len}")
    order = [ref] + [s for s in sorted(ckpts) if s != ref]

    all_hyps, all_bleu, all_chrf, all_perf = {}, {}, {}, {}
    for strategy in order:
        ckpt = ckpts[strategy]
        print(f"\n[{strategy}] Loading from {ckpt} ...")
        sargs = morphdrop_args_for_strategy(args, strategy)
        hyps, perf = generate_translations(ckpt, args, sargs, sources, device)
        bleu, chrf = score_translations(hyps, refs)
        all_hyps[strategy] = hyps
        all_bleu[strategy] = bleu
        all_chrf[strategy] = chrf
        all_perf[strategy] = perf
        print(f"  BLEU={bleu:.4f}   ChrF={chrf:.4f}")
        print(f"  Efficiency: {format_efficiency(perf)}")

        save_translations(hyps, os.path.join(out_dir, f"{strategy}_seed{args.seed}_hyps.txt"))

    ref_hyps, ref_bleu, ref_chrf = all_hyps[ref], all_bleu[ref], all_chrf[ref]
    print(f"\n{'='*70}")
    print(f"  Scores vs reference ({ref})")
    print(f"  {'Strategy':<22} {'BLEU':>8} {'ΔBLEU':>7} {'p':>7} {'ChrF':>8} {'ΔChrF':>7} {'p':>7} "
          f"{'ex/s':>8} {'time':>8} {'encL':>6} {'decL':>6} {'genTok':>7} {'allSave%':>9}")
    print(f"  {'-'*118}")

    records = []
    for strategy in order:
        hyps = all_hyps[strategy]
        bleu = all_bleu[strategy]
        chrf = all_chrf[strategy]
        if strategy == ref:
            d_bleu = d_chrf = p_bleu = p_chrf = 0.0
            s_bleu = s_chrf = "ref"
        else:
            br = paired_approx_rand_test(ref_hyps, hyps, refs, "bleu", args.num_trials, args.seed)
            cr = paired_approx_rand_test(ref_hyps, hyps, refs, "chrf", args.num_trials, args.seed)
            d_bleu, p_bleu = br["delta"], br["p_value"]
            d_chrf, p_chrf = cr["delta"], cr["p_value"]
            s_bleu, s_chrf = sig_stars(p_bleu), sig_stars(p_chrf)

        perf = all_perf[strategy]
        print(f"  {strategy:<22} {bleu:>8.4f} {d_bleu:>+7.4f} {p_bleu:>7.4f} "
              f"{chrf:>8.4f} {d_chrf:>+7.4f} {p_chrf:>7.4f} "
              f"{perf.get('overall_examples_per_second', 0):>8.2f} "
              f"{perf.get('actual_inference_time_sec', 0):>8.2f} "
              f"{perf.get('mean_active_encoder_layers', 0):>6.2f} "
              f"{perf.get('mean_active_decoder_layers', 0):>6.2f} "
              f"{perf.get('mean_generated_tokens_per_example', 0):>7.1f} "
              f"{100*perf.get('estimated_overall_flops_saved_frac', 0):>8.1f}%  {s_bleu} {s_chrf}")

        record = {
            "strategy": strategy,
            "backbone": args.backbone,
            "model_family": perf.get("model_family", args.model_family),
            "lang_pair": args.lang_pair,
            "source_lang": args.source_lang,
            "target_lang": args.target_lang,
            "dataset": args.dataset,
            "context_len": args.context_len,
            "epoch": args.epoch_subdir,
            "seed": args.seed,
            "n_examples": len(sources),
            "bleu": round(bleu, 4),
            "chrf": round(chrf, 4),
            "delta_bleu": round(d_bleu, 4),
            "delta_chrf": round(d_chrf, 4),
            "p_bleu": round(p_bleu, 6),
            "p_chrf": round(p_chrf, 6),
            "sig_bleu": s_bleu,
            "sig_chrf": s_chrf,
            "reference_bleu": round(ref_bleu, 4),
            "reference_chrf": round(ref_chrf, 4),
            "reference_strategy": ref,
            "morphdrop_enabled": bool(getattr(morphdrop_args_for_strategy(args, strategy), "use_morphdrop", False)),
            "morphdrop_mode": getattr(morphdrop_args_for_strategy(args, strategy), "morphdrop_mode", "none"),
            "morphdrop_drop_scope": getattr(args, "morphdrop_drop_scope", "encoder"),
            "morphdrop_mask_path": getattr(args, "morphdrop_mask_path", ""),
            "uniform_fixed_keep_frac": getattr(args, "uniform_fixed_keep_frac", None),
            "uniform_fixed_drop_layers": getattr(args, "uniform_fixed_drop_layers", None),
            "uniform_fixed_strategy": getattr(args, "uniform_fixed_strategy", "top"),
            "uniform_fixed_protect_first_n": getattr(args, "uniform_fixed_protect_first_n", 0),
            "uniform_fixed_protect_last_n": getattr(args, "uniform_fixed_protect_last_n", 1),
            "uniform_fixed_candidate_start_frac": getattr(args, "uniform_fixed_candidate_start_frac", 0.0),
            "translation_file": os.path.join(out_dir, f"{strategy}_seed{args.seed}_hyps.txt"),
            "efficiency": perf,
        }

        for k, v in perf.items():
            
            if isinstance(v, (int, float, str, bool)) or v is None:
                record[k] = v
        
        save_json(record, os.path.join(out_dir, f"{strategy}_seed{args.seed}_scores.json"))
        save_json(perf, os.path.join(out_dir, f"{strategy}_seed{args.seed}_efficiency.json"))
        records.append(record)

    summary = os.path.join(out_dir, f"eval_summary_seed{args.seed}.csv")
    save_summary_csv(records, summary)
    print(f"\nAll scores saved under: {out_dir}/")
    print(f"Evaluation summary CSV: {summary}")


if __name__ == "__main__":
    main()