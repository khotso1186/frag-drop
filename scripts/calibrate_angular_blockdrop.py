#!/usr/bin/env python3
"""
scripts/calibrate_angular_blockdrop.py
======================================

Gromov et al. (ICLR 2025) similarity-informed contiguous block-pruning
calibration for encoder-decoder MT models.

The paper's baseline:
  1. choose n layers to prune;
  2. compute angular distance d(x_l, x_{l+n}) over a calibration set;
  3. select l* = argmin_l d(x_l, x_{l+n});
  4. prune the contiguous block [l*, l*+n).

This script adapts that baseline to encoder-decoder MT models.  It can
calibrate encoder-only, decoder-only, or both stacks.  For decoder calibration,
it uses the reference target sequence as teacher-forced decoder input, which is
the correct analogue of measuring decoder representation evolution on the
downstream MT task.

Output JSON is consumed by:
  ladbc.training.morphdrop mode="angular_block"
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# FLORES-200/NLLB language tags -> M2M100 tokenizer language codes.
# M2M100 does not support every FLORES/NLLB language. For unsupported tags,
# choose a documented fallback only when explicitly listed here. Banjar (bjn_Latn)
# is not native to M2M100; we map it to Indonesian (id) as a pragmatic tokenizer
# fallback so calibration/evaluation can run, but NLLB should be preferred for true
# Banjar support.
FLORES_TO_SHORT = {
    "eng_Latn": "en", "tur_Latn": "tr", "zul_Latn": "zu", "deu_Latn": "de",
    "fra_Latn": "fr", "spa_Latn": "es", "swh_Latn": "sw",
    "est_Latn": "et", "fin_Latn": "fi", "glg_Latn": "gl", "hat_Latn": "ht",
    "jav_Latn": "jv", "kat_Geor": "ka", "kaz_Cyrl": "kk", "kor_Hang": "ko",
    "lin_Latn": "ln", "lvs_Latn": "lv", "zho_Hans": "zh", "ind_Latn": "id",
    "bjn_Latn": "id",
}
FLORES_TO_MBART = {
    "eng_Latn": "en_XX", "tur_Latn": "tr_TR", "deu_Latn": "de_DE",
    "fra_Latn": "fr_XX", "spa_Latn": "es_XX",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", "--model", dest="model_name_or_path", required=True)
    p.add_argument("--output", required=True, help="Output JSON mask path.")
    p.add_argument("--calib_file", "--data_file", dest="calib_file", required=True,
                   help="TSV file with source/target text.")
    p.add_argument("--model_family", default="auto",
                   choices=["auto", "nllb", "m2m100", "mbart", "mt5", "t5", "generic"])
    p.add_argument("--source_lang", default="")
    p.add_argument("--target_lang", default="")
    p.add_argument("--source_col", default="", help="Optional source column name.")
    p.add_argument("--target_col", default="", help="Optional target/reference column name.")
    p.add_argument("--drop_scope", default="decoder", choices=["encoder", "decoder", "both"])
    p.add_argument("--drop_layers", type=int, default=None,
                   help="Exact contiguous block size n. Overrides keep_frac.")
    p.add_argument("--keep_frac", type=float, default=0.8333,
                   help="Keep fraction if --drop_layers is not set.")
    p.add_argument("--protect_first_n", type=int, default=0)
    p.add_argument("--protect_last_n", type=int, default=1,
                   help="Protect final layer by default, matching Gromov et al.'s simple strategy.")
    p.add_argument("--candidate_start_frac", type=float, default=0.0)
    p.add_argument("--max_samples", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_target_length", type=int, default=128)
    p.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--token_position", default="last_nonpad", choices=["last_nonpad", "mean"],
                   help="Representation summary for angular distance.")
    return p.parse_args()


def infer_family(model_name: str, family: str) -> str:
    if family != "auto":
        return family
    s = model_name.lower()
    if "nllb" in s:
        return "nllb"
    if "m2m100" in s or "m2m-100" in s:
        return "m2m100"
    if "mbart" in s:
        return "mbart"
    if "mt5" in s:
        return "mt5"
    if "t5" in s:
        return "t5"
    return "generic"


def choose_columns(df: pd.DataFrame, src_col: str, tgt_col: str) -> Tuple[str, str]:
    cols = list(df.columns)
    if src_col and src_col not in cols:
        raise ValueError(f"--source_col={src_col!r} not in TSV columns: {cols}")
    if tgt_col and tgt_col not in cols:
        raise ValueError(f"--target_col={tgt_col!r} not in TSV columns: {cols}")

    if src_col and tgt_col:
        return src_col, tgt_col

    src_candidates = ["src", "source", "source_text", "input", "sentence", "text"]
    tgt_candidates = ["tgt", "target", "target_text", "translation", "ref", "reference", "en", "english"]

    src = src_col or next((c for c in src_candidates if c in cols), None)
    tgt = tgt_col or next((c for c in tgt_candidates if c in cols and c != src), None)

    if src is None or tgt is None:
        # Common two-column TSV fallback.
        if len(cols) >= 2:
            src = src or cols[0]
            tgt = tgt or cols[1]
        else:
            raise ValueError(f"Could not infer source/target columns from: {cols}")
    return src, tgt


def _m2m100_lang_or_raise(tokenizer, flores_or_short: str, role: str) -> str:
    """Return a valid M2M100 language code.

    HuggingFace's M2M100 tokenizer requires both tokenizer.src_lang and
    tokenizer.tgt_lang to be valid entries in tokenizer.lang_code_to_token.
    If tgt_lang is left as None, tokenizing with text_target=... raises:
        KeyError: None
    """
    code = FLORES_TO_SHORT.get(flores_or_short, flores_or_short)
    valid = getattr(tokenizer, "lang_code_to_token", {})
    if code and code in valid:
        return code
    raise ValueError(
        f"M2M100 tokenizer does not support {role}_lang={flores_or_short!r} "
        f"mapped to {code!r}. Use a supported M2M100 code such as 'en', 'fr', "
        f"'de', 'id', 'jv', 'sw', etc., or use NLLB for FLORES-200 tags. "
        f"For Banjar (bjn_Latn), M2M100 has no native code; use NLLB or an "
        f"explicit fallback such as ind_Latn/id only if this is intentional."
    )


def set_tokenizer_langs(tokenizer, family: str, source_lang: str, target_lang: str) -> None:
    if family == "nllb":
        if source_lang and hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = source_lang
        if target_lang and hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = target_lang
    elif family == "m2m100":
        short_src = _m2m100_lang_or_raise(tokenizer, source_lang, "source") if source_lang else None
        short_tgt = _m2m100_lang_or_raise(tokenizer, target_lang, "target") if target_lang else None
        if short_src and hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = short_src
        if short_tgt and hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = short_tgt
        # M2M100 fails during tokenizer(text_target=...) when tgt_lang is None.
        # Keep this explicit so calibration errors are caught before the loop.
        if hasattr(tokenizer, "tgt_lang") and tokenizer.tgt_lang is None:
            raise ValueError(
                "M2M100 calibration requires --target_lang, e.g. --target_lang eng_Latn "
                "or --target_lang en."
            )
    elif family == "mbart":
        src = FLORES_TO_MBART.get(source_lang, source_lang)
        tgt = FLORES_TO_MBART.get(target_lang, target_lang)
        if src and hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = src
        if tgt and hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = tgt


def valid_blocks(n_layers: int, n_drop: int, protect_first_n: int, protect_last_n: int, candidate_start_frac: float) -> List[List[int]]:
    if n_drop <= 0:
        return []
    protected = set(range(max(0, min(protect_first_n, n_layers))))
    if protect_last_n > 0:
        protected.update(range(max(0, n_layers - protect_last_n), n_layers))
    earliest = max(0, int(math.floor(n_layers * candidate_start_frac)), protect_first_n)
    latest_start = n_layers - n_drop
    blocks: List[List[int]] = []
    for start in range(earliest, latest_start + 1):
        block = list(range(start, start + n_drop))
        if any(i in protected for i in block):
            continue
        blocks.append(block)
    return blocks


def drop_count(n_layers: int, args: argparse.Namespace) -> int:
    if args.drop_layers is not None:
        return max(0, min(n_layers, int(args.drop_layers)))
    keep = int(round(n_layers * float(np.clip(args.keep_frac, 0.0, 1.0))))
    keep = max(0, min(n_layers, keep))
    return max(0, n_layers - keep)


def summarise_hidden(h: torch.Tensor, mask: torch.Tensor, token_position: str) -> torch.Tensor:
    # h: [B,T,D], mask: [B,T] with 1 for real tokens.
    if token_position == "mean":
        m = mask.to(h.device).to(h.dtype).unsqueeze(-1)
        return (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)

    lengths = mask.to(h.device).long().sum(dim=1).clamp_min(1) - 1
    batch = torch.arange(h.shape[0], device=h.device)
    return h[batch, lengths]


def angular_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.float()
    b = b.float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.arccos(cos) / math.pi


@torch.no_grad()
def compute_stack_scores(
    model,
    tokenizer,
    rows: pd.DataFrame,
    source_col: str,
    target_col: str,
    stack: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict:
    n_layers = getattr(model.config, "encoder_layers", None) if stack == "encoder" else getattr(model.config, "decoder_layers", None)
    if n_layers is None:
        # Generic fallback.
        if stack == "encoder" and hasattr(model, "model") and hasattr(model.model, "encoder"):
            n_layers = len(model.model.encoder.layers)
        elif stack == "decoder" and hasattr(model, "model") and hasattr(model.model, "decoder"):
            n_layers = len(model.model.decoder.layers)
        else:
            raise RuntimeError(f"Could not infer {stack} depth from model")

    n_drop = drop_count(int(n_layers), args)
    blocks = valid_blocks(int(n_layers), n_drop, args.protect_first_n, args.protect_last_n, args.candidate_start_frac)
    if not blocks:
        return {"n_layers": int(n_layers), "drop_layers": 0, "skip_layers": [], "scores": {}}

    dist_sums = np.zeros(len(blocks), dtype=np.float64)
    dist_counts = np.zeros(len(blocks), dtype=np.int64)

    src_texts = rows[source_col].astype(str).tolist()
    tgt_texts = rows[target_col].astype(str).tolist()

    for start in range(0, len(src_texts), args.batch_size):
        src_batch = src_texts[start:start + args.batch_size]
        tgt_batch = tgt_texts[start:start + args.batch_size]

        enc = tokenizer(
            src_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_source_length,
        ).to(device)

        labels = tokenizer(
            text_target=tgt_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_target_length,
        )
        labels_ids = labels["input_ids"].to(device)
        labels_mask = labels["attention_mask"].to(device)
        # Do not set padding to -100 here because we want decoder hidden states
        # aligned with the decoder sequence; the HF model handles decoder inputs
        # from labels internally.
        out = model(
            **enc,
            labels=labels_ids,
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
        )

        if stack == "encoder":
            hiddens = out.encoder_hidden_states
            token_mask = enc["attention_mask"]
        else:
            hiddens = out.decoder_hidden_states
            token_mask = labels_mask

        if hiddens is None or len(hiddens) < int(n_layers) + 1:
            raise RuntimeError(f"Model did not return enough {stack} hidden states")

        reps = [summarise_hidden(h, token_mask, args.token_position) for h in hiddens[: int(n_layers) + 1]]
        for bi, block in enumerate(blocks):
            l0 = block[0]
            l1 = block[-1] + 1
            d = angular_distance(reps[l0], reps[l1])
            dist_sums[bi] += float(d.sum().item())
            dist_counts[bi] += int(d.numel())

    means = dist_sums / np.maximum(1, dist_counts)
    best_idx = int(np.argmin(means))
    best_block = blocks[best_idx]

    return {
        "n_layers": int(n_layers),
        "drop_layers": int(n_drop),
        "best_start_1indexed": int(best_block[0] + 1),
        "skip_layers": [int(i + 1) for i in best_block],
        "scores": {
            f"start_{blocks[i][0] + 1}_end_{blocks[i][-1] + 1}": float(means[i])
            for i in range(len(blocks))
        },
        "criterion": "mean angular distance d(x_l, x_{l+n}) over calibration examples",
        "token_position": args.token_position,
    }


def main() -> None:
    args = parse_args()
    family = infer_family(args.model_name_or_path, args.model_family)

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else ("cpu" if args.device == "auto" else args.device))
    if args.torch_dtype == "float16":
        dtype = torch.float16
    elif args.torch_dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        dtype = torch.float32
    else:
        dtype = torch.float16 if device.type == "cuda" else torch.float32

    print(f"[angular-block] Loading {args.model_name_or_path} on {device} dtype={dtype}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=args.trust_remote_code)
    set_tokenizer_langs(tokenizer, family, args.source_lang, args.target_lang)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    df = pd.read_csv(args.calib_file, sep="\t")
    src_col, tgt_col = choose_columns(df, args.source_col, args.target_col)
    df = df[[src_col, tgt_col]].dropna().head(args.max_samples).reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("No calibration examples after filtering")

    print(f"[angular-block] examples={len(df)} source_col={src_col} target_col={tgt_col}")
    masks: Dict[str, List[int]] = {}
    stack_results: Dict[str, Dict] = {}

    stacks = ["encoder", "decoder"] if args.drop_scope == "both" else [args.drop_scope]
    for stack in stacks:
        print(f"[angular-block] calibrating stack={stack}")
        res = compute_stack_scores(model, tokenizer, df, src_col, tgt_col, stack, args, device)
        stack_results[stack] = res
        masks[stack] = res["skip_layers"]
        print(f"  {stack}: skip={res['skip_layers']}")

    payload = {
        "method": "Gromov et al. ICLR 2025 AngularBlockDrop",
        "description": "Similarity-informed contiguous block pruning using angular distance d(x_l, x_{l+n}).",
        "indexing": "1-indexed",
        "model_name_or_path": args.model_name_or_path,
        "model_family": family,
        "calib_file": args.calib_file,
        "source_lang": args.source_lang,
        "target_lang": args.target_lang,
        "drop_scope": args.drop_scope,
        "keep_frac": args.keep_frac,
        "drop_layers_requested": args.drop_layers,
        "protected": {"first_n": args.protect_first_n, "last_n": args.protect_last_n},
        "candidate_start_frac": args.candidate_start_frac,
        "masks": masks,
        "stacks": stack_results,
        "paper": "The Unreasonable Ineffectiveness of the Deeper Layers, ICLR 2025",
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[angular-block] wrote {out}")


if __name__ == "__main__":
    main()
