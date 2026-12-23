#!/usr/bin/env python3
"""
Select one multilingual global decoder block using the angular-distance
criterion of Gromov et al. (ICLR 2025).

For every eligible contiguous block B_s={s,...,s+k-1}, the script computes
language-level angular distance between the decoder representation entering
B_s and leaving B_s under teacher forcing. It then macro-averages the
language-level scores, so every language contributes equally regardless of
corpus size or token count, and selects the minimum-scoring block.

The output JSON is compatible with LADBC/MORPH-DROP angular_block loading and
can also be consumed by run_multilingual_mask_sweep.py as the global candidate.
Layer indices in the JSON are 1-indexed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model_name_or_path", "--checkpoint_dir", dest="model_name_or_path", required=True)
    p.add_argument("--languages_csv", required=True,
                   help="CSV with source_lang,target_lang,test_file and optional source_col,target_col.")
    p.add_argument("--output", required=True)
    p.add_argument("--model_family", default="auto",
                   choices=["auto", "nllb", "m2m100", "mbart", "mt5", "t5", "generic"])
    p.add_argument("--drop_layers", type=int, default=3)
    p.add_argument("--protect_first_n", type=int, default=2)
    p.add_argument("--protect_last_n", type=int, default=1)
    p.add_argument("--candidate_start_frac", type=float, default=0.0)
    p.add_argument("--candidate_layers", default="",
                   help="Optional 1-indexed legal layer set. Candidate contiguous blocks must lie fully inside it.")
    p.add_argument("--max_samples_per_language", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_source_length", type=int, default=256)
    p.add_argument("--max_target_length", type=int, default=128)
    p.add_argument("--token_position", choices=["last_nonpad", "mean"], default="mean",
                   help="Use mean for the encoder-decoder adaptation; last_nonpad is closer to the decoder-only paper setup.")
    p.add_argument("--aggregation", choices=["macro_mean", "macro_median"], default="macro_mean")
    p.add_argument("--torch_dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--device", default="auto")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def infer_family(name: str, family: str) -> str:
    if family != "auto":
        return family
    s = name.lower()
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


def m2m_code(code: str) -> str:
    # NLLB/FLORES codes generally map to the ISO-like prefix accepted by M2M100.
    special = {"eng_Latn": "en", "deu_Latn": "de", "fra_Latn": "fr", "spa_Latn": "es",
               "zho_Hans": "zh", "zho_Hant": "zh", "arb_Arab": "ar", "pes_Arab": "fa"}
    return special.get(code, str(code).split("_")[0])


def set_langs(tokenizer: Any, family: str, source_lang: str, target_lang: str) -> None:
    if family == "nllb":
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = source_lang
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = target_lang
    elif family == "m2m100":
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = m2m_code(source_lang)
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = m2m_code(target_lang)
    elif family == "mbart":
        # Manifest may already contain mBART codes. Otherwise use common mappings.
        mp = {"eng_Latn": "en_XX", "deu_Latn": "de_DE", "fra_Latn": "fr_XX",
              "spa_Latn": "es_XX", "tur_Latn": "tr_TR"}
        if hasattr(tokenizer, "src_lang"):
            tokenizer.src_lang = mp.get(source_lang, source_lang)
        if hasattr(tokenizer, "tgt_lang"):
            tokenizer.tgt_lang = mp.get(target_lang, target_lang)


def choose_columns(frame: pd.DataFrame, source_col: str = "", target_col: str = "") -> tuple[str, str]:
    cols = list(frame.columns)
    if source_col and target_col:
        if source_col not in cols or target_col not in cols:
            raise ValueError(f"Requested columns {source_col!r},{target_col!r} not found in {cols}")
        return source_col, target_col
    src_candidates = ["input", "src", "source", "source_text", "sentence", "text"]
    tgt_candidates = ["target", "tgt", "translation", "target_text", "reference", "ref", "english", "en"]
    src = source_col or next((c for c in src_candidates if c in cols), None)
    tgt = target_col or next((c for c in tgt_candidates if c in cols and c != src), None)
    if src is None or tgt is None:
        if len(cols) < 2:
            raise ValueError(f"Could not infer source/target columns from {cols}")
        src, tgt = src or cols[0], tgt or cols[1]
    return src, tgt


def parse_layer_set(text: str) -> set[int]:
    return {int(x.strip()) for x in str(text).split(",") if x.strip()}


def valid_blocks(n_layers: int, k: int, protect_first_n: int, protect_last_n: int,
                 candidate_start_frac: float, candidate_layers: str) -> list[tuple[int, ...]]:
    if k <= 0 or k > n_layers:
        raise ValueError(f"drop_layers must be in [1,{n_layers}], got {k}")
    protected = set(range(1, protect_first_n + 1))
    if protect_last_n > 0:
        protected.update(range(n_layers - protect_last_n + 1, n_layers + 1))
    explicit_candidates = bool(candidate_layers.strip())
    allowed = parse_layer_set(candidate_layers) if explicit_candidates else set(range(1, n_layers + 1))
    # Match the sweep semantics: an explicit candidate-layer list overrides the
    # fractional start restriction. Otherwise candidate_start_frac constrains
    # the earliest layer of the contiguous block.
    earliest = 1 if explicit_candidates else max(1, int(math.floor(candidate_start_frac * n_layers)) + 1)
    blocks: list[tuple[int, ...]] = []
    for start in range(earliest, n_layers - k + 2):
        block = tuple(range(start, start + k))
        if set(block) & protected:
            continue
        if not set(block).issubset(allowed):
            continue
        blocks.append(block)
    if not blocks:
        raise ValueError(
            f"No valid contiguous blocks: n_layers={n_layers}, k={k}, protected={sorted(protected)}, "
            f"candidate_layers={sorted(allowed)}"
        )
    return blocks


def summarize_hidden(h: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "mean":
        m = mask.to(h.device).to(h.dtype).unsqueeze(-1)
        return (h * m).sum(1) / m.sum(1).clamp_min(1.0)
    lengths = mask.to(h.device).long().sum(1).clamp_min(1) - 1
    rows = torch.arange(h.shape[0], device=h.device)
    return h[rows, lengths]


def angular_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    cos = F.cosine_similarity(a.float(), b.float(), dim=-1).clamp(-1 + 1e-6, 1 - 1e-6)
    return torch.arccos(cos) / math.pi


def decoder_depth(model: Any) -> int:
    for attr in ("decoder_layers", "num_decoder_layers", "num_layers"):
        value = getattr(model.config, attr, None)
        if value is not None:
            return int(value)
    candidates = [
        getattr(getattr(model, "model", None), "decoder", None),
        getattr(getattr(model, "model", None), "model", None),
        getattr(model, "decoder", None),
    ]
    for dec in candidates:
        if dec is None:
            continue
        layers = getattr(dec, "layers", None) or getattr(dec, "block", None)
        if layers is not None:
            return len(layers)
    raise RuntimeError("Could not infer decoder depth")


def tokenize_targets(tokenizer: Any, texts: list[str], max_length: int) -> dict[str, torch.Tensor]:
    try:
        return tokenizer(text_target=texts, return_tensors="pt", padding=True,
                         truncation=True, max_length=max_length)
    except (TypeError, ValueError, KeyError):
        if hasattr(tokenizer, "as_target_tokenizer"):
            with tokenizer.as_target_tokenizer():
                return tokenizer(texts, return_tensors="pt", padding=True,
                                 truncation=True, max_length=max_length)
        return tokenizer(texts, return_tensors="pt", padding=True,
                         truncation=True, max_length=max_length)


@torch.inference_mode()
def language_scores(model: Any, tokenizer: Any, family: str, row: pd.Series,
                    blocks: list[tuple[int, ...]], args: argparse.Namespace,
                    device: torch.device) -> tuple[dict[str, float], int]:
    path = Path(str(row.test_file))
    if not path.exists():
        raise FileNotFoundError(path)
    frame = pd.read_csv(path, sep="\t")
    src_col, tgt_col = choose_columns(frame, str(row.get("source_col", "") or ""),
                                      str(row.get("target_col", "") or ""))
    frame = frame[[src_col, tgt_col]].dropna()
    if args.max_samples_per_language > 0 and len(frame) > args.max_samples_per_language:
        frame = frame.sample(args.max_samples_per_language, random_state=args.seed)
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No calibration examples for {row.source_lang}")

    set_langs(tokenizer, family, str(row.source_lang), str(row.target_lang))
    sums = {b: 0.0 for b in blocks}
    counts = {b: 0 for b in blocks}

    for start in range(0, len(frame), args.batch_size):
        batch = frame.iloc[start:start + args.batch_size]
        src = batch[src_col].astype(str).tolist()
        tgt = batch[tgt_col].astype(str).tolist()
        enc = tokenizer(src, return_tensors="pt", padding=True, truncation=True,
                        max_length=args.max_source_length)
        lab = tokenize_targets(tokenizer, tgt, args.max_target_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        labels = lab["input_ids"].to(device)
        target_mask = lab.get("attention_mask", torch.ones_like(labels)).to(device)

        output = model(**enc, labels=labels, output_hidden_states=True,
                       return_dict=True, use_cache=False)
        hiddens = output.decoder_hidden_states
        if hiddens is None:
            raise RuntimeError("Model did not return decoder_hidden_states")
        reps = [summarize_hidden(h, target_mask, args.token_position) for h in hiddens]

        for block in blocks:
            # 1-indexed layer block {s,...,s+k-1}; hidden-state indices are
            # entry=s-1 and exit=s+k-1.
            entry = block[0] - 1
            exit_ = block[-1]
            if exit_ >= len(reps):
                raise RuntimeError(f"Hidden-state index {exit_} unavailable; len={len(reps)}")
            dist = angular_distance(reps[entry], reps[exit_])
            sums[block] += float(dist.sum().item())
            counts[block] += int(dist.numel())

    result = {",".join(map(str, b)): sums[b] / max(1, counts[b]) for b in blocks}
    return result, len(frame)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    family = infer_family(args.model_name_or_path, args.model_family)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if args.torch_dtype == "float16":
        dtype = torch.float16
    elif args.torch_dtype == "bfloat16":
        dtype = torch.bfloat16
    elif args.torch_dtype == "float32":
        dtype = torch.float32
    else:
        dtype = torch.float16 if device.type == "cuda" else torch.float32

    langs = pd.read_csv(args.languages_csv)
    required = {"source_lang", "test_file"}
    missing = required - set(langs.columns)
    if missing:
        raise ValueError(f"languages_csv missing columns: {sorted(missing)}")
    if "target_lang" not in langs.columns:
        langs["target_lang"] = "eng_Latn"

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required for global angular calibration") from exc

    print(f"[global-angular] loading {args.model_name_or_path} on {device} ({dtype})")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )
    model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name_or_path,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    n_layers = decoder_depth(model)
    blocks = valid_blocks(n_layers, args.drop_layers, args.protect_first_n,
                          args.protect_last_n, args.candidate_start_frac,
                          args.candidate_layers)
    print(f"[global-angular] decoder_layers={n_layers}; candidates={blocks}")

    per_language: dict[str, Any] = {}
    score_rows: list[dict[str, Any]] = []
    for i, row in langs.iterrows():
        lang = str(row.source_lang)
        print(f"[global-angular] {i+1}/{len(langs)} {lang}")
        try:
            scores, n_examples = language_scores(model, tokenizer, family, row, blocks, args, device)
        except Exception as exc:
            print(f"  [warning] skipped {lang}: {exc}")
            continue
        best = min(scores, key=scores.get)
        per_language[lang] = {
            "n_examples": n_examples,
            "scores": scores,
            "best_block": [int(x) for x in best.split(",")],
            "best_score": float(scores[best]),
        }
        for mask, score in scores.items():
            score_rows.append({"source_lang": lang, "mask": mask, "angular_distance": score})
        print(f"  best={best} score={scores[best]:.6f}")

    if not score_rows:
        raise RuntimeError("No language produced angular scores")
    scores_df = pd.DataFrame(score_rows)
    pivot = scores_df.pivot(index="source_lang", columns="mask", values="angular_distance")
    if args.aggregation == "macro_median":
        aggregate = pivot.median(axis=0, skipna=True)
    else:
        aggregate = pivot.mean(axis=0, skipna=True)
    aggregate = aggregate.sort_values()
    best_mask_str = str(aggregate.index[0])
    best_mask = [int(x) for x in best_mask_str.split(",")]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ranking_csv = output.with_name(output.stem + "_ranking.csv")
    per_lang_csv = output.with_name(output.stem + "_per_language_scores.csv")
    pd.DataFrame({
        "mask": aggregate.index,
        "global_angular_distance": aggregate.values,
        "n_languages": [int(pivot[c].notna().sum()) for c in aggregate.index],
    }).to_csv(ranking_csv, index=False)
    scores_df.to_csv(per_lang_csv, index=False)

    payload = {
        "method": "Multilingual Global Gromov Angular Block",
        "description": (
            "One contiguous decoder block selected by macro-averaging the Gromov et al. "
            "angular-distance criterion across languages under teacher forcing."
        ),
        "paper": "The Unreasonable Ineffectiveness of the Deeper Layers (ICLR 2025)",
        "adaptation": (
            "Encoder-decoder MT adaptation: decoder representations are computed under teacher forcing; "
            "scores are averaged within language and then macro-averaged across languages."
        ),
        "indexing": "1-indexed",
        "model_name_or_path": args.model_name_or_path,
        "model_family": family,
        "languages_csv": args.languages_csv,
        "n_languages_used": int(pivot.shape[0]),
        "n_decoder_layers": n_layers,
        "drop_layers": args.drop_layers,
        "protected": {"first_n": args.protect_first_n, "last_n": args.protect_last_n},
        "candidate_start_frac": args.candidate_start_frac,
        "candidate_layers": sorted(parse_layer_set(args.candidate_layers)) if args.candidate_layers else list(range(1, n_layers + 1)),
        "token_position": args.token_position,
        "aggregation": args.aggregation,
        "global_mask": best_mask,
        "masks": {"encoder": [], "decoder": best_mask},
        "stacks": {
            "decoder": {
                "n_layers": n_layers,
                "drop_layers": args.drop_layers,
                "skip_layers": best_mask,
                "scores": {"mask_" + k.replace(",", "_"): float(v) for k, v in aggregate.items()},
                "criterion": "macro-averaged angular distance d(x_l, x_{l+n})",
            }
        },
        "per_language": per_language,
        "ranking_csv": str(ranking_csv),
        "per_language_scores_csv": str(per_lang_csv),
    }
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n[global-angular] selected global mask:", best_mask)
    print("[global-angular] wrote", output)
    print("[global-angular] ranking", ranking_csv)
    print("[global-angular] per-language", per_lang_csv)


if __name__ == "__main__":
    main()
