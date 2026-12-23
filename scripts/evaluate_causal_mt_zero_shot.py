#!/usr/bin/env python3
"""
scripts/evaluate_causal_mt_zero_shot.py
=======================================

Zero-shot machine-translation evaluation for decoder-only causal LMs such as MPT.

This script is intentionally separate from scripts/evaluate.py so the existing
encoder-decoder pipeline remains unchanged. It discovers policy checkpoint dirs
created by scripts/prepare_zero_shot_policy_checkpoints.py and applies decoder
layer dropping at inference time.

Example
-------
PYTHONPATH=src python scripts/evaluate_causal_mt_zero_shot.py \
  --runs_dir runs_zero_shot/mpt-7b-instruct \
  --backbone mpt-7b-instruct \
  --test_file test_data/tur_Latn_en_parallel.tsv \
  --source_lang tur_Latn \
  --target_lang eng_Latn \
  --lang_pair tur_en \
  --dataset flores200 \
  --epoch_subdir raw \
  --seed 42 \
  --batch_size 4 \
  --num_beams 1 \
  --max_new_tokens 128 \
  --reference_strategy full_depth \
  --morphdrop_mask_path premium_morphdrop_masks.json \
  --morphdrop_drop_scope decoder \
  --morphdrop_uniform_drop_prob 0.20 \
  --morphdrop_uniform_keep_frac 0.9167
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import time
import warnings
import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

_WORD_RE = re.compile(r"\S+")
BAND_ORDER = ["low", "mid", "high", "vhigh"]

FLORES_TO_NAME = {
    "eng_Latn": "English",
    "tur_Latn": "Turkish",
    "deu_Latn": "German",
    "fra_Latn": "French",
    "spa_Latn": "Spanish",
    "ita_Latn": "Italian",
    "arb_Arab": "Arabic",
    "zho_Hans": "Chinese",
    "jpn_Jpan": "Japanese",
    "kor_Hang": "Korean",
    "vie_Latn": "Vietnamese",
    "swh_Latn": "Swahili",
    "zul_Latn": "Zulu",
    "xho_Latn": "Xhosa",
}

FLORES_TO_SHORT = {
    "eng_Latn": "en", "tur_Latn": "tr", "deu_Latn": "de", "fra_Latn": "fr",
    "spa_Latn": "es", "ita_Latn": "it", "arb_Arab": "ar", "zho_Hans": "zh",
    "jpn_Jpan": "ja", "kor_Hang": "ko", "vie_Latn": "vi", "swh_Latn": "sw",
    "zul_Latn": "zu", "xho_Latn": "xh",
}
SHORT_ALIASES = {"tur": "tr", "deu": "de", "fra": "fr", "spa": "es", "ita": "it"}


def canonical_lang(lang: str | None) -> str:
    if not lang:
        return ""
    lang = str(lang).strip()
    if lang in FLORES_TO_SHORT:
        return FLORES_TO_SHORT[lang]
    if "_" in lang:
        p = lang.split("_", 1)[0].lower()
        return SHORT_ALIASES.get(p, p)
    return SHORT_ALIASES.get(lang.lower(), lang.lower())


def language_name(lang: str) -> str:
    return FLORES_TO_NAME.get(lang, lang.split("_", 1)[0] if lang else "source")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--runs_dir", required=True)
    p.add_argument("--backbone", default="mpt")
    p.add_argument("--test_file", required=True)
    p.add_argument("--source_lang", required=True)
    p.add_argument("--target_lang", default="eng_Latn")
    p.add_argument("--lang_pair", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--context_len", type=int, default=1)
    p.add_argument("--reference_strategy", default="full_depth")
    p.add_argument("--eval_output_dir", default="eval_decoder_only")
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--eval_max_examples", type=int, default=0)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--torch_dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p.add_argument("--device", default=None)
    p.add_argument("--prompt_template", default="", help="Optional custom prompt with {source_lang_name}, {target_lang_name}, {source_text}.")
    p.add_argument("--profile_warmup_batches", type=int, default=2)

    # Layer-dropping policy flags. Only decoder scope is meaningful for causal LMs.
    p.add_argument("--morphdrop_mask_path", type=str, default="")
    p.add_argument("--morphdrop_mode", type=str, default="heuristic",
                   choices=["heuristic", "mask_json", "uniform_fixed", "uniform_random", "global_rc", "premium_calibrated"])
    p.add_argument("--morphdrop_global_rc_path", default="")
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
    p.add_argument("--morphdrop_premium_default", type=float, default=1.0)
    p.add_argument("--no_morphdrop_nearest_language_fallback", action="store_true")
    p.add_argument("--morphdrop_drop_scope", choices=["decoder", "none"], default="decoder")
    p.add_argument("--num_trials", type=int, default=1000)
    return p.parse_args()


def dtype_arg(name: str):
    if name == "auto":
        return "auto"
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def get_device(name: str | None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_sync(device: torch.device) -> None:
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.synchronize(device)


def safe_div(a: float, b: float) -> float:
    return float(a / b) if b and b > 0 else 0.0


def load_test_data(path: str) -> Tuple[List[str], List[str]]:
    df = pd.read_csv(path, sep="\t")
    return df["input"].astype(str).tolist(), df["target"].astype(str).tolist()


def discover_checkpoints_for_seed(runs_dir: str, epoch_subdir: str, seed: int) -> Dict[str, str]:
    found: Dict[str, str] = {}
    root = Path(runs_dir)
    if not root.exists():
        raise FileNotFoundError(runs_dir)
    for strategy_dir in sorted(root.iterdir()):
        if not strategy_dir.is_dir():
            continue
        seed_dir = strategy_dir / f"seed_{seed}"
        if not seed_dir.exists():
            alts = sorted([d for d in strategy_dir.iterdir() if d.is_dir() and d.name.startswith("seed_")])
            if not alts:
                continue
            seed_dir = alts[0]
        ckpt = seed_dir / epoch_subdir
        if ckpt.exists():
            found[strategy_dir.name] = str(ckpt)
    return found


def strategy_args(args: argparse.Namespace, strategy: str) -> argparse.Namespace:
    ns = argparse.Namespace(**vars(args))
    name = strategy.lower()
    if name in {"full_depth", "full", "none", "baseline"}:
        ns.use_drop = False
        ns.morphdrop_mode = "none"
        return ns
    ns.use_drop = True
    if "uniform_random" in name:
        ns.morphdrop_mode = "uniform_random"
    elif "uniform_fixed" in name or name == "uniform_drop":
        ns.morphdrop_mode = "uniform_fixed"
    elif "premium" in name or "pc_morphdrop" in name:
        ns.morphdrop_mode = "premium_calibrated"
    elif "morphdrop" in name:
        ns.morphdrop_mode = "mask_json" if ns.morphdrop_mask_path else "heuristic"
    else:
        ns.use_drop = False
    return ns


def make_prompt(src_text: str, source_lang: str, target_lang: str, template: str = "") -> str:
    src_name = language_name(source_lang)
    tgt_name = language_name(target_lang)
    if template:
        return template.format(
            source_lang=source_lang,
            target_lang=target_lang,
            source_lang_name=src_name,
            target_lang_name=tgt_name,
            source_text=src_text,
        )
    return (
        f"Translate the following {src_name} sentence into {tgt_name}.\n"
        f"{src_name}: {src_text}\n"
        f"{tgt_name}:"
    )


def clean_generation(text: str, prompt: str, target_lang: str) -> str:
    out = text[len(prompt):] if text.startswith(prompt) else text
    # Stop at common instruction/prompt boundaries.
    stops = ["\n\n", "\nSource:", "\nInput:", "\nTranslate", "\nTurkish:", "\nGerman:", "\nFrench:", "\nSpanish:", "\nEnglish:"]
    for s in stops:
        idx = out.find(s)
        if idx >= 0:
            out = out[:idx]
    out = out.strip()
    # Remove surrounding quotes.
    out = re.sub(r'^[\'"“”]+|[\'"“”]+$', "", out).strip()
    return out


def word_frag_rate(texts: Sequence[str], input_ids: torch.Tensor, pad_token_id: int | None) -> float:
    vals = []
    for t, ids in zip(texts, input_ids):
        words = max(1, len(_WORD_RE.findall(str(t))))
        if pad_token_id is None:
            toks = int(ids.numel())
        else:
            toks = int(ids.ne(pad_token_id).sum().item())
        vals.append(max(1, toks) / words)
    return float(np.mean(vals)) if vals else 1.0


def frag_band(f: float, low: float, mid: float, high: float) -> str:
    if f < low: return "low"
    if f < mid: return "mid"
    if f < high: return "high"
    return "vhigh"


def protected_indices(n_layers: int, first_n: int, last_n: int) -> set[int]:
    s = set(range(max(0, min(first_n, n_layers))))
    if last_n > 0:
        s.update(range(max(0, n_layers - last_n), n_layers))
    return s


def candidate_indices(n_layers: int, args: argparse.Namespace) -> List[int]:
    prot = protected_indices(n_layers, args.morphdrop_protect_first_n, args.morphdrop_protect_last_n)
    start = max(0, int(math.floor(n_layers * args.morphdrop_candidate_start_frac)))
    end = max(start, n_layers - max(0, args.morphdrop_protect_last_n))
    return [i for i in range(start, end) if i not in prot]


def keep_count(n_layers: int, frac: float, args: argparse.Namespace) -> int:
    n_prot = len(protected_indices(n_layers, args.morphdrop_protect_first_n, args.morphdrop_protect_last_n))
    return max(n_prot, min(n_layers, int(math.ceil(n_layers * frac))))


def load_premium_payload(mask_path: str, n_layers: int):
    with open(mask_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_masks = data.get("language_masks", data.get("skip_layers_by_language", {}))
    masks = {}
    for k, vals in raw_masks.items():
        vs = [int(v) for v in vals]
        if vs and min(vs) >= 1 and max(vs) <= n_layers:
            vs = [v - 1 for v in vs]
        masks[canonical_lang(k)] = sorted({v for v in vs if 0 <= v < n_layers})
    stats = data.get("language_stats", {})
    premiums = {}
    burdens = {}
    for k, v in stats.items():
        if isinstance(v, dict):
            ck = canonical_lang(k)
            premiums[ck] = float(v.get("premium_corpus", v.get("premium", 1.0)))
            burdens[ck] = float(v.get("effective_frag_rate", v.get("burden", np.nan)))
    return masks, premiums, burdens


def load_json_masks(mask_path: str, n_layers: int) -> Dict[str, List[int]]:
    if not mask_path:
        return {b: [] for b in BAND_ORDER}
    with open(mask_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("skip_layers", data.get("masks", data))
    masks = {}
    for b in BAND_ORDER:
        vals = raw.get(b, [])
        vs = [int(v) for v in vals]
        if vs and min(vs) >= 1 and max(vs) <= n_layers:
            vs = [v - 1 for v in vs]
        masks[b] = sorted({v for v in vs if 0 <= v < n_layers})
    return masks


def find_decoder_layers(model: nn.Module):
    paths = [
        "transformer.blocks",       # MPT, GPT-style
        "transformer.h",            # GPT-2
        "gpt_neox.layers",          # GPT-NeoX/Pythia
        "model.layers",             # LLaMA/Mistral
        "decoder.layers",
    ]
    for path in paths:
        cur = model
        ok = True
        for part in path.split("."):
            cur = getattr(cur, part, None)
            if cur is None:
                ok = False
                break
        if ok and hasattr(cur, "__len__") and len(cur) >= 1:
            return cur
    # Last resort: module with blocks/layers.
    for name, module in model.named_modules():
        if any(x in name.lower() for x in ["transformer", "decoder", "gpt_neox", "model"]):
            if hasattr(module, "layers"):
                try:
                    if len(module.layers) >= 4:
                        return module.layers
                except Exception:
                    pass
            if hasattr(module, "blocks"):
                try:
                    if len(module.blocks) >= 4:
                        return module.blocks
                except Exception:
                    pass
    raise RuntimeError("Could not locate decoder layer stack for causal LM.")


@contextmanager
def patch_layers(layers, skip: Sequence[int]):
    idxs = sorted({int(i) for i in skip if 0 <= int(i) < len(layers)})
    if not idxs:
        yield
        return
    saved = {i: layers[i].forward for i in idxs}

    def make_skip():
        def skip_forward(hidden_states, *args, **kwargs):
            # Causal-LM blocks commonly return Tensor or tuple(Tensor, ...).
            # Return hidden_states only; HF block callers accept this for MPT/GPT-style.
            return hidden_states
        return skip_forward

    try:
        for i in idxs:
            layers[i].forward = make_skip()
        yield
    finally:
        for i, f in saved.items():
            layers[i].forward = f


class CausalLayerDropper:
    def __init__(self, model: nn.Module, args: argparse.Namespace, enabled: bool):
        self.enabled = bool(enabled and args.morphdrop_drop_scope != "none")
        self.args = args
        self.layers = find_decoder_layers(model)
        self.n_layers = len(self.layers)
        self.rng = np.random.default_rng(int(args.morphdrop_uniform_seed))
        self.skipped: List[int] = []
        self.active: List[int] = []
        self.frags: List[float] = []
        self.langs: List[str] = []
        self.premium_masks = {}
        self.premiums = {}
        self.burdens = {}
        self.band_masks = {b: [] for b in BAND_ORDER}

        if self.enabled and args.morphdrop_mode == "premium_calibrated":
            if not args.morphdrop_mask_path:
                raise ValueError("premium_calibrated requires --morphdrop_mask_path")
            self.premium_masks, self.premiums, self.burdens = load_premium_payload(args.morphdrop_mask_path, self.n_layers)
        elif self.enabled and args.morphdrop_mode == "mask_json":
            self.band_masks = load_json_masks(args.morphdrop_mask_path, self.n_layers)
        elif self.enabled and args.morphdrop_mode == "uniform_fixed":
            cand = candidate_indices(self.n_layers, args)
            keep = keep_count(self.n_layers, args.morphdrop_uniform_keep_frac, args)
            n_skip = max(0, min(len(cand), self.n_layers - keep))
            mask = sorted(sorted(cand, reverse=True)[:n_skip])
            self.band_masks = {b: mask[:] for b in BAND_ORDER}
        elif self.enabled and args.morphdrop_mode == "heuristic":
            cand = candidate_indices(self.n_layers, args)
            order = sorted(cand, reverse=True)
            fracs = {
                "low": args.morphdrop_keep_low,
                "mid": args.morphdrop_keep_mid,
                "high": args.morphdrop_keep_high,
                "vhigh": args.morphdrop_keep_vhigh,
            }
            self.band_masks = {}
            for b, frac in fracs.items():
                keep = keep_count(self.n_layers, frac, args)
                n_skip = max(0, min(len(cand), self.n_layers - keep))
                self.band_masks[b] = sorted(order[:n_skip])

        if self.enabled:
            print(
                f"  [DecoderOnlyLayerDrop] ON mode={args.morphdrop_mode} "
                f"layers={self.n_layers} drop_prob={args.morphdrop_uniform_drop_prob} "
                f"keep_frac={args.morphdrop_uniform_keep_frac} scope=decoder "
                f"mask_path={args.morphdrop_mask_path or 'none'}"
            )
            if args.morphdrop_mode == "premium_calibrated":
                for lang in sorted(self.premium_masks)[:12]:
                    skip = [i + 1 for i in self.premium_masks[lang]]
                    print(f"    lang={lang:<10} skip={skip} keep={self.n_layers-len(skip)}/{self.n_layers}")
            elif args.morphdrop_mode != "uniform_random":
                for b in BAND_ORDER:
                    skip = [i + 1 for i in self.band_masks.get(b, [])]
                    print(f"    band={b:<5} skip={skip} keep={self.n_layers-len(skip)}/{self.n_layers}")

    def reset_stats(self):
        self.skipped.clear(); self.active.clear(); self.frags.clear(); self.langs.clear()

    def _nearest_lang(self, effective: float) -> Optional[str]:
        vals = [(k, v) for k, v in self.burdens.items() if np.isfinite(v)]
        if not vals:
            return None
        return min(vals, key=lambda kv: abs(kv[1] - effective))[0]

    def select(self, frag: float, src_lang: str) -> List[int]:
        if not self.enabled:
            return []
        mode = self.args.morphdrop_mode
        if mode == "uniform_random":
            cand = candidate_indices(self.n_layers, self.args)
            p = float(np.clip(self.args.morphdrop_uniform_drop_prob, 0.0, 1.0))
            return [i for i in cand if self.rng.random() < p]
        if mode == "premium_calibrated":
            lang = canonical_lang(src_lang)
            premium = float(self.premiums.get(lang, self.args.morphdrop_premium_default))
            effective = float(frag) * premium
            if lang in self.premium_masks:
                return self.premium_masks[lang]
            if not self.args.no_morphdrop_nearest_language_fallback:
                nn = self._nearest_lang(effective)
                if nn is not None:
                    return self.premium_masks.get(nn, [])
            b = frag_band(effective, self.args.morphdrop_low, self.args.morphdrop_mid, self.args.morphdrop_high)
            return self.band_masks.get(b, [])
        b = frag_band(frag, self.args.morphdrop_low, self.args.morphdrop_mid, self.args.morphdrop_high)
        return self.band_masks.get(b, [])

    @contextmanager
    def adapt(self, frag: float, src_lang: str):
        skip = self.select(frag, src_lang)
        self.skipped.append(len(skip))
        self.active.append(self.n_layers - len(skip))
        self.frags.append(float(frag))
        self.langs.append(canonical_lang(src_lang))
        with patch_layers(self.layers, skip):
            yield

    def stats(self) -> Dict[str, float]:
        if not self.skipped:
            return {}
        sk = np.asarray(self.skipped, dtype=float)
        ac = np.asarray(self.active, dtype=float)
        return {
            "mean_skipped_decoder_layers": round(float(np.mean(sk)), 4),
            "mean_active_decoder_layers": round(float(np.mean(ac)), 4),
            "approx_decoder_layer_flops_saved_frac": round(float(np.mean(sk) / max(1, self.n_layers)), 6),
            "n_decoder_layers": int(self.n_layers),
            "pct_batches_with_layer_drop": round(float(100.0 * np.mean(sk > 0)), 4),
            "morphdrop_mode": str(self.args.morphdrop_mode),
            "morphdrop_drop_scope": "decoder" if self.enabled else "none",
        }


def score_translations(hyps: List[str], refs: List[str]) -> Tuple[float, float]:
    bleu_default = sacrebleu.corpus_bleu(hyps, [refs]).score
    bleu_spm = sacrebleu.corpus_bleu(hyps, [refs], tokenize="spm").score
    bleu = max(bleu_default, bleu_spm)
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    return float(bleu), float(chrf)


def corpus_metric(name: str, hyps: List[str], refs: List[str]) -> float:
    if name == "bleu":
        return score_translations(hyps, refs)[0]
    if name == "chrf":
        return score_translations(hyps, refs)[1]
    raise ValueError(name)


def paired_approx_rand_test(base: List[str], prop: List[str], refs: List[str], metric: str, trials: int, seed: int):
    rng = random.Random(seed)
    base_s = corpus_metric(metric, base, refs)
    prop_s = corpus_metric(metric, prop, refs)
    obs = prop_s - base_s
    count = 0
    n = len(refs)
    for _ in range(trials):
        a, b = [], []
        for i in range(n):
            if rng.random() < 0.5:
                a.append(prop[i]); b.append(base[i])
            else:
                a.append(base[i]); b.append(prop[i])
        if corpus_metric(metric, a, refs) - corpus_metric(metric, b, refs) >= obs:
            count += 1
    return {"baseline": base_s, "proposed": prop_s, "delta": obs, "p_value": (count + 1) / (trials + 1)}


def sig_stars(p: float) -> str:
    if p < 0.001: return "***"
    if p < 0.01: return "**"
    if p < 0.05: return "*"
    return ""


def sum_nonpad(x: torch.Tensor, pad_id: int | None) -> Tuple[int, int, List[int]]:
    if pad_id is None:
        lens = [int(x.shape[1])] * int(x.shape[0])
    else:
        lens = [int(v) for v in x.ne(pad_id).sum(dim=1).detach().cpu().tolist()]
    return int(sum(lens)), int(sum(v * v for v in lens)), lens


def load_model(ckpt: str, args: argparse.Namespace, device: torch.device):
    tok = AutoTokenizer.from_pretrained(ckpt, trust_remote_code=args.trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        ckpt,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=dtype_arg(args.torch_dtype),
    ).to(device)
    model.eval()
    return tok, model


@torch.no_grad()
def translate_batch(
    texts: List[str],
    tokenizer,
    model,
    dropper: CausalLayerDropper,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[List[str], Dict]:
    prompts = [make_prompt(x, args.source_lang, args.target_lang, args.prompt_template) for x in texts]
    t0 = time.perf_counter()
    enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
    tokenization_time = time.perf_counter() - t0
    src_tok, src_sq, src_lens = sum_nonpad(enc["input_ids"], tokenizer.pad_token_id)
    frag = word_frag_rate(texts, enc["input_ids"], tokenizer.pad_token_id)

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        num_beams=max(1, args.num_beams),
        do_sample=bool(args.do_sample),
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if args.temperature and args.temperature > 0:
        gen_kwargs["temperature"] = float(args.temperature)

    cuda_sync(device)
    t1 = time.perf_counter()
    with dropper.adapt(frag, args.source_lang):
        out = model.generate(**enc, **gen_kwargs)
    cuda_sync(device)
    dec_time = time.perf_counter() - t1

    seqs = out.sequences
    # Count only newly generated continuation tokens.
    prompt_len = enc["input_ids"].shape[1]
    cont = seqs[:, prompt_len:]
    gen_tok, gen_sq, gen_lens = sum_nonpad(cont, tokenizer.pad_token_id)

    decoded = tokenizer.batch_decode(seqs, skip_special_tokens=True)
    hyps = [clean_generation(y, p, args.target_lang) for y, p in zip(decoded, prompts)]
    src_x_gen = int(sum(s * g for s, g in zip(src_lens, gen_lens)))
    return hyps, {
        "batch_examples": len(texts),
        "source_tokens": src_tok,
        "generated_tokens": gen_tok,
        "total_tokens": src_tok + gen_tok,
        "source_tokens_squared_sum": src_sq,
        "generated_tokens_squared_sum": gen_sq,
        "source_x_generated_tokens_sum": src_x_gen,
        "tokenization_time_sec": tokenization_time,
        "decoder_time_sec": dec_time,
        "generation_time_sec": dec_time,
        "batch_wall_time_sec": tokenization_time + dec_time,
        "frag_rate": frag,
    }


def memory_stats(device: torch.device) -> Dict[str, float]:
    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        return {"peak_gpu_allocated_mb": 0.0, "peak_gpu_reserved_mb": 0.0}
    return {
        "peak_gpu_allocated_mb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2),
        "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2),
    }


def estimate_causal_flops(model, totals: Dict, active_layers: float, full_layers: int, num_beams: int) -> Dict:
    cfg = getattr(model, "config", None)
    d = int(getattr(cfg, "d_model", 0) or getattr(cfg, "hidden_size", 0) or 0)
    ffn = int(getattr(cfg, "ffn_config", {}).get("ffn_hidden_size", 0) if isinstance(getattr(cfg, "ffn_config", None), dict) else 0)
    if ffn <= 0:
        ffn = int(getattr(cfg, "intermediate_size", 0) or getattr(cfg, "ffn_dim", 0) or (4 * d if d else 0))
    vocab = int(getattr(cfg, "vocab_size", 0) or 0)
    if d <= 0 or ffn <= 0:
        return {"estimated_flops_available": False}
    beam = max(1, int(num_beams))
    gen_tok = float(totals.get("generated_tokens", 0.0))
    gen_sq = float(totals.get("generated_tokens_squared_sum", 0.0))
    # Causal decoder layer: projections+FFN+causal attention over generated continuation.
    per_layer = beam * ((8.0 * gen_tok * d * d) + (4.0 * gen_sq * d) + (4.0 * gen_tok * d * ffn))
    full = float(full_layers) * per_layer
    used = float(active_layers) * per_layer
    lm = beam * (2.0 * gen_tok * d * vocab) if vocab > 0 else 0.0
    full_total = full + lm
    used_total = used + lm
    return {
        "estimated_flops_available": True,
        "flops_estimator": "causal_decoder_only_transformer_estimate_v1",
        "estimated_full_decoder_generation_flops": full,
        "estimated_used_decoder_generation_flops": used,
        "estimated_lm_head_flops": lm,
        "estimated_full_inference_flops": full_total,
        "estimated_used_inference_flops": used_total,
        "estimated_decoder_flops_saved_frac": safe_div(full - used, full),
        "estimated_overall_flops_saved_frac": safe_div(full_total - used_total, full_total),
        "estimated_used_inference_tflops": used_total / 1e12,
        "estimated_full_inference_tflops": full_total / 1e12,
    }


def generate_translations(ckpt: str, args: argparse.Namespace, sargs: argparse.Namespace, sources: List[str], device: torch.device):
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
    load_t0 = time.perf_counter()
    tokenizer, model = load_model(ckpt, args, device)
    load_time = time.perf_counter() - load_t0
    dropper = CausalLayerDropper(model, sargs, enabled=getattr(sargs, "use_drop", False))

    # Warmup before timing.
    warmup = max(0, int(args.profile_warmup_batches))
    if warmup > 0 and sources:
        n = min(len(sources), warmup * args.batch_size)
        print(f"    [warmup] running {n} examples before timed profiling", flush=True)
        for i in range(0, n, args.batch_size):
            _h, _m = translate_batch(sources[i:i + args.batch_size], tokenizer, model, dropper, args, device)
        cuda_sync(device)
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        dropper.reset_stats()

    hyps: List[str] = []
    totals = {
        "n_examples": 0, "n_batches": 0,
        "source_tokens": 0, "generated_tokens": 0, "total_tokens": 0,
        "source_tokens_squared_sum": 0, "generated_tokens_squared_sum": 0,
        "source_x_generated_tokens_sum": 0,
        "tokenization_time_sec": 0.0, "decoder_time_sec": 0.0,
        "generation_time_sec": 0.0, "batch_wall_time_sec": 0.0,
    }
    frag_rates = []
    t0 = time.perf_counter()
    for i in range(0, len(sources), args.batch_size):
        batch = sources[i:i + args.batch_size]
        bh, bm = translate_batch(batch, tokenizer, model, dropper, args, device)
        hyps.extend(bh)
        totals["n_examples"] += int(bm["batch_examples"])
        totals["n_batches"] += 1
        for k in ["source_tokens", "generated_tokens", "total_tokens", "source_tokens_squared_sum",
                  "generated_tokens_squared_sum", "source_x_generated_tokens_sum"]:
            totals[k] += int(bm[k])
        for k in ["tokenization_time_sec", "decoder_time_sec", "generation_time_sec", "batch_wall_time_sec"]:
            totals[k] += float(bm[k])
        frag_rates.append(float(bm["frag_rate"]))
        done = min(i + args.batch_size, len(sources))
        if done % 500 == 0 or done == len(sources):
            print(f"    {done}/{len(sources)} examples translated", flush=True)
    eval_wall = time.perf_counter() - t0

    dstats = dropper.stats()
    full_layers = int(dstats.get("n_decoder_layers", dropper.n_layers))
    active_layers = float(dstats.get("mean_active_decoder_layers", float(full_layers)))
    skipped_layers = float(dstats.get("mean_skipped_decoder_layers", 0.0))
    dec_time = float(totals["decoder_time_sec"])
    total_time = float(totals["batch_wall_time_sec"])
    gen_tokens = float(totals["generated_tokens"])
    src_tokens = float(totals["source_tokens"])
    n_examples = max(1.0, float(totals["n_examples"]))

    flops = estimate_causal_flops(model, totals, active_layers, full_layers, args.num_beams)
    used_flops = float(flops.get("estimated_used_inference_flops", 0.0) or 0.0)

    decoder_layer_token_units = gen_tokens * max(active_layers, 0.0)
    full_decoder_layer_token_units = gen_tokens * max(full_layers, 0.0)

    perf = {
        "n_examples": int(totals["n_examples"]),
        "n_batches": int(totals["n_batches"]),
        "batch_size": int(args.batch_size),
        "num_beams": int(args.num_beams),
        "max_new_tokens": int(args.max_new_tokens),
        "model_load_time_sec": round(load_time, 4),
        "eval_wall_time_sec": round(eval_wall, 4),
        "tokenization_time_sec": round(float(totals["tokenization_time_sec"]), 4),
        "actual_encoder_time_sec": 0.0,
        "actual_decoder_time_sec": round(dec_time, 4),
        "actual_generation_time_sec": round(dec_time, 4),
        "actual_inference_time_sec": round(total_time, 4),
        "overall_examples_per_second": round(safe_div(totals["n_examples"], total_time), 4),
        "generation_examples_per_second": round(safe_div(totals["n_examples"], dec_time), 4),
        "overall_source_tokens_per_second": round(safe_div(src_tokens, total_time), 4),
        "overall_generated_tokens_per_second": round(safe_div(gen_tokens, total_time), 4),
        "overall_total_tokens_per_second": round(safe_div(totals["total_tokens"], total_time), 4),
        "generated_tokens_per_second": round(safe_div(gen_tokens, dec_time), 4),
        "overall_latency_ms_per_example": round(1000.0 * safe_div(total_time, totals["n_examples"]), 4),
        "source_tokens": int(src_tokens),
        "generated_tokens": int(gen_tokens),
        "total_tokens": int(totals["total_tokens"]),
        "mean_source_tokens_per_example": round(safe_div(src_tokens, n_examples), 4),
        "mean_generated_tokens_per_example": round(safe_div(gen_tokens, n_examples), 4),
        "generated_to_source_token_ratio": round(safe_div(gen_tokens, src_tokens), 6),
        "decoder_ms_per_generated_token": round(1000.0 * safe_div(dec_time, gen_tokens), 6),
        "decoder_ms_per_layer_token": round(1000.0 * safe_div(dec_time, decoder_layer_token_units), 8),
        "decoder_layer_token_units": round(decoder_layer_token_units, 4),
        "full_decoder_layer_token_units": round(full_decoder_layer_token_units, 4),
        "decoder_layer_token_saved_frac": round(safe_div(full_decoder_layer_token_units - decoder_layer_token_units, full_decoder_layer_token_units), 6),
        "n_encoder_layers": 0,
        "n_decoder_layers": int(full_layers),
        "mean_active_encoder_layers": 0.0,
        "mean_skipped_encoder_layers": 0.0,
        "mean_active_decoder_layers": round(active_layers, 4),
        "mean_skipped_decoder_layers": round(skipped_layers, 4),
        "approx_encoder_layer_flops_saved_frac": 0.0,
        "approx_decoder_layer_flops_saved_frac": round(safe_div(skipped_layers, full_layers), 6),
        "approx_total_layer_flops_saved_frac": round(safe_div(skipped_layers, full_layers), 6),
        "mean_frag_rate": round(float(np.mean(frag_rates)) if frag_rates else 0.0, 4),
        "estimated_overall_tflops_per_second": round(safe_div(used_flops, total_time) / 1e12, 6),
        **flops,
        **dstats,
        **memory_stats(device),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hyps, perf


def save_json(obj: Dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def save_txt(lines: List[str], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in lines:
            f.write(str(x).strip() + "\n")


def save_csv(records: List[Dict], path: str):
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


def format_eff(m):
    return (
        f"overall_ex/s={m.get('overall_examples_per_second', 0):.2f}  "
        f"overall_tok/s={m.get('overall_total_tokens_per_second', 0):.1f}  "
        f"gen_tok/s={m.get('generated_tokens_per_second', 0):.1f}  "
        f"gen_tok/ex={m.get('mean_generated_tokens_per_example', 0):.1f}  "
        f"dec_ms/tok={m.get('decoder_ms_per_generated_token', 0):.3f}  "
        f"dec_ms/Ltok={m.get('decoder_ms_per_layer_token', 0):.5f}  "
        f"time={m.get('actual_inference_time_sec', 0):.2f}s  "
        f"dec={m.get('actual_decoder_time_sec', 0):.2f}s  "
        f"lat={m.get('overall_latency_ms_per_example', 0):.1f}ms/ex  "
        f"dec_layers={m.get('mean_active_decoder_layers', 0):.2f}  "
        f"dec_saved≈{100*m.get('approx_decoder_layer_flops_saved_frac', 0):.1f}%  "
        f"overall_saved≈{100*m.get('estimated_overall_flops_saved_frac', 0):.1f}%  "
        f"TFLOPs≈{m.get('estimated_used_inference_tflops', 0):.3f}  "
        f"TFLOP/s≈{m.get('estimated_overall_tflops_per_second', 0):.2f}  "
        f"peak_mem={m.get('peak_gpu_allocated_mb', 0):.0f}MB"
    )


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device(args.device)

    print(f"\n{'='*70}")
    print("  Decoder-only Zero-shot MT Evaluation")
    print(f"  Backbone  : {args.backbone}")
    print(f"  Lang pair : {args.lang_pair}  ({args.source_lang} → {args.target_lang})")
    print(f"  Dataset   : {args.dataset}  ctx={args.context_len}")
    print(f"  Epoch     : {args.epoch_subdir}   Seed: {args.seed}")
    print(f"  Test file : {args.test_file}")
    print(f"{'='*70}\n")

    ckpts = discover_checkpoints_for_seed(args.runs_dir, args.epoch_subdir, args.seed)
    if not ckpts:
        raise SystemExit(f"No checkpoints found under {args.runs_dir}")
    print(f"Discovered {len(ckpts)} strategy checkpoints:")
    for s, p in sorted(ckpts.items()):
        print(f"  {s:<22} → {p}")

    if args.reference_strategy not in ckpts:
        args.reference_strategy = sorted(ckpts)[0]
        print(f"[WARN] reference_strategy not found; using {args.reference_strategy}")

    sources, refs = load_test_data(args.test_file)
    if args.eval_max_examples > 0:
        sources, refs = sources[:args.eval_max_examples], refs[:args.eval_max_examples]
    print(f"\nLoaded {len(sources)} test examples from {args.test_file}")

    out_dir = os.path.join(args.eval_output_dir, args.lang_pair, args.dataset, f"ctx{args.context_len}")
    order = [args.reference_strategy] + [s for s in sorted(ckpts) if s != args.reference_strategy]

    all_hyps, all_bleu, all_chrf, all_perf = {}, {}, {}, {}
    for strategy in order:
        ckpt = ckpts[strategy]
        print(f"\n[{strategy}] Loading from {ckpt} ...")
        sargs = strategy_args(args, strategy)
        hyps, perf = generate_translations(ckpt, args, sargs, sources, device)
        bleu, chrf = score_translations(hyps, refs)
        all_hyps[strategy] = hyps
        all_bleu[strategy] = bleu
        all_chrf[strategy] = chrf
        all_perf[strategy] = perf
        print(f"  BLEU={bleu:.4f}   ChrF={chrf:.4f}")
        print(f"  Efficiency: {format_eff(perf)}")
        save_txt(hyps, os.path.join(out_dir, f"{strategy}_seed{args.seed}_hyps.txt"))

    ref = args.reference_strategy
    ref_h = all_hyps[ref]
    ref_bleu, ref_chrf = all_bleu[ref], all_chrf[ref]
    records = []
    print(f"\n{'='*70}")
    print(f"  Scores vs reference ({ref})")
    print(f"  {'Strategy':<22} {'BLEU':>8} {'ΔBLEU':>7} {'ChrF':>8} {'ΔChrF':>7} "
          f"{'ex/s':>8} {'time(s)':>8} {'dec(s)':>8} {'genTok/ex':>9} {'decL':>6}")
    print(f"  {'-'*100}")
    for strategy in order:
        bleu, chrf = all_bleu[strategy], all_chrf[strategy]
        if strategy == ref:
            d_bleu = d_chrf = p_bleu = p_chrf = 0.0
            s_bleu = s_chrf = "ref"
        else:
            bres = paired_approx_rand_test(ref_h, all_hyps[strategy], refs, "bleu", args.num_trials, args.seed)
            cres = paired_approx_rand_test(ref_h, all_hyps[strategy], refs, "chrf", args.num_trials, args.seed)
            d_bleu, p_bleu = bres["delta"], bres["p_value"]
            d_chrf, p_chrf = cres["delta"], cres["p_value"]
            s_bleu, s_chrf = sig_stars(p_bleu), sig_stars(p_chrf)
        perf = all_perf[strategy]
        print(f"  {strategy:<22} {bleu:>8.4f} {d_bleu:>+7.4f} {chrf:>8.4f} {d_chrf:>+7.4f} "
              f"{perf.get('overall_examples_per_second',0):>8.2f} {perf.get('actual_inference_time_sec',0):>8.2f} "
              f"{perf.get('actual_decoder_time_sec',0):>8.2f} {perf.get('mean_generated_tokens_per_example',0):>9.1f} "
              f"{perf.get('mean_active_decoder_layers',0):>6.2f} {s_bleu} {s_chrf}")
        rec = {
            "strategy": strategy,
            "backbone": args.backbone,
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
            "reference_strategy": ref,
            "reference_bleu": round(ref_bleu, 4),
            "reference_chrf": round(ref_chrf, 4),
            "morphdrop_enabled": bool(getattr(strategy_args(args, strategy), "use_drop", False)),
            "morphdrop_mode": getattr(strategy_args(args, strategy), "morphdrop_mode", "none"),
            "morphdrop_mask_path": args.morphdrop_mask_path,
            "translation_file": os.path.join(out_dir, f"{strategy}_seed{args.seed}_hyps.txt"),
            "efficiency": perf,
        }
        for k, v in perf.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                rec[k] = v
        save_json(rec, os.path.join(out_dir, f"{strategy}_seed{args.seed}_scores.json"))
        save_json(perf, os.path.join(out_dir, f"{strategy}_seed{args.seed}_efficiency.json"))
        records.append(rec)

    csv_path = os.path.join(out_dir, f"eval_summary_seed{args.seed}.csv")
    save_csv(records, csv_path)
    print(f"\nAll scores saved under: {out_dir}/")
    print(f"Evaluation summary CSV: {csv_path}")


if __name__ == "__main__":
    main()
