#!/usr/bin/env python3
"""
measure_multimodel_morphdrop_analysis_v6_effective.py
===========================================

ACL-style analysis script for motivating MORPH-DROP / Fragmentation-Aware
Layer Dropping in multilingual encoder-decoder translation models.

This version is designed to be consistent with the residual-stream metrics in
Csordas et al., "Do Language Models Use Their Depth Efficiently?" and adapts
those metrics carefully to encoder-decoder models such as NLLB, mBART and mT5.

What is new relative to v5
--------------------------
1. Multi-model analysis: NLLB, mBART and mT5 can be analyzed in one run.
2. Architecture validity checks:
   - confirms that the model exposes encoder residual hidden states;
   - checks whether encoder layers are pre-LN-like using module-name heuristics;
   - verifies that residual-freezing intervention runs without shape errors;
   - explicitly reports which Csordas-style assumptions hold or need adaptation.
3. Paper-consistent importance metrics:
   - Relative Contribution: ||h_{l+1} - h_l|| / ||h_l||.
   - Cosine Similarity: cos(h_{l+1} - h_l, h_l).
   - Causal layer-effect matrix from residual-freezing:
       E[s,l] = max ||delta_l - delta_l^skip(s)|| / ||delta_l||, l > s.
   - Depth score: d = sum_l l * e_l / sum_l e_l, where
       e_s = mean_{l>s} E[s,l].
   - Decoder-logit effect for encoder-decoder models:
       ||p_full - p_skip(s)||_2 under teacher forcing.
4. Encoder-decoder validity guardrails:
   - The original "future-token" test is causal-LM-specific. For bidirectional
     encoders, this script reports all-token encoder layer effects and
     decoder-logit effects instead of pretending future-token effects apply.
5. MORPH-DROP motivation plots:
   - Shows that dependency depth can be flat, while late residual/attention
     processing load increases with fragmentation.
   - Produces band-wise layer-importance curves useful for mask calibration.
6. ACL-style figures and TSV reports.
7. Tokenization premium analysis following Petrov et al. (NeurIPS 2023):
   premium(src|English) = |tok(src)| / |tok(English target)|.
   The script reports source fragmentation, English-relative premium, and an
   effective fragmentation rate:
       f_eff = f_src * premium(src|English).

Recommended run
---------------
python measure_multimodel_morphdrop_analysis_v6_effective.py \
  --flores_dir /path/to/parallel_tsvs \
  --output_dir ./mda_multimodel_v5 \
  --model_suite nllb,mbart,mt5-small \
  --device cuda \
  --max_sents 100 \
  --batch_size 4 \
  --n_ci_sents 32 \
  --require_attentions

Fast debug
----------
python measure_multimodel_morphdrop_analysis_v6_effective.py \
  --flores_dir /path/to/parallel_tsvs \
  --output_dir ./debug_v5 \
  --model_suite mt5-small \
  --max_languages 6 \
  --max_sents 20 \
  --skip_ci
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import inspect
import json
import math
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D


# =============================================================================
# Plot style: compact ACL/EMNLP-friendly
# =============================================================================

matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size":          9.5,
    "axes.labelsize":     9.5,
    "xtick.labelsize":    8.0,
    "ytick.labelsize":    8.0,
    "legend.fontsize":    7.8,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.02,
    "axes.linewidth":     0.8,
    "axes.grid":          False,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

CB = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "grey":   "#888888",
    "dark":   "#222222",
    "sky":    "#56B4E9",
}
BAND_COLORS = [CB["green"], CB["orange"], CB["red"], CB["purple"]]
BAND_DASHES = ["-", "--", "-.", ":"]
BANDS = [
    ("low",   "Low ($f<1.5$)",       (0.0, 1.5)),
    ("mid",   r"Mid ($1.5\leq f<2.0$)", (1.5, 2.0)),
    ("high",  r"High ($2.0\leq f<2.5$)", (2.0, 2.5)),
    ("vhigh", r"V.High ($f\geq2.5$)",    (2.5, 99.0)),
]
FAMILY_COLOR = {
    "Agglutinative": CB["red"],
    "Fusional":      CB["blue"],
    "Isolating":     CB["green"],
    "Other":         CB["grey"],
}
FAMILY_MARKER = {"Agglutinative": "^", "Fusional": "s", "Isolating": "o", "Other": "D"}
FAMILY_MAP = {
    "tur_Latn":"Agglutinative","fin_Latn":"Agglutinative","est_Latn":"Agglutinative",
    "hun_Latn":"Agglutinative","hye_Armn":"Agglutinative","kat_Geor":"Agglutinative",
    "kor_Hang":"Agglutinative","swh_Latn":"Agglutinative","zul_Latn":"Agglutinative",
    "xho_Latn":"Agglutinative","ssw_Latn":"Agglutinative","quy_Latn":"Agglutinative",
    "deu_Latn":"Fusional","ell_Grek":"Fusional","rus_Cyrl":"Fusional",
    "pol_Latn":"Fusional","ces_Latn":"Fusional","ron_Latn":"Fusional",
    "fra_Latn":"Fusional","spa_Latn":"Fusional","ita_Latn":"Fusional",
    "swe_Latn":"Fusional","arb_Arab":"Fusional","heb_Hebr":"Fusional",
    "vie_Latn":"Isolating","ind_Latn":"Isolating","zsm_Latn":"Isolating",
    "jpn_Jpan":"Isolating","zho_Hans":"Isolating","hau_Latn":"Isolating",
}
_WORD_RE = re.compile(r"\S+")

MODEL_PRESETS = {
    "nllb": "facebook/nllb-200-distilled-600M",
    "nllb-600m": "facebook/nllb-200-distilled-600M",
    "mbart": "facebook/mbart-large-50-many-to-many-mmt",
    "mbart50": "facebook/mbart-large-50-many-to-many-mmt",
    "mt5-small": "google/mt5-small",
    "mt5-base": "google/mt5-base",
}

# Approximate FLORES/NLLB -> mBART language mapping. Add more as needed.
MBART_LANG_MAP = {
    "deu_Latn": "de_DE", "fra_Latn": "fr_XX", "spa_Latn": "es_XX", "ita_Latn": "it_IT",
    "rus_Cyrl": "ru_RU", "zho_Hans": "zh_CN", "jpn_Jpan": "ja_XX", "kor_Hang": "ko_KR",
    "tur_Latn": "tr_TR", "vie_Latn": "vi_VN", "arb_Arab": "ar_AR", "hin_Deva": "hi_IN",
    "eng_Latn": "en_XX", "ron_Latn": "ro_RO", "ces_Latn": "cs_CZ", "fin_Latn": "fi_FI",
    "est_Latn": "et_EE", "swe_Latn": "sv_SE", "ind_Latn": "id_ID", "heb_Hebr": "he_IL",
}


# =============================================================================
# Basic utilities
# =============================================================================

def save_fig(fig, out_dir: Path, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  [✓] {stem}.pdf/.png")


def write_tsv(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def word_spans(text: str) -> List[Tuple[int, int]]:
    return [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]


def word_count(text: str) -> int:
    return max(1, len(word_spans(text)))


def stem_from_path(path: Path) -> str:
    raw = path.stem
    for sfx in ("_en_parallel_train", "_en_parallel", "_parallel_train", "_parallel", ".devtest", ".dev"):
        if raw.endswith(sfx):
            raw = raw[:-len(sfx)]
    return raw


def get_band_key(f: float) -> str:
    for key, _, (lo, hi) in BANDS:
        if lo <= f < hi:
            return key
    return "vhigh"


def get_band_label_from_key(key: str) -> str:
    for k, label, _ in BANDS:
        if key == k:
            return label
    return key


def discover_files(flores_dir: Path, pattern: Optional[str], max_languages: Optional[int]) -> List[Path]:
    patterns = [pattern] if pattern else ["*.tsv", "*.devtest", "*.dev", "*.txt"]
    files: List[Path] = []
    for pat in patterns:
        files = sorted(flores_dir.glob(pat))
        if files:
            break
    if max_languages:
        files = files[:max_languages]
    return files


def load_parallel(path: Path, max_sents: int = 200) -> Tuple[List[str], List[str]]:
    """Return source sentences and target sentences if available."""
    src: List[str] = []
    tgt: List[str] = []
    with open(path, encoding="utf-8") as f:
        first = f.readline().rstrip("\r\n")
    header = [x.strip().strip('"') for x in first.split("\t")]
    src_cols = ["input", "source", "src", "sentence", "text"]
    tgt_cols = ["target", "tgt", "translation", "output"]

    if any(c in header for c in src_cols):
        src_col = next(c for c in src_cols if c in header)
        tgt_col = next((c for c in tgt_cols if c in header), None)
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                s = row.get(src_col, "").strip().strip('"')
                t = row.get(tgt_col, "").strip().strip('"') if tgt_col else ""
                if s:
                    src.append(s)
                    tgt.append(t)
                if len(src) >= max_sents:
                    break
    else:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                parts = line.split("\t")
                # Legacy FLORES files often only contain one sentence per line.
                src.append(parts[-1].strip())
                tgt.append("")
                if len(src) >= max_sents:
                    break
    return src, tgt


def set_tokenizer_lang(tokenizer, stem: str, target_stem: str = "eng_Latn") -> None:
    """Best-effort language setting for NLLB/mBART. mT5 ignores this."""
    # NLLB and M2M style
    for attr, val in (("src_lang", stem), ("tgt_lang", target_stem)):
        try:
            setattr(tokenizer, attr, val)
        except Exception:
            pass
    # mBART50 style
    if hasattr(tokenizer, "lang_code_to_id"):
        src = MBART_LANG_MAP.get(stem, stem)
        tgt = MBART_LANG_MAP.get(target_stem, target_stem)
        try:
            tokenizer.src_lang = src
            tokenizer.tgt_lang = tgt
        except Exception:
            pass


# =============================================================================
# Statistics
# =============================================================================

def _clean_pair(xs: Sequence[float], ys: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def pearson_ci(xs: Sequence[float], ys: Sequence[float], n_boot: int = 3000, seed: int = 42):
    x, y = _clean_pair(xs, ys)
    n = len(x)
    if n < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan"), float("nan"), float("nan"), n
    r, p = sp.pearsonr(x, y)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) > 1e-12 and np.std(yb) > 1e-12:
            boot.append(float(sp.pearsonr(xb, yb)[0]))
    lo = float(np.percentile(boot, 2.5)) if boot else float("nan")
    hi = float(np.percentile(boot, 97.5)) if boot else float("nan")
    return float(r), float(p), lo, hi, n


def spearman_stat(xs: Sequence[float], ys: Sequence[float]):
    x, y = _clean_pair(xs, ys)
    n = len(x)
    if n < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan"), n
    r, p = sp.spearmanr(x, y)
    return float(r), float(p), n


def residualize(y: Sequence[float], X: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    Xd = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    return y - Xd @ beta


def partial_corr(xs: Sequence[float], ys: Sequence[float], controls: np.ndarray):
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    C = np.asarray(controls, dtype=float)
    if C.ndim == 1:
        C = C[:, None]
    ok = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(C), axis=1)
    x, y, C = x[ok], y[ok], C[ok]
    n = len(x)
    k = C.shape[1] if C.ndim == 2 else 1
    if n <= k + 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan"), n
    rx, ry = residualize(x, C), residualize(y, C)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return float("nan"), float("nan"), n
    r, _ = sp.pearsonr(rx, ry)
    dof = n - k - 2
    if dof <= 0 or abs(r) >= 1:
        return float(r), float("nan"), n
    t = r * math.sqrt(dof / max(1e-12, 1 - r * r))
    p = 2 * sp.t.sf(abs(t), dof)
    return float(r), float(p), n


def fixed_effect_corr(rows: Sequence[Dict[str, Any]], x_key: str, y_key: str, group_key: str):
    groups = defaultdict(list)
    for r in rows:
        x = r.get(x_key, float("nan"))
        y = r.get(y_key, float("nan"))
        if np.isfinite(x) and np.isfinite(y):
            groups[r[group_key]].append((float(x), float(y)))
    xr, yr = [], []
    for vals in groups.values():
        if len(vals) < 2:
            continue
        xs = np.array([v[0] for v in vals], dtype=float)
        ys = np.array([v[1] for v in vals], dtype=float)
        xr.extend((xs - xs.mean()).tolist())
        yr.extend((ys - ys.mean()).tolist())
    return pearson_ci(xr, yr)


def ann_rho(ax, rho, p, lo=None, hi=None, x=0.97, y=0.93, col=CB["red"], fs=9.5):
    if np.isnan(rho):
        ax.text(x, y, "$\\rho$ = n/a", transform=ax.transAxes, ha="right", va="top", fontsize=fs, color=col)
        return
    ps = "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"
    ax.text(x, y, f"$\\rho={rho:.2f}$", transform=ax.transAxes, ha="right", va="top", fontsize=fs, color=col)
    if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi):
        ax.text(x, y - 0.11, f"95%CI [{lo:.2f},{hi:.2f}]\n{ps}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.2, color=col)
    else:
        ax.text(x, y - 0.08, ps, transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color=col)


# =============================================================================
# Model access and validity checks
# =============================================================================

@dataclass
class ModelSpec:
    alias: str
    hf_name: str


def resolve_model_specs(model_suite: str, explicit_models: Optional[str]) -> List[ModelSpec]:
    items = []
    if explicit_models:
        for i, name in enumerate(explicit_models.split(",")):
            name = name.strip()
            if not name:
                continue
            alias = name.split("/")[-1].replace(".", "_").replace("-", "_")
            items.append(ModelSpec(alias=alias, hf_name=name))
        return items
    for token in model_suite.split(","):
        token = token.strip()
        if not token:
            continue
        hf = MODEL_PRESETS.get(token, token)
        alias = token.replace("/", "_").replace("-", "_")
        items.append(ModelSpec(alias=alias, hf_name=hf))
    return items


def get_encoder(model):
    if hasattr(model, "get_encoder"):
        return model.get_encoder()
    if hasattr(model, "model") and hasattr(model.model, "encoder"):
        return model.model.encoder
    if hasattr(model, "encoder"):
        return model.encoder
    raise ValueError("Could not locate encoder. This script expects an encoder-decoder model.")


def get_encoder_layers(encoder):
    # Common HF layouts.
    for path in ["layers", "block", "encoder.layers", "encoder.block"]:
        obj = encoder
        ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok and hasattr(obj, "__len__"):
            return obj
    raise ValueError("Could not locate encoder layer list. Supported layouts include .layers and .block.")


def module_name_contains(layer, needles: Sequence[str]) -> bool:
    names = [n.lower() for n, _ in layer.named_modules()]
    return any(any(needle.lower() in n for n in names) for needle in needles)


def infer_norm_style(encoder_layers) -> str:
    if len(encoder_layers) == 0:
        return "unknown"
    layer0 = encoder_layers[0]
    # Heuristic, not a proof.
    if module_name_contains(layer0, ["self_attn_layer_norm", "final_layer_norm", "layer_norm", "rms_norm", "rmsnorm"]):
        return "pre_ln_like_or_mixed"
    return "unknown"


'''
@contextlib.contextmanager
def freeze_encoder_layer(encoder_layers, layer_index: int):
    """Set h_{s+1} := h_s for one encoder layer, following Csordas-style layer skip."""
    layer = encoder_layers[layer_index]
    orig_forward = layer.forward

    def identity_forward(hidden_states, *args, **kwargs):
        output_attentions = bool(kwargs.get("output_attentions", False))
        try:
            sig = inspect.signature(orig_forward)
            params = list(sig.parameters)
            if "output_attentions" in params:
                pos = params.index("output_attentions")
                # For bound methods, args excludes self; this heuristic is best-effort.
                if 0 <= pos - 1 < len(args):
                    output_attentions = bool(args[pos - 1])
        except Exception:
            pass

        # T5Block-style encoder layers must return position_bias as the second
        # tuple element because T5Stack reuses it across layers. BART/mBART/NLLB
        # encoder layers do not require this.
        if "position_bias" in kwargs:
            position_bias = kwargs.get("position_bias")
            return (hidden_states, position_bias, None) if output_attentions else (hidden_states, position_bias)

        # BART/mBART/M2M/NLLB style.
        return (hidden_states, None) if output_attentions else (hidden_states,)

    layer.forward = identity_forward
    try:
        yield
    finally:
        layer.forward = orig_forward
'''



@contextlib.contextmanager
def freeze_encoder_layer(encoder_layers, layer_index: int):
    """
    Temporarily skip one encoder layer by replacing its forward pass
    with an identity mapping.

    Compatible with current Hugging Face M2M100/NLLB encoder layers,
    whose forward method returns the hidden-state Tensor directly.
    """
    layer = encoder_layers[layer_index]
    orig_forward = layer.forward

    def identity_forward(hidden_states, *args, **kwargs):
        # Current M2M100/NLLB encoder layers return a Tensor directly.
        # Returning a tuple here causes the next LayerNorm to receive
        # a tuple instead of a Tensor.
        return hidden_states

    layer.forward = identity_forward

    try:
        yield
    finally:
        layer.forward = orig_forward






def validate_model_characteristics(model, tokenizer, encoder, encoder_layers, device: str, max_length: int,
                                   sample_text: str, target_text: str, stem: str, target_stem: str) -> Dict[str, Any]:
    """Empirically verify that the assumptions needed for this analysis are reasonable."""
    import torch

    set_tokenizer_lang(tokenizer, stem, target_stem)
    out: Dict[str, Any] = {
        "is_encoder_decoder": bool(getattr(model.config, "is_encoder_decoder", False)),
        "model_type": getattr(model.config, "model_type", "unknown"),
        "n_encoder_layers": len(encoder_layers),
        "norm_style_heuristic": infer_norm_style(encoder_layers),
        "hidden_states_available": False,
        "hidden_state_count_ok": False,
        "attentions_available": False,
        "residual_delta_finite": False,
        "layer_skip_runs": False,
        "decoder_logit_effect_available": False,
        "future_token_test_valid": False,
        "validity_note": "",
    }

    try:
        enc = tokenizer([sample_text], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items() if k in ["input_ids", "attention_mask"]}
        with torch.no_grad():
            enc_out = encoder(**enc, output_hidden_states=True, output_attentions=True, return_dict=True)
        hs = enc_out.hidden_states
        out["hidden_states_available"] = hs is not None
        out["hidden_state_count_ok"] = hs is not None and len(hs) == len(encoder_layers) + 1
        out["attentions_available"] = getattr(enc_out, "attentions", None) is not None
        if hs is not None and len(hs) > 1:
            delta = (hs[1] - hs[0]).detach().float()
            out["residual_delta_finite"] = bool(torch.isfinite(delta).all().item())
        with freeze_encoder_layer(encoder_layers, 0):
            with torch.no_grad():
                _ = encoder(**enc, output_hidden_states=True, return_dict=True)
        out["layer_skip_runs"] = True
    except Exception as exc:
        out["validity_note"] += f" encoder_check_error={type(exc).__name__}:{exc};"

    if target_text:
        try:
            model_inputs = tokenizer([sample_text], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            labels = tokenizer(text_target=[target_text], truncation=True, max_length=max_length, padding=True, return_tensors="pt")["input_ids"]
            model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
            labels = labels.to(device)
            with torch.no_grad():
                logits = model(**model_inputs, labels=labels, return_dict=True).logits
            out["decoder_logit_effect_available"] = bool(logits is not None)
        except Exception as exc:
            out["validity_note"] += f" decoder_check_error={type(exc).__name__}:{exc};"

    out["future_token_test_valid"] = False
    out["validity_note"] += (
        " For encoder-decoder models, the encoder is bidirectional/non-causal; "
        "therefore the causal-LM future-token test from Csordas et al. is not directly valid. "
        "This script uses all-token encoder layer effects and teacher-forced decoder-logit effects instead."
    )
    return out


# =============================================================================
# Fragmentation and layer metrics
# =============================================================================

def tokenize_no_special(tokenizer, text: str):
    return tokenizer(text, add_special_tokens=False, return_attention_mask=False)


def sentence_fragmentation(text: str, tokenizer, stem: str, target_stem: str) -> Dict[str, float]:
    set_tokenizer_lang(tokenizer, stem, target_stem)
    enc = tokenize_no_special(tokenizer, text)
    nw = word_count(text)
    nt = max(1, len(enc["input_ids"]))
    return {"n_words": float(nw), "n_chars": float(len(text)), "n_tokens": float(nt), "sent_frag": float(nt / max(1, nw))}


def sentence_premium(src_text: str, tgt_text: str, tokenizer, stem: str, target_stem: str) -> Dict[str, float]:
    """
    Tokenization premium following Petrov et al. (NeurIPS 2023):
        premium(src | target) = |tok(src)| / |tok(target)|

    In the usual FLORES setup used here, target_stem is English, so this is the
    source-language premium with respect to English for the same translated sentence.
    We also report English/target fragmentation using the target text.
    """
    src = sentence_fragmentation(src_text, tokenizer, stem, target_stem)
    if tgt_text and tgt_text.strip():
        tgt = sentence_fragmentation(tgt_text, tokenizer, target_stem, target_stem)
        premium = float(src["n_tokens"] / max(1.0, tgt["n_tokens"]))
    else:
        tgt = {"n_words": float("nan"), "n_chars": float("nan"), "n_tokens": float("nan"), "sent_frag": float("nan")}
        premium = float("nan")
    effective_frag = float(src["sent_frag"] * premium) if np.isfinite(premium) else float("nan")
    return {
        "src_n_words": src["n_words"],
        "src_n_chars": src["n_chars"],
        "src_n_tokens": src["n_tokens"],
        "src_frag_sent": src["sent_frag"],
        "effective_frag_sent": effective_frag,
        "tgt_n_words": tgt["n_words"],
        "tgt_n_chars": tgt["n_chars"],
        "tgt_n_tokens": tgt["n_tokens"],
        "tgt_frag_sent": tgt["sent_frag"],
        "premium_sent": premium,
    }


def language_controls(sents: List[str], targets: List[str], tokenizer, stem: str, target_stem: str) -> Dict[str, float]:
    n_words, n_chars, n_tokens, ids_all = [], [], [], []
    tgt_words, tgt_chars, tgt_tokens, premiums = [], [], [], []
    for i, s in enumerate(sents[:100]):
        t = targets[i] if i < len(targets) else ""
        set_tokenizer_lang(tokenizer, stem, target_stem)
        enc = tokenize_no_special(tokenizer, s)
        ids = list(enc["input_ids"])
        sw = word_count(s)
        st = max(1, len(ids))
        n_words.append(sw)
        n_chars.append(len(s))
        n_tokens.append(st)
        ids_all.extend(ids)
        if t and t.strip():
            set_tokenizer_lang(tokenizer, target_stem, target_stem)
            enc_t = tokenize_no_special(tokenizer, t)
            tt = max(1, len(enc_t["input_ids"]))
            tgt_words.append(word_count(t))
            tgt_chars.append(len(t))
            tgt_tokens.append(tt)
            premiums.append(st / max(1, tt))
    frag = float(np.mean(np.asarray(n_tokens) / np.maximum(np.asarray(n_words), 1)))
    ttr = float(len(set(ids_all)) / max(1, len(ids_all))) if ids_all else float("nan")
    src_tok_sum = float(np.sum(n_tokens))
    tgt_tok_sum = float(np.sum(tgt_tokens)) if tgt_tokens else float("nan")
    premium_corpus = float(src_tok_sum / max(1.0, tgt_tok_sum)) if tgt_tokens else float("nan")
    premium_mean = float(np.mean(premiums)) if premiums else float("nan")
    premium_median = float(np.median(premiums)) if premiums else float("nan")
    effective_frag_rate = float(frag * premium_corpus) if np.isfinite(premium_corpus) else float("nan")
    effective_frag_mean = float(frag * premium_mean) if np.isfinite(premium_mean) else float("nan")
    effective_frag_median = float(frag * premium_median) if np.isfinite(premium_median) else float("nan")
    return {
        "frag_rate": frag,
        "effective_frag_rate": effective_frag_rate,
        "effective_frag_mean": effective_frag_mean,
        "effective_frag_median": effective_frag_median,
        "mean_words": float(np.mean(n_words)),
        "mean_chars": float(np.mean(n_chars)),
        "mean_tokens": float(np.mean(n_tokens)),
        "std_tokens": float(np.std(n_tokens)),
        "type_token_ratio": ttr,
        "target_frag_rate": float(np.mean(np.asarray(tgt_tokens) / np.maximum(np.asarray(tgt_words), 1))) if tgt_tokens else float("nan"),
        "target_mean_words": float(np.mean(tgt_words)) if tgt_words else float("nan"),
        "target_mean_chars": float(np.mean(tgt_chars)) if tgt_chars else float("nan"),
        "target_mean_tokens": float(np.mean(tgt_tokens)) if tgt_tokens else float("nan"),
        "premium_mean": premium_mean,
        "premium_median": premium_median,
        "premium_corpus": premium_corpus,
    }


def usable_layer_indices(n_layers: int, exclude_final_layer: bool, exclude_first_layer: bool = False) -> np.ndarray:
    start = 1 if exclude_first_layer else 0
    stop = n_layers - 1 if exclude_final_layer and n_layers > 2 else n_layers
    if stop <= start:
        return np.arange(n_layers)
    return np.arange(start, stop)


def late_split_indices(indices: np.ndarray, late_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    n = len(indices)
    late_n = max(1, int(math.ceil(n * late_fraction)))
    early = indices[:max(1, n - late_n)]
    late = indices[n - late_n:]
    return early, late


def weighted_depth(curve: Optional[np.ndarray], indices: np.ndarray) -> float:
    if curve is None:
        return float("nan")
    vals = np.asarray(curve, dtype=float)[indices]
    layers = indices.astype(float) + 1.0
    denom = float(np.nansum(np.abs(vals)))
    if denom <= 1e-12 or not np.isfinite(denom):
        return float("nan")
    return float(np.nansum(layers * np.abs(vals)) / denom)


def continuous_curve_metrics(prefix: str, curve: Optional[np.ndarray], indices: np.ndarray,
                             early: np.ndarray, late: np.ndarray) -> Dict[str, float]:
    if curve is None:
        return {f"{prefix}_{k}": float("nan") for k in ["auc", "late_mean", "early_mean", "late_ratio", "weighted_depth"]}
    c = np.asarray(curve, dtype=float)
    early_mean = float(np.nanmean(c[early]))
    late_mean = float(np.nanmean(c[late]))
    return {
        f"{prefix}_auc": float(np.nansum(c[indices])),
        f"{prefix}_late_mean": late_mean,
        f"{prefix}_early_mean": early_mean,
        f"{prefix}_late_ratio": float(late_mean / max(abs(early_mean), 1e-8)),
        f"{prefix}_weighted_depth": weighted_depth(c, indices),
    }


def attention_entropy_from_attns(atts, b: int, valid) -> Optional[np.ndarray]:
    if atts is None:
        return None
    rows = []
    for l in range(len(atts)):
        try:
            a = atts[l][b, :, valid, :][:, :, valid].detach().float().cpu().numpy()
            H = -(a * np.log(a + 1e-10)).sum(axis=-1)
            rows.append(float(H.mean()))
        except Exception:
            return None
    return np.asarray(rows, dtype=float)


def run_encoder_metrics_for_language(
    sents: List[str],
    targets: List[str],
    stem: str,
    target_stem: str,
    tokenizer,
    model,
    encoder,
    device: str,
    batch_size: int,
    max_length: int,
    require_attentions: bool,
    exclude_final_layer: bool,
    late_fraction: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    import torch

    set_tokenizer_lang(tokenizer, stem, target_stem)
    rc_rows, cs_rows, ae_rows = [], [], []
    sent_rows: List[Dict[str, Any]] = []
    saw_attn = False

    with torch.no_grad():
        for start in range(0, len(sents), batch_size):
            batch = sents[start:start + batch_size]
            enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True,
                          output_attentions=True, return_dict=True)
            hs = out.hidden_states
            atts = getattr(out, "attentions", None)
            if atts is not None:
                saw_attn = True
            elif require_attentions:
                raise RuntimeError("Attention weights unavailable. Try eager attention or remove --require_attentions.")
            n_layers = len(hs) - 1
            usable = usable_layer_indices(n_layers, exclude_final_layer=exclude_final_layer)
            early, late = late_split_indices(usable, late_fraction)

            for b, text in enumerate(batch):
                valid = mask[b].bool()
                if int(valid.sum().item()) < 2:
                    continue
                rc = np.zeros(n_layers, dtype=float)
                cs = np.zeros(n_layers, dtype=float)
                residual_norm = np.zeros(n_layers + 1, dtype=float)
                for l in range(n_layers + 1):
                    h = hs[l][b, valid, :].detach().float().cpu().numpy()
                    residual_norm[l] = float(np.linalg.norm(h, axis=1).mean())
                for l in range(n_layers):
                    h_l = hs[l][b, valid, :].detach().float().cpu().numpy()
                    h_next = hs[l + 1][b, valid, :].detach().float().cpu().numpy()
                    delta = h_next - h_l
                    nd = np.linalg.norm(delta, axis=1)
                    nh = np.linalg.norm(h_l, axis=1)
                    rc[l] = float((nd / np.maximum(nh, 1e-8)).mean())
                    cs[l] = float(((delta * h_l).sum(axis=1) / np.maximum(nd * nh, 1e-8)).mean())
                ae = attention_entropy_from_attns(atts, b, valid) if atts is not None else None
                if ae is not None:
                    ae_rows.append(ae)
                rc_rows.append(rc)
                cs_rows.append(cs)
                tgt_text = targets[start + b] if (start + b) < len(targets) else ""
                prem = sentence_premium(text, tgt_text, tokenizer, stem, target_stem)
                sent_row: Dict[str, Any] = {
                    "sentence_idx": start + b,
                    "stem": stem,
                    "frag_sent": prem["src_frag_sent"],
                    "premium_sent": prem["premium_sent"],
                    "effective_frag_sent": prem["effective_frag_sent"],
                    "target_frag_sent": prem["tgt_frag_sent"],
                    "n_words": prem["src_n_words"],
                    "n_tokens": prem["src_n_tokens"],
                    "n_chars": prem["src_n_chars"],
                    "target_n_words": prem["tgt_n_words"],
                    "target_n_tokens": prem["tgt_n_tokens"],
                    "target_n_chars": prem["tgt_n_chars"],
                }
                sent_row.update(continuous_curve_metrics("rc", rc, usable, early, late))
                sent_row.update(continuous_curve_metrics("cs", cs, usable, early, late))
                sent_row.update(continuous_curve_metrics("ae", ae, usable, early, late))
                sent_rows.append(sent_row)

    if not rc_rows:
        raise ValueError(f"No valid sentences for {stem}")
    rc_mat = np.stack(rc_rows)
    cs_mat = np.stack(cs_rows)
    ae_mat = np.stack(ae_rows) if (saw_attn and len(ae_rows) == len(rc_rows)) else None
    n_layers = rc_mat.shape[1]
    usable = usable_layer_indices(n_layers, exclude_final_layer=exclude_final_layer)
    early, late = late_split_indices(usable, late_fraction)

    rc_med = np.median(rc_mat, axis=0)
    cs_med = np.median(cs_mat, axis=0)
    ae_med = np.median(ae_mat, axis=0) if ae_mat is not None else None
    residual_growth = float(np.median([r[-1] / max(r[0], 1e-8) for r in []])) if False else float("nan")

    out = {
        "rc_med": rc_med, "rc_mean": np.mean(rc_mat, axis=0), "rc_std": np.std(rc_mat, axis=0), "rc_p90": np.percentile(rc_mat, 90, axis=0),
        "cs_med": cs_med, "cs_mean": np.mean(cs_mat, axis=0), "cs_std": np.std(cs_mat, axis=0), "cs_p90": np.percentile(cs_mat, 90, axis=0),
        "ae_available": ae_mat is not None,
        "ae_med": ae_med,
        "ae_mean": np.mean(ae_mat, axis=0) if ae_mat is not None else None,
        "ae_std": np.std(ae_mat, axis=0) if ae_mat is not None else None,
        "ae_p90": np.percentile(ae_mat, 90, axis=0) if ae_mat is not None else None,
        "n_layers": n_layers,
        "n_sents": len(rc_rows),
    }
    out.update(continuous_curve_metrics("rc", rc_med, usable, early, late))
    out.update(continuous_curve_metrics("cs", cs_med, usable, early, late))
    out.update(continuous_curve_metrics("ae", ae_med, usable, early, late))
    out["band"] = get_band_key(float(np.mean([r["frag_sent"] for r in sent_rows])))
    return out, sent_rows


def decoder_logit_effect_for_skip(model, tokenizer, encoder_layers, stem, target_stem, batch_src, batch_tgt,
                                  device, max_length, skip_layer: int) -> float:
    """Teacher-forced decoder probability shift when one encoder layer is frozen."""
    import torch
    set_tokenizer_lang(tokenizer, stem, target_stem)
    if not any(t.strip() for t in batch_tgt):
        return float("nan")
    try:
        inputs = tokenizer(batch_src, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        labels = tokenizer(text_target=batch_tgt, truncation=True, max_length=max_length, padding=True, return_tensors="pt")["input_ids"]
        inputs = {k: v.to(device) for k, v in inputs.items()}
        labels = labels.to(device)
        with torch.no_grad():
            full = model(**inputs, labels=labels, return_dict=True).logits.float()
            p_full = torch.softmax(full, dim=-1)
        with freeze_encoder_layer(encoder_layers, skip_layer):
            with torch.no_grad():
                alt = model(**inputs, labels=labels, return_dict=True).logits.float()
                p_alt = torch.softmax(alt, dim=-1)
        # L2 norm averaged over non-padding target positions.
        valid = labels.ne(getattr(tokenizer, "pad_token_id", -100))
        diff = torch.linalg.norm(p_full - p_alt, dim=-1)
        return float(diff[valid].mean().detach().cpu().item())
    except Exception:
        return float("nan")


def compute_causal_layer_effects(
    sents: List[str], targets: List[str], stem: str, target_stem: str, tokenizer, model, encoder, encoder_layers,
    device: str, batch_size: int, max_length: int, n_ci_sents: int, ci_reduction: str = "max",
) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, float]:
    """Paper-style layer skipping matrix adapted to encoder-decoder models."""
    import torch
    set_tokenizer_lang(tokenizer, stem, target_stem)
    n_layers = len(encoder_layers)
    effect = np.zeros((n_layers, n_layers), dtype=float)
    effect_count = np.zeros((n_layers, n_layers), dtype=float)
    logit_eff = np.full(n_layers, np.nan, dtype=float)
    logit_vals = [[] for _ in range(n_layers)]
    sents_ci = sents[:n_ci_sents]
    tgts_ci = targets[:n_ci_sents]
    reducer_max = ci_reduction == "max"

    with torch.no_grad():
        for start in range(0, len(sents_ci), batch_size):
            batch_src = sents_ci[start:start + batch_size]
            batch_tgt = tgts_ci[start:start + batch_size]
            enc = tokenizer(batch_src, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            base = encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
            base_hs = [h.detach().float().cpu().numpy() for h in base.hidden_states]
            valid = mask.bool().detach().cpu().numpy()
            for s in range(n_layers):
                with freeze_encoder_layer(encoder_layers, s):
                    alt = encoder(input_ids=ids, attention_mask=mask, output_hidden_states=True, return_dict=True)
                alt_hs = [h.detach().float().cpu().numpy() for h in alt.hidden_states]
                for l in range(s + 1, n_layers):
                    db = base_hs[l + 1] - base_hs[l]
                    da = alt_hs[l + 1] - alt_hs[l]
                    ratio = np.linalg.norm(db - da, axis=-1) / np.maximum(np.linalg.norm(db, axis=-1), 1e-8)
                    vals = ratio[valid]
                    if vals.size:
                        val = float(np.max(vals) if reducer_max else np.mean(vals))
                        if reducer_max:
                            effect[s, l] = max(effect[s, l], val)
                        else:
                            effect[s, l] += val
                            effect_count[s, l] += 1
                le = decoder_logit_effect_for_skip(model, tokenizer, encoder_layers, stem, target_stem,
                                                   batch_src, batch_tgt, device, max_length, s)
                if np.isfinite(le):
                    logit_vals[s].append(le)
    if not reducer_max:
        ok = effect_count > 0
        effect[ok] = effect[ok] / effect_count[ok]
    e = np.array([effect[s, s + 1:].mean() if s < n_layers - 1 else 0.0 for s in range(n_layers)], dtype=float)
    denom = float(np.nansum(e))
    depth_score = float(np.nansum((np.arange(n_layers) + 1) * e) / denom) if denom > 1e-12 else float("nan")
    for s, vals in enumerate(logit_vals):
        if vals:
            logit_eff[s] = float(np.mean(vals))
    denom_l = float(np.nansum(logit_eff))
    logit_depth = float(np.nansum((np.arange(n_layers) + 1) * logit_eff) / denom_l) if denom_l > 1e-12 else float("nan")
    return effect, e, depth_score, logit_eff, logit_depth


# =============================================================================
# Plotting
# =============================================================================

def band_curve_plot(records, key: str, ax, ylabel: str, title: str):
    data = defaultdict(list)
    n_layers = None
    for r in records:
        arr = r.get(key)
        if arr is None:
            continue
        arr = np.asarray(arr, dtype=float)
        if not np.all(np.isfinite(arr)):
            continue
        data[r["band"]].append(arr)
        n_layers = len(arr)
    if not n_layers:
        ax.axis("off"); ax.text(0.5, 0.5, "unavailable", ha="center", va="center"); return
    layers = np.arange(1, n_layers + 1)
    for (bkey, blabel, _), col, ls in zip(BANDS, BAND_COLORS, BAND_DASHES):
        arrs = data.get(bkey, [])
        if len(arrs) < 1:
            continue
        mat = np.stack(arrs)
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        ax.plot(layers, mean, color=col, ls=ls, lw=1.6, label=blabel.split()[0])
        if len(arrs) > 1:
            ax.fill_between(layers, mean - std, mean + std, color=col, alpha=0.10)
    ax.set_xlabel("Encoder layer $l$")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, pad=4)
    ax.legend(framealpha=0.92, edgecolor="#ccc", fontsize=7.5)


def scatter_metric(records, metric: str, ax, ylabel: str, title: str,
                   x_key: str = "frag_rate", xlabel: str = "Subword fragmentation $f_{spm}$"):
    xs = np.array([r.get(x_key, float("nan")) for r in records], dtype=float)
    ys = np.array([r.get(metric, float("nan")) for r in records], dtype=float)
    rho, p, lo, hi, _ = pearson_ci(xs, ys)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if ok.sum() >= 4 and not np.isnan(rho):
        m, b = np.polyfit(xs[ok], ys[ok], 1)
        xx = np.linspace(xs[ok].min() - .05, xs[ok].max() + .05, 200)
        ax.plot(xx, m * xx + b, color=CB["red"], ls="--", lw=1.4)
    for r in records:
        x = r.get(x_key, float("nan"))
        y = r.get(metric, float("nan"))
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        fam = r.get("family", "Other")
        ax.scatter(x, y, s=42, color=FAMILY_COLOR.get(fam, CB["grey"]),
                   marker=FAMILY_MARKER.get(fam, "o"), edgecolors="white", linewidths=0.5, alpha=0.88, zorder=4)
    ann_rho(ax, rho, p, lo, hi)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, pad=4)


def fig_model_validity(valid_rows: List[Dict[str, Any]], out_dir: Path):
    if not valid_rows:
        return
    labels = [r["model_alias"] for r in valid_rows]
    checks = ["hidden_state_count_ok", "layer_skip_runs", "decoder_logit_effect_available", "attentions_available"]
    mat = np.array([[1 if r.get(c) else 0 for c in checks] for r in valid_rows], dtype=float)
    fig, ax = plt.subplots(figsize=(max(4.8, len(labels) * 0.7), 2.4))
    im = ax.imshow(mat, aspect="auto", vmin=0, vmax=1, cmap="Greys")
    ax.set_xticks(range(len(checks)))
    ax.set_xticklabels([c.replace("_", "\n") for c in checks], fontsize=7.5)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_title("Architecture validity checks for residual-depth analysis", fontsize=10)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, "✓" if mat[i, j] else "×", ha="center", va="center", color=CB["red"] if mat[i,j] == 0 else CB["green"], fontsize=12)
    fig.tight_layout(pad=0.4)
    save_fig(fig, out_dir, "fig0_model_validity_checks")


def fig_layer_diagnostics(records: List[Dict[str, Any]], out_dir: Path):
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model_alias"]].append(r)
    for model_alias, recs in by_model.items():
        fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.0))
        band_curve_plot(recs, "rc_med", axes[0], r"RC$(l)=||\Delta h_l||/||h_l||$", "Relative contribution")
        band_curve_plot(recs, "cs_med", axes[1], r"CS$(l)=\cos(\Delta h_l,h_l)$", "Cosine phase")
        axes[1].axhline(0, color=CB["grey"], lw=0.8, ls=":")
        band_curve_plot(recs, "ae_med", axes[2], r"Attention entropy $H(l)$", "Attention entropy")
        fig.suptitle(f"{model_alias}: layer diagnostics by fragmentation band", fontsize=11, y=1.03)
        fig.tight_layout(pad=0.4, w_pad=1.0)
        save_fig(fig, out_dir, f"fig1_layer_diagnostics_{model_alias}")


def fig_processing_load(records: List[Dict[str, Any]], out_dir: Path):
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model_alias"]].append(r)
    metrics = [
        ("rc_late_mean", "Late RC", "Late residual activity"),
        ("rc_weighted_depth", "RC weighted depth", "RC weighted depth"),
        ("ae_late_mean", "Late AE", "Late attention entropy"),
        ("ae_weighted_depth", "AE weighted depth", "AE weighted depth"),
    ]
    n = len(by_model)
    fig = plt.figure(figsize=(10.2, max(3.0, 2.7 * n)))
    gs = gridspec.GridSpec(n, len(metrics), figure=fig, hspace=0.45, wspace=0.45)
    for i, (model_alias, recs) in enumerate(by_model.items()):
        for j, (metric, ylabel, title) in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            scatter_metric(recs, metric, ax, ylabel, f"{model_alias}: {title}")
    fig.suptitle("Continuous non-saturated processing-load metrics", fontsize=11, y=1.01)
    save_fig(fig, out_dir, "fig2_processing_load_multimodel")


def fig_premium_processing_load(records: List[Dict[str, Any]], out_dir: Path):
    """Same processing-load plots but using English-relative tokenization premium."""
    by_model = defaultdict(list)
    for r in records:
        if np.isfinite(r.get("premium_corpus", float("nan"))):
            by_model[r["model_alias"]].append(r)
    if not by_model:
        print("  [skip] fig_premium_processing_load: no target-English premium values available")
        return
    metrics = [
        ("rc_late_mean", "Late RC", "Late residual activity"),
        ("rc_weighted_depth", "RC weighted depth", "RC weighted depth"),
        ("ae_late_mean", "Late AE", "Late attention entropy"),
        ("ae_weighted_depth", "AE weighted depth", "AE weighted depth"),
    ]
    fig = plt.figure(figsize=(10.2, max(3.0, 2.7 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), len(metrics), figure=fig, hspace=0.45, wspace=0.45)
    for i, (model_alias, recs) in enumerate(by_model.items()):
        for j, (metric, ylabel, title) in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            scatter_metric(recs, metric, ax, ylabel, f"{model_alias}: {title}",
                           x_key="premium_corpus",
                           xlabel="Tokenization premium vs English $P_{tok}$")
    fig.suptitle("Processing load vs English-relative tokenization premium", fontsize=11, y=1.01)
    save_fig(fig, out_dir, "fig2b_processing_load_vs_premium")


def fig_effective_fragmentation_processing_load(records: List[Dict[str, Any]], out_dir: Path):
    """Processing-load plots using effective fragmentation f_eff = f_src * premium."""
    by_model = defaultdict(list)
    for r in records:
        if np.isfinite(r.get("effective_frag_rate", float("nan"))):
            by_model[r["model_alias"]].append(r)
    if not by_model:
        print("  [skip] fig_effective_fragmentation_processing_load: no effective fragmentation values available")
        return
    metrics = [
        ("rc_late_mean", "Late RC", "Late residual activity"),
        ("rc_weighted_depth", "RC weighted depth", "RC weighted depth"),
        ("ae_late_mean", "Late AE", "Late attention entropy"),
        ("ae_weighted_depth", "AE weighted depth", "AE weighted depth"),
    ]
    fig = plt.figure(figsize=(10.2, max(3.0, 2.7 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), len(metrics), figure=fig, hspace=0.45, wspace=0.45)
    for i, (model_alias, recs) in enumerate(by_model.items()):
        for j, (metric, ylabel, title) in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            scatter_metric(recs, metric, ax, ylabel, f"{model_alias}: {title}",
                           x_key="effective_frag_rate",
                           xlabel=r"Effective fragmentation $f_{eff}=f_{src}	imes P_{tok}$")
    fig.suptitle(r"Processing load vs effective fragmentation $f_{eff}=f_{src}	imes P_{tok}$", fontsize=11, y=1.01)
    save_fig(fig, out_dir, "fig2c_processing_load_vs_effective_fragmentation")


def fig_matched_sentence_premium(sentence_rows: List[Dict[str, Any]], out_dir: Path):
    if not sentence_rows:
        return
    by_model = defaultdict(list)
    for r in sentence_rows:
        if np.isfinite(r.get("premium_sent", float("nan"))):
            by_model[r["model_alias"]].append(r)
    if not by_model:
        print("  [skip] fig_matched_sentence_premium: no sentence premium values available")
        return
    metrics = ["rc_late_mean", "rc_weighted_depth", "ae_late_mean", "ae_weighted_depth"]
    fig = plt.figure(figsize=(10.0, max(3.0, 2.8 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), len(metrics), figure=fig, hspace=0.45, wspace=0.45)
    for i, (model_alias, rows) in enumerate(by_model.items()):
        for j, metric in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            xs = np.array([r.get("premium_sent", float("nan")) for r in rows], dtype=float)
            ys = np.array([r.get(metric, float("nan")) for r in rows], dtype=float)
            rho, p, lo, hi, _ = fixed_effect_corr(rows, "premium_sent", metric, "sentence_idx")
            ok = np.isfinite(xs) & np.isfinite(ys)
            ax.scatter(xs[ok], ys[ok], s=9, alpha=0.18, color=CB["sky"], edgecolors="none")
            ann_rho(ax, rho, p, lo, hi)
            ax.set_xlabel("Sentence premium vs English $P_{sent}$")
            ax.set_ylabel(metric.replace("_", " "))
            ax.set_title(f"{model_alias}: premium-matched {metric}", fontsize=9)
    fig.suptitle("Matched-sentence analysis using tokenization premium vs English", fontsize=11, y=1.02)
    save_fig(fig, out_dir, "fig5b_matched_sentence_premium_multimodel")


def fig_matched_sentence_effective_fragmentation(sentence_rows: List[Dict[str, Any]], out_dir: Path):
    if not sentence_rows:
        return
    by_model = defaultdict(list)
    for r in sentence_rows:
        if np.isfinite(r.get("effective_frag_sent", float("nan"))):
            by_model[r["model_alias"]].append(r)
    if not by_model:
        print("  [skip] fig_matched_sentence_effective_fragmentation: no sentence effective fragmentation values available")
        return
    metrics = ["rc_late_mean", "rc_weighted_depth", "ae_late_mean", "ae_weighted_depth"]
    fig = plt.figure(figsize=(10.0, max(3.0, 2.8 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), len(metrics), figure=fig, hspace=0.45, wspace=0.45)
    for i, (model_alias, rows) in enumerate(by_model.items()):
        for j, metric in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            xs = np.array([r.get("effective_frag_sent", float("nan")) for r in rows], dtype=float)
            ys = np.array([r.get(metric, float("nan")) for r in rows], dtype=float)
            rho, p, lo, hi, _ = fixed_effect_corr(rows, "effective_frag_sent", metric, "sentence_idx")
            ok = np.isfinite(xs) & np.isfinite(ys)
            ax.scatter(xs[ok], ys[ok], s=9, alpha=0.18, color=CB["sky"], edgecolors="none")
            ann_rho(ax, rho, p, lo, hi)
            ax.set_xlabel(r"Sentence effective frag. $f_{sent}	imes P_{sent}$")
            ax.set_ylabel(metric.replace("_", " "))
            ax.set_title(f"{model_alias}: effective-frag matched {metric}", fontsize=9)
    fig.suptitle(r"Matched-sentence analysis using effective fragmentation $f_{sent}	imes P_{sent}$", fontsize=11, y=1.02)
    save_fig(fig, out_dir, "fig5c_matched_sentence_effective_fragmentation_multimodel")


def fig_depth_and_logit(records: List[Dict[str, Any]], out_dir: Path):
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model_alias"]].append(r)
    metrics = [
        ("depth_score", "Layer-effect depth $d$", "Residual-freezing depth"),
        ("logit_depth_score", "Logit-effect depth $d_y$", "Decoder-logit depth"),
    ]
    fig = plt.figure(figsize=(8.5, max(3.0, 2.8 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), len(metrics), figure=fig, hspace=0.45, wspace=0.4)
    for i, (model_alias, recs) in enumerate(by_model.items()):
        for j, (metric, ylabel, title) in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            scatter_metric(recs, metric, ax, ylabel, f"{model_alias}: {title}")
    fig.suptitle("Does fragmentation shift dependency-sensitive computation depth?", fontsize=11, y=1.01)
    save_fig(fig, out_dir, "fig3_depth_scores_multimodel")


def fig_effect_heatmaps(effect_rows: List[Dict[str, Any]], out_dir: Path, max_panels: int = 6):
    for row in effect_rows[:max_panels]:
        mat = row.get("effect_matrix")
        if mat is None or not np.all(np.isfinite(mat)):
            continue
        model_alias = row["model_alias"]
        stem = row["stem"]
        n = mat.shape[0]
        fig, ax = plt.subplots(figsize=(4.0, 3.6))
        im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=np.nanpercentile(mat, 98))
        plt.colorbar(im, ax=ax, pad=0.01, label="Relative change")
        ax.set_xlabel("Effect measured at layer $l$")
        ax.set_ylabel("Skipped layer $s$")
        ax.set_xticks(range(n)); ax.set_xticklabels([str(i+1) for i in range(n)], fontsize=6)
        ax.set_yticks(range(n)); ax.set_yticklabels([str(i+1) for i in range(n)], fontsize=6)
        ax.set_title(f"{model_alias} / {stem}: layer-skip effect matrix", fontsize=9.5)
        fig.tight_layout(pad=0.4)
        save_fig(fig, out_dir, f"fig4_effect_heatmap_{model_alias}_{stem}")


def fig_matched_sentence(sentence_rows: List[Dict[str, Any]], out_dir: Path):
    if not sentence_rows:
        return
    by_model = defaultdict(list)
    for r in sentence_rows:
        by_model[r["model_alias"]].append(r)
    metrics = ["rc_late_mean", "rc_weighted_depth", "ae_late_mean", "ae_weighted_depth"]
    fig = plt.figure(figsize=(10.0, max(3.0, 2.8 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), len(metrics), figure=fig, hspace=0.45, wspace=0.45)
    for i, (model_alias, rows) in enumerate(by_model.items()):
        for j, metric in enumerate(metrics):
            ax = fig.add_subplot(gs[i, j])
            xs = np.array([r["frag_sent"] for r in rows], dtype=float)
            ys = np.array([r.get(metric, float("nan")) for r in rows], dtype=float)
            rho, p, lo, hi, _ = fixed_effect_corr(rows, "frag_sent", metric, "sentence_idx")
            ok = np.isfinite(xs) & np.isfinite(ys)
            ax.scatter(xs[ok], ys[ok], s=9, alpha=0.18, color=CB["sky"], edgecolors="none")
            ann_rho(ax, rho, p, lo, hi)
            ax.set_xlabel("Sentence fragmentation $f_{sent}$")
            ax.set_ylabel(metric.replace("_", " "))
            ax.set_title(f"{model_alias}: matched {metric}", fontsize=9)
    fig.suptitle("Parallel FLORES matched-sentence analysis\nCorrelation after demeaning within sentence index", fontsize=11, y=1.02)
    save_fig(fig, out_dir, "fig5_matched_sentence_multimodel")


def fig_morphdrop_motivation(records: List[Dict[str, Any]], out_dir: Path):
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model_alias"]].append(r)
    fig = plt.figure(figsize=(10.2, max(3.0, 3.1 * len(by_model))))
    gs = gridspec.GridSpec(len(by_model), 3, figure=fig, hspace=0.5, wspace=0.35)
    for i, (model_alias, recs) in enumerate(by_model.items()):
        ax1 = fig.add_subplot(gs[i, 0]); ax2 = fig.add_subplot(gs[i, 1]); ax3 = fig.add_subplot(gs[i, 2])
        band_curve_plot(recs, "rc_med", ax1, "RC", f"{model_alias}: residual load")
        scatter_metric(recs, "ae_late_mean", ax2, "Late AE", "Fragmentation → refinement")
        scatter_metric(recs, "depth_score", ax3, "Dependency depth", "Depth often flat")
    fig.suptitle("Motivation for MORPH-DROP: preserve layers when refinement load is high", fontsize=11, y=1.02)
    save_fig(fig, out_dir, "fig6_morphdrop_motivation")


# =============================================================================
# Reports
# =============================================================================

def write_layer_curves(records: List[Dict[str, Any]], out_dir: Path):
    rows = []
    max_layers = max(int(r["n_layers"]) for r in records)
    fields = ["model_alias", "model_name", "stem", "frag_rate", "premium_corpus", "effective_frag_rate", "family", "band", "metric", "summary"] + [f"layer_{i}" for i in range(1, max_layers + 1)]
    for r in records:
        for metric in ["rc", "cs", "ae", "layer_effect_importance", "logit_effect_importance"]:
            if metric in ["layer_effect_importance", "logit_effect_importance"]:
                arr = r.get(metric)
                if arr is None:
                    continue
                base = {"model_alias": r["model_alias"], "model_name": r["model_name"], "stem": r["stem"],
                        "frag_rate": r["frag_rate"], "premium_corpus": r.get("premium_corpus", float("nan")), "effective_frag_rate": r.get("effective_frag_rate", float("nan")), "family": r["family"], "band": r["band"],
                        "metric": metric, "summary": "importance"}
                for i, v in enumerate(arr):
                    base[f"layer_{i+1}"] = float(v)
                rows.append(base)
                continue
            for summary in ["med", "mean", "std", "p90"]:
                key = f"{metric}_{summary}"
                arr = r.get(key)
                if arr is None:
                    continue
                base = {"model_alias": r["model_alias"], "model_name": r["model_name"], "stem": r["stem"],
                        "frag_rate": r["frag_rate"], "premium_corpus": r.get("premium_corpus", float("nan")), "effective_frag_rate": r.get("effective_frag_rate", float("nan")), "family": r["family"], "band": r["band"],
                        "metric": metric, "summary": summary}
                for i, v in enumerate(arr):
                    base[f"layer_{i+1}"] = float(v)
                rows.append(base)
    write_tsv(out_dir / "layer_curves.tsv", rows, fields)


def correlation_report(records: List[Dict[str, Any]], out_dir: Path):
    metrics = ["rc_late_mean", "rc_late_ratio", "rc_weighted_depth", "ae_late_mean", "ae_late_ratio", "ae_weighted_depth", "depth_score", "logit_depth_score"]
    x_specs = [
        ("frag_rate", "source_fragmentation"),
        ("premium_corpus", "tokenization_premium_corpus"),
        ("premium_mean", "tokenization_premium_mean"),
        ("effective_frag_rate", "effective_fragmentation_frag_x_premium_corpus"),
        ("effective_frag_mean", "effective_fragmentation_frag_x_premium_mean"),
    ]
    rows = []
    by_model = defaultdict(list)
    for r in records:
        by_model[r["model_alias"]].append(r)
    for model_alias, recs in by_model.items():
        C = np.array([[r["mean_words"], r["mean_tokens"], r["mean_chars"], r["type_token_ratio"]] for r in recs], dtype=float)
        for x_key, x_name in x_specs:
            x = np.array([r.get(x_key, float("nan")) for r in recs], dtype=float)
            for metric in metrics:
                y = np.array([r.get(metric, float("nan")) for r in recs], dtype=float)
                pr, pp, lo, hi, n = pearson_ci(x, y)
                sr, spv, _ = spearman_stat(x, y)
                pc, pcp, pcn = partial_corr(x, y, C)
                rows.append({"model_alias": model_alias, "x_metric": x_name, "x_key": x_key, "metric": metric,
                             "pearson_r": pr, "pearson_p": pp, "pearson_ci_lo": lo, "pearson_ci_hi": hi,
                             "spearman_r": sr, "spearman_p": spv,
                             "partial_r_controls": pc, "partial_p_controls": pcp, "partial_n": pcn, "n": n})
    fields = ["model_alias", "x_metric", "x_key", "metric", "pearson_r", "pearson_p", "pearson_ci_lo", "pearson_ci_hi", "spearman_r", "spearman_p", "partial_r_controls", "partial_p_controls", "partial_n", "n"]
    write_tsv(out_dir / "correlation_report.tsv", rows, fields)
    return rows


def matched_sentence_report(sentence_rows: List[Dict[str, Any]], out_dir: Path):
    rows = []
    by_model = defaultdict(list)
    for r in sentence_rows:
        by_model[r["model_alias"]].append(r)
    for model_alias, recs in by_model.items():
        for x_key, x_name in [("frag_sent", "source_sentence_fragmentation"), ("premium_sent", "sentence_tokenization_premium"), ("effective_frag_sent", "sentence_effective_fragmentation_frag_x_premium")]:
            for metric in ["rc_late_mean", "rc_weighted_depth", "ae_late_mean", "ae_weighted_depth"]:
                rho, p, lo, hi, n = fixed_effect_corr(recs, x_key, metric, "sentence_idx")
                rows.append({"model_alias": model_alias, "x_metric": x_name, "x_key": x_key, "metric": metric, "fixed_effect_r": rho, "p": p, "ci_lo": lo, "ci_hi": hi, "n": n})
    write_tsv(out_dir / "matched_sentence_report.tsv", rows, ["model_alias", "x_metric", "x_key", "metric", "fixed_effect_r", "p", "ci_lo", "ci_hi", "n"])
    return rows


def write_summary(args, valid_rows, records, corr_rows, matched_rows, out_dir: Path):
    lines = []
    lines.append("=" * 78)
    lines.append("Multimodel MORPH-DROP Motivation Analysis v6")
    lines.append("=" * 78)
    lines.append(f"Models: {', '.join(sorted(set(r['model_alias'] for r in records)))}")
    lines.append(f"Languages processed: {len(records)} model-language pairs")
    lines.append(f"Encoder-decoder adaptation: future-token causal-LM test is reported as N/A; decoder-logit effect is used instead.")
    lines.append("")
    lines.append("Validity checks:")
    for r in valid_rows:
        lines.append(f"  {r['model_alias']}: type={r.get('model_type')} layers={r.get('n_encoder_layers')} hidden_states={r.get('hidden_state_count_ok')} skip_runs={r.get('layer_skip_runs')} logit_effect={r.get('decoder_logit_effect_available')} norm={r.get('norm_style_heuristic')}")
    lines.append("")
    lines.append("Key correlations with source fragmentation, English-relative premium, and effective fragmentation:")
    for row in corr_rows:
        if row["metric"] in ["rc_late_mean", "ae_late_mean", "depth_score", "logit_depth_score"]:
            lines.append(f"  {row['model_alias']:<12} {row['x_metric']:<29} {row['metric']:<18} r={row['pearson_r']: .3f} p={row['pearson_p']:.2e} CI=[{row['pearson_ci_lo']: .3f},{row['pearson_ci_hi']: .3f}] partial={row['partial_r_controls']: .3f}")
    lines.append("")
    lines.append("Matched-sentence fixed effects:")
    for row in matched_rows:
        if row["metric"] in ["rc_late_mean", "ae_late_mean"]:
            lines.append(f"  {row['model_alias']:<12} {row['x_metric']:<29} {row['metric']:<18} r_FE={row['fixed_effect_r']: .3f} p={row['p']:.2e} CI=[{row['ci_lo']: .3f},{row['ci_hi']: .3f}]")
    lines.append("")
    lines.append("Paper-safe story:")
    lines.append("  Tokenization premium is |tok(source)|/|tok(English target)|, following tokenizer parity analysis.")
    lines.append("  Effective fragmentation is f_eff = source_fragmentation * premium, computed per sentence and per language.")
    lines.append("  If late RC/AE increase with source fragmentation, premium, and/or effective fragmentation while dependency depth remains weak or flat,")
    lines.append("  the evidence motivates MORPH-DROP as premium-aware preservation of late refinement layers,")
    lines.append("  not as a claim that morphology causes deeper causal computation.")
    (out_dir / "analysis_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flores_dir", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, default=Path("./mda_multimodel_v6"))
    ap.add_argument("--model_suite", type=str, default="nllb,mbart,mt5-small", help="Comma list of presets: nllb,mbart,mt5-small,mt5-base")
    ap.add_argument("--models", type=str, default=None, help="Comma list of explicit HuggingFace model names. Overrides --model_suite.")
    ap.add_argument("--target_stem", type=str, default="eng_Latn")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_sents", type=int, default=100)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--max_languages", type=int, default=None)
    ap.add_argument("--pattern", type=str, default=None)
    ap.add_argument("--frag_max", type=float, default=4.0)
    ap.add_argument("--n_ci_sents", type=int, default=32)
    ap.add_argument("--skip_ci", action="store_true")
    ap.add_argument("--ci_reduction", choices=["max", "mean"], default="max")
    ap.add_argument("--late_fraction", type=float, default=0.5)
    ap.add_argument("--exclude_final_layer", action="store_true", default=True)
    ap.add_argument("--include_final_layer", dest="exclude_final_layer", action="store_false")
    ap.add_argument("--require_attentions", action="store_true")
    ap.add_argument("--no_eager_attention", action="store_true")
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    specs = resolve_model_specs(args.model_suite, args.models)
    files = discover_files(args.flores_dir, args.pattern, args.max_languages)
    if not files:
        sys.exit(f"[ERROR] No files found in {args.flores_dir}")

    all_records: List[Dict[str, Any]] = []
    all_sentence_rows: List[Dict[str, Any]] = []
    valid_rows: List[Dict[str, Any]] = []
    effect_rows: List[Dict[str, Any]] = []
    excluded_rows: List[Dict[str, Any]] = []

    for spec in specs:
        print("\n" + "=" * 78)
        print(f"Loading model {spec.alias}: {spec.hf_name}")
        print("=" * 78)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_name)
        load_kwargs = {"torch_dtype": torch.float32}
        if not args.no_eager_attention:
            load_kwargs["attn_implementation"] = "eager"
        try:
            model = AutoModelForSeq2SeqLM.from_pretrained(spec.hf_name, **load_kwargs)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            model = AutoModelForSeq2SeqLM.from_pretrained(spec.hf_name, **load_kwargs)
        model = model.to(device).eval()
        encoder = get_encoder(model)
        encoder_layers = get_encoder_layers(encoder)
        print(f"Encoder layers: {len(encoder_layers)}")

        # Validate on first usable file.
        sample_src, sample_tgt = None, None
        sample_stem = "eng_Latn"
        for f in files:
            s, t = load_parallel(f, max_sents=1)
            if s:
                sample_src, sample_tgt, sample_stem = s[0], (t[0] if t else ""), stem_from_path(f)
                break
        if sample_src is not None:
            v = validate_model_characteristics(model, tokenizer, encoder, encoder_layers, device, args.max_length,
                                               sample_src, sample_tgt or sample_src, sample_stem, args.target_stem)
            v.update({"model_alias": spec.alias, "model_name": spec.hf_name})
            valid_rows.append(v)

        for idx, fpath in enumerate(files, 1):
            stem = stem_from_path(fpath)
            sys.stdout.write(f"  ({idx:3d}/{len(files)}) {spec.alias}/{stem:<22}")
            sys.stdout.flush()
            sents, tgts = load_parallel(fpath, args.max_sents)
            if len(sents) < 5:
                sys.stdout.write(" SKIP (<5 sentences)\n")
                continue
            controls = language_controls(sents, tgts, tokenizer, stem, args.target_stem)
            frag = controls["frag_rate"]
            base = {
                "model_alias": spec.alias,
                "model_name": spec.hf_name,
                "stem": stem,
                "path": str(fpath),
                "family": FAMILY_MAP.get(stem, "Other"),
                **controls,
            }
            if frag > args.frag_max:
                excluded_rows.append({**base, "reason": f"frag_rate>{args.frag_max}"})
                sys.stdout.write(f" EXCLUDED frag={frag:.2f}\n")
                continue
            try:
                metrics, sent_rows = run_encoder_metrics_for_language(
                    sents, tgts, stem, args.target_stem, tokenizer, model, encoder, device,
                    args.batch_size, args.max_length, args.require_attentions,
                    args.exclude_final_layer, args.late_fraction,
                )
                ci_mat = None; layer_imp = None; depth_score = float("nan"); logit_imp = None; logit_depth = float("nan")
                if not args.skip_ci and args.n_ci_sents > 0:
                    ci_mat, layer_imp, depth_score, logit_imp, logit_depth = compute_causal_layer_effects(
                        sents, tgts, stem, args.target_stem, tokenizer, model, encoder, encoder_layers,
                        device, args.batch_size, args.max_length, args.n_ci_sents, args.ci_reduction)
                    effect_rows.append({"model_alias": spec.alias, "model_name": spec.hf_name, "stem": stem, "effect_matrix": ci_mat})
                rec = {**base, **metrics, "band": get_band_key(frag), "depth_score": depth_score,
                       "logit_depth_score": logit_depth, "layer_effect_importance": layer_imp,
                       "logit_effect_importance": logit_imp}
                all_records.append(rec)
                for sr in sent_rows:
                    sr.update({"model_alias": spec.alias, "model_name": spec.hf_name, "family": base["family"], "band": rec["band"]})
                    all_sentence_rows.append(sr)
                sys.stdout.write(f" frag={frag:.3f} prem={rec.get('premium_corpus', float('nan')):.3f} eff={rec.get('effective_frag_rate', float('nan')):.3f} band={rec['band']} lateRC={rec['rc_late_mean']:.3f} lateAE={rec['ae_late_mean']:.3f} d={depth_score if np.isfinite(depth_score) else float('nan'):.3f}\n")
            except Exception as exc:
                sys.stdout.write(f" ERROR {type(exc).__name__}: {exc}\n")
                continue
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not all_records:
        sys.exit("[ERROR] No model-language records were produced.")

    # Write scalar records.
    scalar_fields = ["model_alias", "model_name", "stem", "path", "family", "band", "frag_rate", "target_frag_rate", "premium_mean", "premium_median", "premium_corpus", "effective_frag_rate", "effective_frag_mean", "effective_frag_median", "mean_words", "mean_tokens", "mean_chars", "std_tokens", "target_mean_words", "target_mean_tokens", "target_mean_chars", "type_token_ratio", "n_layers", "n_sents", "ae_available", "rc_late_mean", "rc_late_ratio", "rc_weighted_depth", "ae_late_mean", "ae_late_ratio", "ae_weighted_depth", "depth_score", "logit_depth_score"]
    write_tsv(args.output_dir / "model_language_metrics.tsv", all_records, scalar_fields)
    write_tsv(args.output_dir / "excluded_languages.tsv", excluded_rows, ["model_alias", "model_name", "stem", "path", "family", "frag_rate", "premium_corpus", "effective_frag_rate", "reason"])
    write_tsv(args.output_dir / "model_validity_checks.tsv", valid_rows, ["model_alias", "model_name", "model_type", "is_encoder_decoder", "n_encoder_layers", "norm_style_heuristic", "hidden_states_available", "hidden_state_count_ok", "attentions_available", "residual_delta_finite", "layer_skip_runs", "decoder_logit_effect_available", "future_token_test_valid", "validity_note"])
    sent_fields = ["model_alias", "model_name", "stem", "family", "band", "sentence_idx", "frag_sent", "premium_sent", "effective_frag_sent", "target_frag_sent", "n_words", "n_tokens", "n_chars", "target_n_words", "target_n_tokens", "target_n_chars", "rc_late_mean", "rc_weighted_depth", "ae_late_mean", "ae_weighted_depth"]
    write_tsv(args.output_dir / "sentence_level_metrics.tsv", all_sentence_rows, sent_fields)
    write_layer_curves(all_records, args.output_dir)
    corr_rows = correlation_report(all_records, args.output_dir)
    matched_rows = matched_sentence_report(all_sentence_rows, args.output_dir)

    print("\nGenerating ACL-style figures...")
    fig_model_validity(valid_rows, args.output_dir)
    fig_layer_diagnostics(all_records, args.output_dir)
    fig_processing_load(all_records, args.output_dir)
    fig_premium_processing_load(all_records, args.output_dir)
    fig_effective_fragmentation_processing_load(all_records, args.output_dir)
    fig_depth_and_logit(all_records, args.output_dir)
    fig_effect_heatmaps(effect_rows, args.output_dir)
    fig_matched_sentence(all_sentence_rows, args.output_dir)
    fig_matched_sentence_premium(all_sentence_rows, args.output_dir)
    fig_matched_sentence_effective_fragmentation(all_sentence_rows, args.output_dir)
    fig_morphdrop_motivation(all_records, args.output_dir)
    write_summary(args, valid_rows, all_records, corr_rows, matched_rows, args.output_dir)
    print(f"\nAll outputs -> {args.output_dir.resolve()}/")


if __name__ == "__main__":
    main()