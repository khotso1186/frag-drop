"""
ladbc/training/morphdrop.py
===========================
MORPH-DROP / Premium-Calibrated Fragmentation-Aware Residual-Refinement Dropping.

This module implements both the proposed policy and the main layer-dropping
baselines used in the paper experiments.

Key design choices
------------------
1. The proposed policy is *premium-calibrated*: it uses
       f_eff = f_src * P_tok(lang|English)
   where f_src is batch source fragmentation and P_tok is a language-level
   English-relative tokenizer premium estimated on a small parallel calibration
   set.  This follows tokenizer-parity analysis but does not require English
   targets at inference time.
2. It avoids manually tuned low/mid/high thresholds in the proposed mode. A
   calibration script rank-normalizes language burden and chooses language masks
   to match one compute budget, kappa = uniform_keep_frac.
3. It avoids tuned RC/AE weights. Layer importance is computed by the calibration
   script as max(ranknorm(RC), ranknorm(AE)); a layer is kept if either residual
   movement or attention entropy says it remains active.
4. It protects early layers and final layer by default, and only drops
   middle-late refinement candidates.

The legacy banded MORPH-DROP modes are kept for ablations/backward
compatibility. The new proposed mode is: mode="premium_calibrated".
"""


from __future__ import annotations

import time
import csv
import gc
import json
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

_WORD_RE = re.compile(r"\S+")

BAND_ORDER = ["low", "mid", "high", "vhigh"]
BAND_LABELS = {"low": "Low", "mid": "Mid", "high": "High", "vhigh": "V.High"}


def batch_frag_rate(src_texts: Sequence[str], input_ids: torch.Tensor, pad_token_id: int = 1) -> float:
    """Mean subword-token / whitespace-word fragmentation for a batch."""
    if not src_texts:
        return 1.0
    rates: List[float] = []
    for text, ids in zip(src_texts, input_ids):
        if not text:
            continue
        n_words = max(1, len(_WORD_RE.findall(str(text))))
        n_toks = max(1, int((ids != pad_token_id).sum().item()))
        rates.append(n_toks / n_words)
    return float(sum(rates) / len(rates)) if rates else 1.0


def dominant_lang(src_langs: Optional[Sequence[str]]) -> str:
    if not src_langs:
        return "unknown"
    counts: Dict[str, int] = {}
    for x in src_langs:
        k = str(x or "unknown")
        counts[k] = counts.get(k, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def frag_band(frag_rate: float, low: float = 1.5, mid: float = 2.0, high: float = 2.5) -> str:
    if frag_rate < low:
        return "low"
    if frag_rate < mid:
        return "mid"
    if frag_rate < high:
        return "high"
    return "vhigh"



class _IdentityLayer(nn.Module):
    """Residual-preserving layer replacement used for encoder/decoder layer skipping.

    This module is intentionally installed into the HuggingFace ``ModuleList``
    during the drop context instead of only monkey-patching ``layer.forward``.
    Newer Transformers releases wrap decoder layers with helper classes whose
    ``__call__`` path may not respect a simple instance-level ``forward``
    assignment. Replacing the module itself is more reliable and makes the
    layer drop observable in both outputs and timing.

    The return convention matches BART/NLLB/M2M-style encoder/decoder layers:
      - encoder no attentions:       (hidden_states,)
      - encoder attentions:          (hidden_states, None)
      - decoder no cache/attn:       (hidden_states,)
      - decoder attentions:          (hidden_states, None, None)
      - decoder cache:               (..., past_key_value)
    """

    def __init__(self, is_decoder: bool = False):
        super().__init__()
        self.is_decoder = bool(is_decoder)

    def forward(self, hidden_states=None, *args, **kwargs):
        if hidden_states is None:
            hidden_states = kwargs.get("hidden_states", None)
        if hidden_states is None and len(args) > 0:
            hidden_states = args[0]
        if hidden_states is None:
            raise RuntimeError("Identity skipped layer could not find hidden_states.")

        # Defensive guard for older buggy wrappers that may have propagated a
        # nested tuple. The next real layer must receive a Tensor.
        if isinstance(hidden_states, (tuple, list)):
            hidden_states = hidden_states[0]

        output_attentions = bool(kwargs.get("output_attentions", False))
        use_cache = bool(kwargs.get("use_cache", False))
        past_key_value = kwargs.get("past_key_value", None)

        # Infer decoder path from explicit flag or decoder-specific kwargs.
        is_decoder = self.is_decoder or use_cache or ("encoder_hidden_states" in kwargs) or ("cross_attn_layer_head_mask" in kwargs)

        outputs = (hidden_states,)
        if output_attentions:
            outputs = outputs + ((None, None) if is_decoder else (None,))
        if is_decoder and use_cache:
            outputs = outputs + (past_key_value,)
        return outputs


def _is_decoder_stack(layer_stack: nn.Module) -> bool:
    """Best-effort test for whether a HuggingFace layer stack is a decoder."""
    for name, module in layer_stack.named_modules():
        lname = name.lower()
        if "encoder_attn" in lname or "cross_attn" in lname or "crossattention" in lname:
            return True
    return "decoder" in layer_stack.__class__.__name__.lower()


def _resolve_attr_path(obj, path: str):
    cur = obj
    for attr in path.split("."):
        cur = getattr(cur, attr, None)
        if cur is None:
            return None
    return cur


def _find_encoder(model: nn.Module) -> Optional[nn.Module]:
    candidates = [
        "model.model.encoder",
        "base_model.model.model.encoder",
        "model.encoder",
        "encoder",
    ]
    for path in candidates:
        obj = _resolve_attr_path(model, path)
        if obj is not None and hasattr(obj, "layers"):
            return obj
    # Last-resort heuristic: prefer modules whose name contains encoder.
    for name, module in model.named_modules():
        if "encoder" in name.lower() and hasattr(module, "layers"):
            try:
                if len(list(getattr(module, "layers"))) >= 4:
                    return module
            except Exception:
                pass
    return None


def _find_decoder(model: nn.Module) -> Optional[nn.Module]:
    candidates = [
        "model.model.decoder",
        "base_model.model.model.decoder",
        "model.decoder",
        "decoder",
    ]
    for path in candidates:
        obj = _resolve_attr_path(model, path)
        if obj is not None and hasattr(obj, "layers"):
            return obj
    # Last-resort heuristic: prefer modules whose name contains decoder.
    for name, module in model.named_modules():
        if "decoder" in name.lower() and hasattr(module, "layers"):
            try:
                if len(list(getattr(module, "layers"))) >= 4:
                    return module
            except Exception:
                pass
    return None


@contextmanager
def morphdrop_context(layer_stack: nn.Module, skip_layers: Sequence[int]) -> Iterator[None]:
    """Temporarily replace selected layers with a cheap identity module.

    The replacement is done at the ``ModuleList`` level rather than by assigning
    ``layer.forward``. This is important for correctness with recent
    HuggingFace/Transformers versions and seq2seq decoder stacks: patching only
    ``forward`` can be bypassed by wrapper ``__call__`` logic, which makes logs
    show ``decoder_skip=[...]`` while the model still executes all decoder
    layers. Replacing ``layers[i]`` guarantees that the selected layer is really
    skipped during the context and then restored exactly afterward.
    """
    if layer_stack is None or not hasattr(layer_stack, "layers"):
        yield
        return

    layers = layer_stack.layers
    n = len(layers)
    idxs = sorted({int(i) for i in skip_layers if 0 <= int(i) < n})
    if not idxs:
        yield
        return

    is_decoder = _is_decoder_stack(layer_stack)
    saved = {i: layers[i] for i in idxs}
    try:
        for i in idxs:
            layers[i] = _IdentityLayer(is_decoder=is_decoder)
        yield
    finally:
        for i, layer in saved.items():
            layers[i] = layer


@contextmanager
def nested_morphdrop_context(
    encoder: Optional[nn.Module],
    encoder_skip: Sequence[int],
    decoder: Optional[nn.Module] = None,
    decoder_skip: Optional[Sequence[int]] = None,
) -> Iterator[None]:
    """Patch encoder and optionally decoder layer stacks in one context."""
    with morphdrop_context(encoder, encoder_skip):
        with morphdrop_context(decoder, decoder_skip or []):
            yield


def _prune_layer_stack_inplace(layer_stack: Optional[nn.Module], skip_layers: Sequence[int]) -> dict:
    """Physically remove selected layers from a HuggingFace ``ModuleList``.

    Unlike temporary identity replacement, this removes the pruned parameters
    from the model graph. It therefore removes Python-loop overhead, prevents
    optimizer construction over dead parameters, and allows their GPU storage
    to be released. This operation is irreversible for the current model
    instance and should be used for static, single-policy inference/training.
    """
    if layer_stack is None or not hasattr(layer_stack, "layers"):
        return {"original_layers": 0, "active_layers": 0, "skip_layers": []}
    layers = layer_stack.layers
    n = len(layers)
    skip = sorted({int(i) for i in skip_layers if 0 <= int(i) < n})
    if not skip:
        return {"original_layers": n, "active_layers": n, "skip_layers": []}
    keep = [i for i in range(n) if i not in set(skip)]
    if not keep:
        raise ValueError("Static pruning refused to remove every layer in a stack.")
    # Rebuild the ModuleList so removed modules are no longer referenced by model.
    layer_stack.layers = nn.ModuleList([layers[i] for i in keep])
    return {"original_layers": n, "active_layers": len(keep), "skip_layers": skip}

@dataclass
class MorphDropRuntimeConfig:
    enabled: bool = True
    mask_path: str = ""
    # heuristic | mask_json | uniform_fixed | uniform_random | global_rc | premium_calibrated | angular_block | deepest_block
    mode: str = "heuristic"
    low: float = 1.5
    mid: float = 2.0
    high: float = 2.5
    keep_frac_low: float = 0.58
    keep_frac_mid: float = 0.67
    keep_frac_high: float = 0.83
    keep_frac_vhigh: float = 1.0
    protect_first_n: int = 2
    protect_last_n: int = 1
    candidate_start_frac: float = 0.50
    candidate_end_exclusive_from_last: int = 1
    monotone_depth: bool = True
    uniform_drop_prob: float = 0.20
    uniform_keep_frac: float = 0.80
    uniform_seed: int = 42

    # Uniform-FixedDrop baseline parameters (Sajjad et al., 2020/2023).
    # These are intentionally separate from MORPH-DROP and Uniform-RandomDrop
    # parameters so the fixed-depth baseline has its own independently controlled
    # pruning budget.  Backward compatibility: if uniform_fixed_keep_frac is
    # None and uniform_fixed_drop_layers is None, the implementation falls back
    # to uniform_keep_frac.
    uniform_fixed_keep_frac: Optional[float] = None
    uniform_fixed_drop_layers: Optional[int] = None
    uniform_fixed_strategy: str = "top"  # top | bottom | middle | alternate
    uniform_fixed_protect_first_n: int = 0
    uniform_fixed_protect_last_n: int = 0
    uniform_fixed_candidate_start_frac: float = 0.0

    # Gromov et al. (ICLR 2025) block-pruning baseline parameters.
    # angular_block implements the paper's similarity-informed baseline:
    #   choose n layers, compute d(x_l, x_{l+n}), prune the contiguous block
    #   with minimum angular distance.  The distances are computed offline by
    #   scripts/calibrate_angular_blockdrop.py and stored in a JSON mask.
    # deepest_block implements the paper's simple baseline: remove the deepest
    # contiguous block while protecting the final layer by default.
    angular_block_mask_path: str = ""
    angular_block_keep_frac: Optional[float] = None
    angular_block_drop_layers: Optional[int] = None
    angular_block_protect_first_n: int = 0
    angular_block_protect_last_n: int = 1
    angular_block_candidate_start_frac: float = 0.0
    angular_block_fallback: str = "deepest"  # deepest | error

    # Proposed premium-calibrated mode.
    premium_default: float = 1.0
    nearest_language_fallback: bool = True
    # Layer-drop ablation scope. Valid values:
    #   encoder : drop encoder layers only (default; backward-compatible)
    #   decoder : drop decoder layers only
    #   both    : drop encoder and decoder layers
    # Backward compatibility: if apply_to_decoder=True and drop_scope is not
    # explicitly set, build_morphdrop() maps it to drop_scope="both".
    drop_scope: str = "encoder"
    apply_to_decoder: bool = False
    decoder_protect_first_n: Optional[int] = None
    decoder_protect_last_n: Optional[int] = None
    decoder_candidate_start_frac: Optional[float] = None


def _protected_indices(n_layers: int, first_n: int, last_n: int) -> set[int]:
    prot = set(range(max(0, min(first_n, n_layers))))
    if last_n > 0:
        prot.update(range(max(0, n_layers - last_n), n_layers))
    return prot


def _candidate_indices(n_layers: int, cfg: MorphDropRuntimeConfig) -> List[int]:
    prot = _protected_indices(n_layers, cfg.protect_first_n, cfg.protect_last_n)
    start = max(0, int(math.floor(n_layers * cfg.candidate_start_frac)))
    end = max(start, n_layers - max(0, cfg.candidate_end_exclusive_from_last))
    return [i for i in range(start, end) if i not in prot]



def _decoder_cfg_from_encoder_cfg(cfg: MorphDropRuntimeConfig) -> MorphDropRuntimeConfig:
    """Create a decoder candidate-set config, defaulting to encoder settings."""
    d = MorphDropRuntimeConfig(**cfg.__dict__)
    d.protect_first_n = cfg.protect_first_n if cfg.decoder_protect_first_n is None else int(cfg.decoder_protect_first_n)
    d.protect_last_n = cfg.protect_last_n if cfg.decoder_protect_last_n is None else int(cfg.decoder_protect_last_n)
    d.candidate_start_frac = cfg.candidate_start_frac if cfg.decoder_candidate_start_frac is None else float(cfg.decoder_candidate_start_frac)
    return d


def _project_skip_to_decoder(
    encoder_skip: Sequence[int],
    n_encoder_layers: int,
    n_decoder_layers: int,
    decoder_cfg: MorphDropRuntimeConfig,
) -> List[int]:
    """Map an encoder skip mask to decoder layer indices.

    When encoder/decoder depths match, reuse the exact same indices. Otherwise,
    preserve the same number of dropped layers and choose decoder candidate layers
    from late to early as a safe deterministic projection.
    """
    if n_decoder_layers <= 0:
        return []
    enc = sorted({int(i) for i in encoder_skip if 0 <= int(i) < n_encoder_layers})
    if not enc:
        return []
    if n_encoder_layers == n_decoder_layers:
        return [i for i in enc if 0 <= i < n_decoder_layers]
    candidates = _candidate_indices(n_decoder_layers, decoder_cfg)
    n_skip = min(len(candidates), len(enc))
    return sorted(sorted(candidates, reverse=True)[:n_skip])



def _keep_count(n_layers: int, frac: float, cfg: MorphDropRuntimeConfig) -> int:
    n_prot = len(_protected_indices(n_layers, cfg.protect_first_n, cfg.protect_last_n))
    k = int(math.ceil(n_layers * frac))
    return max(n_prot, min(n_layers, k))


def _fixed_keep_count(n_layers: int, frac: float, cfg: MorphDropRuntimeConfig) -> int:
    """Integer keep count for deterministic layer-dropping baselines.

    This is intentionally different from _keep_count(), which uses ceil() for
    the legacy heuristic masks.  For deterministic fixed-depth pruning, using
    ceil(n_layers * keep_frac) can accidentally keep the full model for common
    budgets such as 0.9167 on a 12-layer model:
        ceil(12 * 0.9167) = ceil(11.0004) = 12.
    Sajjad et al.-style fixed layer dropping uses an integer pruned depth, so
    we round the requested kept depth to the nearest integer and then respect
    protected layers.  This makes:
        keep_frac=0.9167, L=12 -> keep 11, drop 1
        keep_frac=0.8333, L=12 -> keep 10, drop 2
        keep_frac=0.7917, L=12 -> keep 10, drop 2
    """
    n_prot = len(_protected_indices(n_layers, cfg.protect_first_n, cfg.protect_last_n))
    frac = float(np.clip(frac, 0.0, 1.0))
    k = int(round(n_layers * frac))
    return max(n_prot, min(n_layers, k))


def _fixed_drop_count(n_layers: int, frac: float, cfg: MorphDropRuntimeConfig) -> int:
    """Number of layers to drop for deterministic fixed-depth pruning."""
    keep = _fixed_keep_count(n_layers, frac, cfg)
    return max(0, n_layers - keep)


def build_heuristic_masks(n_layers: int, cfg: MorphDropRuntimeConfig) -> Dict[str, List[int]]:
    candidates = _candidate_indices(n_layers, cfg)
    skip_order = sorted(candidates, reverse=True)
    fracs = {"low": cfg.keep_frac_low, "mid": cfg.keep_frac_mid,
             "high": cfg.keep_frac_high, "vhigh": cfg.keep_frac_vhigh}
    masks: Dict[str, List[int]] = {}
    for band in BAND_ORDER:
        keep = _keep_count(n_layers, fracs[band], cfg)
        n_skip = max(0, min(len(candidates), n_layers - keep))
        masks[band] = sorted(skip_order[:n_skip])
    return masks


def _uniform_fixed_cfg(cfg: MorphDropRuntimeConfig) -> MorphDropRuntimeConfig:
    """Create the independent config used only by uniform_fixed_drop.

    Sajjad et al. evaluate fixed layer-dropping strategies such as dropping
    top, bottom, middle, or alternate layers from a pretrained Transformer.  The
    baseline should therefore be controlled by its own pruning parameters rather
    than by MORPH-DROP or Uniform-RandomDrop knobs.  We still retain backward
    compatibility by falling back to cfg.uniform_keep_frac only when no
    uniform_fixed_* budget is supplied.
    """
    d = MorphDropRuntimeConfig(**cfg.__dict__)
    d.protect_first_n = int(cfg.uniform_fixed_protect_first_n)
    d.protect_last_n = int(cfg.uniform_fixed_protect_last_n)
    d.candidate_start_frac = float(cfg.uniform_fixed_candidate_start_frac)
    # The original fixed layer-dropping analyses operate on explicit layer
    # positions, including the top/final layers.  The general MORPH-DROP
    # candidate helper excludes the last layer by default for safety, so override
    # that here unless the user protects last layers explicitly.
    d.candidate_end_exclusive_from_last = 0
    return d


def _uniform_fixed_drop_count(n_layers: int, cfg: MorphDropRuntimeConfig) -> int:
    """Return the deterministic fixed-depth pruning budget.

    Priority:
      1. --uniform_fixed_drop_layers, if provided;
      2. --uniform_fixed_keep_frac, if provided;
      3. backward-compatible fallback to --morphdrop_uniform_keep_frac.

    The count is computed in layer units, not probabilities.  This matches the
    layer-dropping setup of Sajjad et al., where one chooses a fixed number of
    layers to remove and then studies which positions are safest to drop.
    """
    ucfg = _uniform_fixed_cfg(cfg)
    candidates = _candidate_indices(n_layers, ucfg)
    if not candidates:
        return 0

    if cfg.uniform_fixed_drop_layers is not None:
        n_skip = int(cfg.uniform_fixed_drop_layers)
    else:
        frac = cfg.uniform_fixed_keep_frac
        if frac is None:
            frac = cfg.uniform_keep_frac
        frac = float(np.clip(float(frac), 0.0, 1.0))
        keep = int(round(n_layers * frac))
        # Protected layers are never dropped, so at least they must remain.
        n_prot = len(_protected_indices(n_layers, ucfg.protect_first_n, ucfg.protect_last_n))
        keep = max(n_prot, min(n_layers, keep))
        n_skip = n_layers - keep

    return max(0, min(len(candidates), n_skip))


def _uniform_fixed_order(candidates: Sequence[int], n_layers: int, strategy: str) -> List[int]:
    """Rank candidate layers for Sajjad-style fixed layer dropping.

    Strategies correspond to the paper's position-based layer dropping
    analyses: top, bottom, middle, and alternate.  Returned order is the order in
    which layers should be removed.
    """
    cand = sorted({int(i) for i in candidates if 0 <= int(i) < n_layers})
    st = str(strategy or "top").lower().strip()
    if st in {"top", "upper", "last"}:
        return sorted(cand, reverse=True)
    if st in {"bottom", "lower", "first"}:
        return sorted(cand)
    if st in {"middle", "center", "centre"}:
        center = (n_layers - 1) / 2.0
        return sorted(cand, key=lambda i: (abs(i - center), -i))
    if st in {"alternate", "alternating", "every_other"}:
        # Drop alternating layers from the top down; this preserves broad depth
        # coverage while matching a fixed pruning count.
        top_down = sorted(cand, reverse=True)
        evens = top_down[::2]
        odds = top_down[1::2]
        return evens + odds
    raise ValueError(
        f"Unknown uniform_fixed_strategy={strategy!r}. "
        "Use one of: top, bottom, middle, alternate."
    )


def build_uniform_fixed_masks(n_layers: int, cfg: MorphDropRuntimeConfig) -> Dict[str, List[int]]:
    """Deterministic fixed-depth layer dropping baseline.

    This implements the position-based layer-dropping baseline studied by
    Sajjad et al. (2020/2023), with independent parameters:

      --uniform_fixed_keep_frac     fraction of layers to keep;
      --uniform_fixed_drop_layers   exact number of layers to remove;
      --uniform_fixed_strategy      top/bottom/middle/alternate;
      --uniform_fixed_protect_*     optional safety protections.

    Unlike MORPH-DROP, this baseline does not use language, fragmentation,
    premium, RC, AE, or any batch-specific signal.  The same deterministic mask
    is used for every fragmentation band.
    """
    ucfg = _uniform_fixed_cfg(cfg)
    candidates = _candidate_indices(n_layers, ucfg)
    order = _uniform_fixed_order(candidates, n_layers, cfg.uniform_fixed_strategy)
    n_skip = _uniform_fixed_drop_count(n_layers, cfg)
    mask = sorted(order[:n_skip])
    return {b: mask[:] for b in BAND_ORDER}




def _angular_cfg(cfg: MorphDropRuntimeConfig) -> MorphDropRuntimeConfig:
    """Config used by Gromov-style block pruning baselines.

    This deliberately has its own protection/candidate controls so the ICLR
    2025 baseline is independent from MORPH-DROP, uniform-random, and
    uniform-fixed settings.
    """
    d = MorphDropRuntimeConfig(**cfg.__dict__)
    d.protect_first_n = int(cfg.angular_block_protect_first_n)
    d.protect_last_n = int(cfg.angular_block_protect_last_n)
    d.candidate_start_frac = float(cfg.angular_block_candidate_start_frac)
    d.candidate_end_exclusive_from_last = 0
    return d


def _angular_drop_count(n_layers: int, cfg: MorphDropRuntimeConfig) -> int:
    """Number of layers to prune for angular/deepest block baselines."""
    acfg = _angular_cfg(cfg)
    candidates = _candidate_indices(n_layers, acfg)
    if not candidates:
        return 0

    if cfg.angular_block_drop_layers is not None:
        n_skip = int(cfg.angular_block_drop_layers)
    else:
        frac = cfg.angular_block_keep_frac
        if frac is None:
            # Backward-compatible fallback: match the global layer budget unless
            # the user provides the independent angular-block budget.
            frac = cfg.uniform_keep_frac
        frac = float(np.clip(float(frac), 0.0, 1.0))
        keep = int(round(n_layers * frac))
        n_prot = len(_protected_indices(n_layers, acfg.protect_first_n, acfg.protect_last_n))
        keep = max(n_prot, min(n_layers, keep))
        n_skip = n_layers - keep
    return max(0, min(len(candidates), n_skip))


def _valid_contiguous_blocks(n_layers: int, n_skip: int, cfg: MorphDropRuntimeConfig) -> List[List[int]]:
    """All legal contiguous blocks of length n_skip for block pruning."""
    if n_skip <= 0:
        return []
    acfg = _angular_cfg(cfg)
    protected = _protected_indices(n_layers, acfg.protect_first_n, acfg.protect_last_n)
    earliest = max(0, int(math.floor(n_layers * acfg.candidate_start_frac)), acfg.protect_first_n)
    latest_start = n_layers - n_skip
    blocks: List[List[int]] = []
    for start in range(earliest, latest_start + 1):
        block = list(range(start, start + n_skip))
        if any(i in protected for i in block):
            continue
        if any(i < 0 or i >= n_layers for i in block):
            continue
        blocks.append(block)
    return blocks


def _deepest_block_mask(n_layers: int, cfg: MorphDropRuntimeConfig) -> List[int]:
    """Paper's simple baseline: remove deepest contiguous block, protect final layer by default.

    Gromov et al. also study a simpler heuristic that drops the deepest layers
    while excluding the final layer before the head.  This function implements
    that baseline for whichever stack is being ablated.
    """
    n_skip = _angular_drop_count(n_layers, cfg)
    blocks = _valid_contiguous_blocks(n_layers, n_skip, cfg)
    if not blocks:
        return []
    return sorted(blocks[-1])


def _coerce_mask_indices(vals: Sequence[int], n_layers: int) -> List[int]:
    vs = [int(v) for v in vals]
    if vs and min(vs) >= 1 and max(vs) <= n_layers:
        vs = [v - 1 for v in vs]
    return sorted({v for v in vs if 0 <= v < n_layers})


def _mask_from_block_payload(data: Mapping, n_layers: int, stack: str) -> Optional[List[int]]:
    """Read stack-specific angular/deepest block mask from JSON payload."""
    stack = str(stack).lower()
    candidates = []

    # Preferred schema produced by calibrate_angular_blockdrop.py
    for top_key in ("masks", "skip_layers", "block_masks"):
        raw = data.get(top_key)
        if isinstance(raw, Mapping):
            for key in (stack, f"{stack}_skip_layers", f"{stack}_mask"):
                if key in raw:
                    candidates.append(raw[key])
            # Generic single-stack fallback
            for key in ("layers", "skip", "mask"):
                if key in raw:
                    candidates.append(raw[key])

    # Flat schema fallback
    for key in (stack, f"{stack}_skip_layers", f"{stack}_mask", "layers", "skip_layers", "mask"):
        if key in data and not isinstance(data[key], Mapping):
            candidates.append(data[key])

    for vals in candidates:
        if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
            mask = _coerce_mask_indices(vals, n_layers)
            if mask:
                return mask
    return None


def build_deepest_block_mask(n_layers: int, cfg: MorphDropRuntimeConfig) -> List[int]:
    return _deepest_block_mask(n_layers, cfg)


def build_angular_block_mask(
    n_layers: int,
    cfg: MorphDropRuntimeConfig,
    stack: str = "encoder",
) -> List[int]:
    """Load the similarity-informed block-pruning mask for one layer stack.

    If no valid JSON mask is available, either fall back to deepest_block or
    raise, depending on angular_block_fallback.
    """
    mask_path = cfg.angular_block_mask_path or cfg.mask_path
    if mask_path:
        p = Path(mask_path)
        if p.exists() and p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            mask = _mask_from_block_payload(data, n_layers, stack=stack)
            if mask is not None:
                return mask
            if str(cfg.angular_block_fallback).lower() == "error":
                raise ValueError(f"No {stack} angular-block mask found in {mask_path}")

    if str(cfg.angular_block_fallback).lower() == "error":
        raise ValueError(
            "angular_block mode requires a valid --angular_block_mask_path "
            "or --morphdrop_mask_path produced by calibrate_angular_blockdrop.py"
        )
    return build_deepest_block_mask(n_layers, cfg)


def build_angular_block_masks(n_layers: int, cfg: MorphDropRuntimeConfig, stack: str = "encoder") -> Dict[str, List[int]]:
    mask = build_angular_block_mask(n_layers, cfg, stack=stack)
    return {b: mask[:] for b in BAND_ORDER}



def _parse_layer_columns(row: Mapping[str, str]) -> List[int]:
    cols: List[int] = []
    for k in row.keys():
        if k.startswith("layer_"):
            try:
                cols.append(int(k.split("_")[-1]))
            except Exception:
                pass
    return sorted(cols)


def build_global_rc_masks_from_layer_curves(layer_curves_tsv: str, n_layers: int, cfg: MorphDropRuntimeConfig) -> Dict[str, List[int]]:
    rows = []
    with open(layer_curves_tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            if r.get("metric") == "rc" and r.get("summary") in {"med", "mean"}:
                rows.append(r)
    if not rows:
        raise ValueError(f"No RC rows found in {layer_curves_tsv}")
    layer_cols = _parse_layer_columns(rows[0])[:n_layers]
    curves = []
    for r in rows:
        vals = np.array([float(r.get(f"layer_{i}", "nan")) for i in layer_cols], dtype=float)
        if len(vals) == n_layers and np.all(np.isfinite(vals)):
            curves.append(vals)
    if not curves:
        raise ValueError(f"No finite RC curves found in {layer_curves_tsv}")
    global_rc = np.mean(curves, axis=0)
    candidates = _candidate_indices(n_layers, cfg)
    # Use the same deterministic budget conversion as uniform_fixed, so global
    # RC and fixed-drop baselines are budget-matched for values such as 0.9167.
    n_skip = min(len(candidates), _fixed_drop_count(n_layers, cfg.uniform_keep_frac, cfg))
    ranked = sorted(candidates, key=lambda i: (global_rc[i], -i))
    mask = sorted(ranked[:n_skip])
    return {b: mask[:] for b in BAND_ORDER}


def _load_json_masks(mask_path: str, n_layers: int) -> Dict[str, List[int]]:
    with open(mask_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw = data.get("skip_layers", data.get("masks", data))
    masks: Dict[str, List[int]] = {}
    for band in BAND_ORDER:
        vals = raw.get(band, raw.get(BAND_LABELS[band], []))
        vals = [int(v) for v in vals]
        if vals and min(vals) >= 1 and max(vals) <= n_layers:
            vals = [v - 1 for v in vals]
        masks[band] = sorted({v for v in vals if 0 <= v < n_layers})
    return masks


def _load_premium_payload(mask_path: str, n_layers: int):
    with open(mask_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    raw_masks = data.get("language_masks", data.get("skip_layers_by_language", {}))
    language_masks: Dict[str, List[int]] = {}
    for lang, vals in raw_masks.items():
        vs = [int(v) for v in vals]
        if vs and min(vs) >= 1 and max(vs) <= n_layers:
            vs = [v - 1 for v in vs]
        language_masks[str(lang)] = sorted({v for v in vs if 0 <= v < n_layers})
    stats = data.get("language_stats", {})
    premiums = {str(k): float(v.get("premium_corpus", v.get("premium", 1.0)))
                for k, v in stats.items() if isinstance(v, dict)}
    burdens = {str(k): float(v.get("effective_frag_rate", v.get("burden", np.nan)))
               for k, v in stats.items() if isinstance(v, dict)}
    return language_masks, premiums, burdens, data


def load_masks(mask_path: str, n_layers: int, cfg: MorphDropRuntimeConfig) -> Dict[str, List[int]]:
    mode = (cfg.mode or "heuristic").lower()
    if mode == "uniform_fixed":
        return build_uniform_fixed_masks(n_layers, cfg)
    if mode == "uniform_random":
        return {b: [] for b in BAND_ORDER}
    if mode == "global_rc":
        if mask_path and str(mask_path).endswith(".tsv"):
            return build_global_rc_masks_from_layer_curves(mask_path, n_layers, cfg)
        if mask_path:
            return _load_json_masks(mask_path, n_layers)
        return build_uniform_fixed_masks(n_layers, cfg)
    if mode == "premium_calibrated":
        return {b: [] for b in BAND_ORDER}
    if mode in {"angular_block", "similarity_block", "gromov_block", "deepest_block", "simple_deepest_block"}:
        # Angular/deepest block masks are stack-specific and are built in
        # MorphDropManager.__init__ after drop_scope is known. Building an
        # encoder mask here breaks decoder-only experiments with decoder-only
        # angular mask JSON files.
        return {b: [] for b in BAND_ORDER}
    if mode == "heuristic" or not mask_path:
        return build_heuristic_masks(n_layers, cfg)
    return _load_json_masks(mask_path, n_layers)


class MorphDropManager:
    """Stateful manager used by training/evaluation loops."""

    def __init__(self, model: nn.Module, cfg: MorphDropRuntimeConfig):
        self.encoder = _find_encoder(model)
        if self.encoder is None:
            raise RuntimeError("MORPH-DROP: could not locate encoder.layers in model")
        self.decoder = _find_decoder(model)
        self.cfg = cfg
        self.n_layers = len(self.encoder.layers)
        self.n_encoder_layers = self.n_layers
        self.n_decoder_layers = len(self.decoder.layers) if self.decoder is not None else 0
        self.decoder_cfg = _decoder_cfg_from_encoder_cfg(cfg)
        raw_scope = str(getattr(cfg, "drop_scope", "encoder") or "encoder").lower().strip()
        if raw_scope not in {"encoder", "decoder", "both"}:
            raise ValueError(f"Invalid MORPH-DROP drop_scope={raw_scope!r}; use encoder, decoder, or both")
        # Backward compatibility with the older boolean flag.
        if raw_scope == "encoder" and bool(getattr(cfg, "apply_to_decoder", False)):
            raw_scope = "both"
        self.drop_scope = raw_scope
        self.drop_encoder = self.drop_scope in {"encoder", "both"}
        self.drop_decoder = self.drop_scope in {"decoder", "both"}
        self.masks = load_masks(cfg.mask_path, self.n_layers, cfg)
        self.language_masks: Dict[str, List[int]] = {}
        self.language_premiums: Dict[str, float] = {}
        self.language_burdens: Dict[str, float] = {}
        self.payload = {}
        self.angular_encoder_mask: List[int] = []
        self.angular_decoder_mask: List[int] = []

        mode_lower = (cfg.mode or "").lower()
        if mode_lower in {"angular_block", "similarity_block", "gromov_block"}:
            # ICLR/Gromov angular-block pruning is stack-specific.
            # For decoder-only evaluation, do NOT build or require an encoder
            # angular mask. This allows a decoder-only calibration JSON such as
            # angular_block_bjn_decoder2.json to be used directly.
            if self.drop_encoder:
                self.angular_encoder_mask = build_angular_block_mask(
                    self.n_encoder_layers,
                    self.cfg,
                    stack="encoder",
                )
            if self.drop_decoder and self.decoder is not None:
                self.angular_decoder_mask = build_angular_block_mask(
                    self.n_decoder_layers,
                    self.decoder_cfg,
                    stack="decoder",
                )
        elif mode_lower in {"deepest_block", "simple_deepest_block"}:
            # Simple deepest-block heuristic from the same paper. Also stack-specific.
            if self.drop_encoder:
                self.angular_encoder_mask = build_deepest_block_mask(
                    self.n_encoder_layers,
                    self.cfg,
                )
            if self.drop_decoder and self.decoder is not None:
                self.angular_decoder_mask = build_deepest_block_mask(
                    self.n_decoder_layers,
                    self.decoder_cfg,
                )
        if (cfg.mode or "").lower() == "premium_calibrated":
            if not cfg.mask_path:
                raise ValueError("premium_calibrated mode requires --morphdrop_mask_path from calibrate_premium_morphdrop.py")
            self.language_masks, self.language_premiums, self.language_burdens, self.payload = _load_premium_payload(cfg.mask_path, self.n_layers)
            if not self.language_masks:
                raise ValueError(f"No language masks found in premium-calibrated file: {cfg.mask_path}")
        self._rng = np.random.default_rng(int(cfg.uniform_seed))
        self._frag_rates: List[float] = []
        self._effective_frags: List[float] = []
        self._langs: List[str] = []
        self._bands: List[str] = []
        self._skipped: List[int] = []
        self._decoder_skipped: List[int] = []
        self._calls = 0
        self._static_materialized = False
        self._static_encoder_skip: List[int] = []
        self._static_decoder_skip: List[int] = []
        self._static_original_encoder_layers = self.n_encoder_layers
        self._static_original_decoder_layers = self.n_decoder_layers
        print("  [MORPH-DROP / LayerDropBaseline] ON  "
              f"mode={cfg.mode}  layers={self.n_layers}  "
              f"thresholds=({cfg.low},{cfg.mid},{cfg.high})  "
              f"drop_prob={cfg.uniform_drop_prob}  keep_frac={cfg.uniform_keep_frac}  "
              f"fixed_keep={cfg.uniform_fixed_keep_frac if cfg.uniform_fixed_keep_frac is not None else 'fallback'}  "
              f"fixed_drop_layers={cfg.uniform_fixed_drop_layers if cfg.uniform_fixed_drop_layers is not None else 'auto'}  "
              f"fixed_strategy={cfg.uniform_fixed_strategy}  "
              f"angular_drop_layers={cfg.angular_block_drop_layers if cfg.angular_block_drop_layers is not None else 'auto'}  "
              f"angular_keep={cfg.angular_block_keep_frac if cfg.angular_block_keep_frac is not None else 'fallback'}  "
              f"drop_scope={self.drop_scope}  "
              f"encoder_enabled={self.drop_encoder}  "
              f"decoder_enabled={self.drop_decoder}  "
              f"decoder_layers={self.n_decoder_layers}  "
              f"mask_path={cfg.mask_path or 'heuristic'}")
        mode_lower = (cfg.mode or "").lower()
        if mode_lower == "premium_calibrated":
            print(f"    premium languages={len(self.language_masks)}  protected=first{cfg.protect_first_n}+last{cfg.protect_last_n}")
            for lang in sorted(self.language_masks)[:12]:
                skip = [i + 1 for i in self.language_masks[lang]]
                prem = self.language_premiums.get(lang, cfg.premium_default)
                burd = self.language_burdens.get(lang, float('nan'))
                print(f"    lang={lang:<12} premium={prem:.3f} burden={burd:.3f} skip={skip} keep={self.n_layers-len(skip)}/{self.n_layers}")
            if len(self.language_masks) > 12:
                print(f"    ... {len(self.language_masks)-12} more language masks")
        elif mode_lower in {"angular_block", "similarity_block", "gromov_block", "deepest_block", "simple_deepest_block"}:
            enc = [i + 1 for i in self.angular_encoder_mask]
            dec = [i + 1 for i in self.angular_decoder_mask]
            print(f"    block encoder_skip={enc} keep={self.n_encoder_layers-len(enc)}/{self.n_encoder_layers}")
            if self.n_decoder_layers > 0:
                print(f"    block decoder_skip={dec} keep={self.n_decoder_layers-len(dec)}/{self.n_decoder_layers}")
        else:
            for b in BAND_ORDER:
                one_indexed = [i + 1 for i in self.masks.get(b, [])]
                print(f"    band={b:<5} skip={one_indexed} keep={self.n_layers-len(one_indexed)}/{self.n_layers}")

    def _nearest_language(self, effective_frag: float) -> Optional[str]:
        finite = [(lang, b) for lang, b in self.language_burdens.items() if np.isfinite(b)]
        if not finite:
            return None
        return min(finite, key=lambda kv: abs(kv[1] - effective_frag))[0]

    def _mask_for_language(self, lang: str, frag_rate: float) -> tuple[List[int], str, float]:
        premium = self.language_premiums.get(lang, self.cfg.premium_default)
        effective = float(frag_rate) * float(premium)
        if lang in self.language_masks:
            return self.language_masks[lang], lang, effective
        if self.cfg.nearest_language_fallback:
            nn_lang = self._nearest_language(effective)
            if nn_lang is not None:
                return self.language_masks.get(nn_lang, []), nn_lang, effective
        # Safe fallback: use legacy band masks based on effective fragmentation.
        b = frag_band(effective, self.cfg.low, self.cfg.mid, self.cfg.high)
        return self.masks.get(b, []), lang, effective

    def select_masks(self, frag_rate: float, src_langs: Optional[Sequence[str]] = None) -> tuple[List[int], List[int], str, float, str]:
        """Select encoder/decoder masks without mutating the model or statistics."""
        mode = (self.cfg.mode or "").lower()
        lang = dominant_lang(src_langs)
        effective = float(frag_rate)
        selected_key = "unknown"
        encoder_skip: List[int] = []
        decoder_skip: List[int] = []

        if mode == "uniform_fixed":
            selected_key = "uniform_fixed"
            if self.drop_encoder:
                encoder_skip = build_uniform_fixed_masks(self.n_encoder_layers, self.cfg).get("low", [])
            if self.drop_decoder and self.decoder is not None:
                decoder_skip = build_uniform_fixed_masks(self.n_decoder_layers, self.decoder_cfg).get("low", [])
        elif mode == "uniform_random":
            selected_key = "uniform_random"
            p = float(np.clip(self.cfg.uniform_drop_prob, 0.0, 1.0))
            if self.drop_encoder:
                encoder_skip = [i for i in _candidate_indices(self.n_encoder_layers, self.cfg) if self._rng.random() < p]
            if self.drop_decoder and self.decoder is not None:
                decoder_skip = [i for i in _candidate_indices(self.n_decoder_layers, self.decoder_cfg) if self._rng.random() < p]
        elif mode in {"angular_block", "similarity_block", "gromov_block", "deepest_block", "simple_deepest_block"}:
            selected_key = mode
            encoder_skip = list(self.angular_encoder_mask) if self.drop_encoder else []
            decoder_skip = list(self.angular_decoder_mask) if (self.drop_decoder and self.decoder is not None) else []
        elif mode == "premium_calibrated":
            skip, selected_key, effective = self._mask_for_language(lang, frag_rate)
            encoder_skip = list(skip) if self.drop_encoder else []
            if self.drop_decoder and self.decoder is not None:
                decoder_skip = _project_skip_to_decoder(skip, self.n_encoder_layers, self.n_decoder_layers, self.decoder_cfg)
        else:
            b = frag_band(frag_rate, self.cfg.low, self.cfg.mid, self.cfg.high)
            skip = self.masks.get(b, [])
            selected_key = b
            encoder_skip = list(skip) if self.drop_encoder else []
            if self.drop_decoder and self.decoder is not None:
                decoder_skip = _project_skip_to_decoder(skip, self.n_encoder_layers, self.n_decoder_layers, self.decoder_cfg)

        return sorted(set(encoder_skip)), sorted(set(decoder_skip)), selected_key, effective, lang
    
    
    '''
    def materialize_static(self, frag_rate: float, src_langs: Optional[Sequence[str]] = None) -> dict:
        """Permanently prune the selected stacks for a static policy run.

        This is the recommended execution path for zero-shot evaluation and for
        single-language fine-tuning. Temporary per-batch module replacement keeps
        all weights resident and pays context/module-swap overhead; physical
        pruning is required to realize memory savings and the cleanest latency gain.
        """
        if self._static_materialized:
            return self.static_report()
        enc_skip, dec_skip, key, effective, lang = self.select_masks(frag_rate, src_langs)
        enc_report = _prune_layer_stack_inplace(self.encoder, enc_skip) if self.drop_encoder else {"original_layers": self.n_encoder_layers, "active_layers": self.n_encoder_layers, "skip_layers": []}
        dec_report = _prune_layer_stack_inplace(self.decoder, dec_skip) if self.drop_decoder else {"original_layers": self.n_decoder_layers, "active_layers": self.n_decoder_layers, "skip_layers": []}
        self._static_materialized = True
        self._static_encoder_skip = list(enc_report["skip_layers"])
        self._static_decoder_skip = list(dec_report["skip_layers"])
        self._static_original_encoder_layers = int(enc_report["original_layers"])
        self._static_original_decoder_layers = int(dec_report["original_layers"])
        self._static_selected_key = str(key)
        self._static_effective_frag = float(effective)
        self._static_lang = str(lang)
        # Update active stack handles/counts while preserving original counts above.
        self.n_encoder_layers = int(enc_report["active_layers"])
        self.n_decoder_layers = int(dec_report["active_layers"])
        self.n_layers = self.n_encoder_layers
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"    [static-prune] encoder {enc_report['original_layers']}→{enc_report['active_layers']} skip={enc_skip}; "
              f"decoder {dec_report['original_layers']}→{dec_report['active_layers']} skip={dec_skip}")
        return self.static_report()
    '''
    def materialize_static(self, frag_rate: float, src_langs: Optional[Sequence[str]] = None,) -> dict:
        
        """Permanently prune the selected stacks for a static policy run.

        The reported pruning overhead measures only the physical layer-removal
        operation. Mask lookup/selection and fragmentation computation are excluded.
        """

        if self._static_materialized:
            return self.static_report()

        # ------------------------------------------------------------
        # 1. Select the mask BEFORE starting the pruning timer.
        #    This ensures mask retrieval is NOT counted as pruning overhead.
        # ------------------------------------------------------------
        enc_skip, dec_skip, key, effective, lang = self.select_masks(
            frag_rate, src_langs
        )

        # ------------------------------------------------------------
        # 2. Synchronize before timing.
        # ------------------------------------------------------------
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        prune_t0 = time.perf_counter()

        # ------------------------------------------------------------
        # 3. PHYSICAL LAYER REMOVAL ONLY.
        # ------------------------------------------------------------
        enc_report = (
            _prune_layer_stack_inplace(self.encoder, enc_skip)
            if self.drop_encoder
            else {
                "original_layers": self.n_encoder_layers,
                "active_layers": self.n_encoder_layers,
                "skip_layers": [],
            }
        )

        dec_report = (
            _prune_layer_stack_inplace(self.decoder, dec_skip)
            if self.drop_decoder
            else {
                "original_layers": self.n_decoder_layers,
                "active_layers": self.n_decoder_layers,
                "skip_layers": [],
            }
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        prune_time_sec = time.perf_counter() - prune_t0
        prune_time_min = prune_time_sec / 60.0

        # ------------------------------------------------------------
        # 4. Store static-pruning state.
        # ------------------------------------------------------------
        self._static_materialized = True
        self._static_encoder_skip = list(enc_report["skip_layers"])
        self._static_decoder_skip = list(dec_report["skip_layers"])

        self._static_original_encoder_layers = int(
            enc_report["original_layers"]
        )
        self._static_original_decoder_layers = int(
            dec_report["original_layers"]
        )

        self._static_selected_key = str(key)
        self._static_effective_frag = float(effective)
        self._static_lang = str(lang)

        # NEW: deployment pruning overhead
        self._static_pruning_time_sec = float(prune_time_sec)
        self._static_pruning_time_min = float(prune_time_min)

        # Update active layer counts.
        self.n_encoder_layers = int(enc_report["active_layers"])
        self.n_decoder_layers = int(dec_report["active_layers"])
        self.n_layers = self.n_encoder_layers

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(
            f"    [static-prune] "
            f"encoder {enc_report['original_layers']}→{enc_report['active_layers']} "
            f"skip={enc_skip}; "
            f"decoder {dec_report['original_layers']}→{dec_report['active_layers']} "
            f"skip={dec_skip}",
            flush=True,
        )

        print(
            f"    [deployment-overhead] physical layer pruning only: "
            f"{prune_time_sec:.6f} sec "
            f"({prune_time_min:.6f} min)",
            flush=True,
        )

        return self.static_report()


    '''
    def static_report(self) -> dict:
        return {
            "materialized": bool(self._static_materialized),
            "encoder_skip": list(self._static_encoder_skip),
            "decoder_skip": list(self._static_decoder_skip),
            "original_encoder_layers": int(self._static_original_encoder_layers),
            "active_encoder_layers": int(self.n_encoder_layers),
            "original_decoder_layers": int(self._static_original_decoder_layers),
            "active_decoder_layers": int(self.n_decoder_layers),
        }
    '''
    def static_report(self) -> dict:
        return {
            "materialized": bool(self._static_materialized),

            "encoder_skip": list(self._static_encoder_skip),
            "decoder_skip": list(self._static_decoder_skip),

            "original_encoder_layers": int(
                self._static_original_encoder_layers
            ),
            "active_encoder_layers": int(self.n_encoder_layers),

            "original_decoder_layers": int(
                self._static_original_decoder_layers
            ),
            "active_decoder_layers": int(self.n_decoder_layers),

            # Deployment overhead: PHYSICAL pruning only.
            "physical_pruning_time_sec": float(
                getattr(self, "_static_pruning_time_sec", 0.0)
            ),
            "physical_pruning_time_min": float(
                getattr(self, "_static_pruning_time_min", 0.0)
            ),
        }

    @contextmanager
    def adapt(self, frag_rate: float, src_langs: Optional[Sequence[str]] = None) -> Iterator[None]:
        if not self.cfg.enabled:
            yield
            return
        if self._static_materialized:
            # Model graph is already physically pruned; do not swap modules per batch.
            self._calls += 1
            yield
            return

        encoder_skip, decoder_skip, selected_key, effective, lang = self.select_masks(frag_rate, src_langs)

        self._calls += 1
        self._frag_rates.append(float(frag_rate))
        self._effective_frags.append(float(effective))
        self._langs.append(str(lang))
        self._bands.append(str(selected_key))
        self._skipped.append(len(encoder_skip))
        self._decoder_skipped.append(len(decoder_skip))

        with nested_morphdrop_context(self.encoder, encoder_skip, self.decoder, decoder_skip):
            yield

    def reset_stats(self) -> None:
        self._frag_rates.clear()
        self._effective_frags.clear()
        self._langs.clear()
        self._bands.clear()
        self._skipped.clear()
        self._decoder_skipped.clear()
        self._calls = 0
        # Reset stochastic policy RNG after warmup so timed evaluation uses the
        # same deterministic random-drop sequence across profiling runs.
        self._rng = np.random.default_rng(int(self.cfg.uniform_seed))

    def epoch_stats(self) -> Dict[str, float]:
        if self._static_materialized:
            enc_orig = max(1, self._static_original_encoder_layers)
            dec_orig = max(1, self._static_original_decoder_layers) if self._static_original_decoder_layers > 0 else 1
            enc_skip = len(self._static_encoder_skip)
            dec_skip = len(self._static_decoder_skip)
            return {
                "morphdrop_execution_mode": "static_pruned",
                "morphdrop_mean_skipped_layers": float(enc_skip),
                "morphdrop_mean_active_layers": float(self.n_encoder_layers),
                "morphdrop_mean_skipped_encoder_layers": float(enc_skip),
                "morphdrop_mean_active_encoder_layers": float(self.n_encoder_layers),
                "morphdrop_mean_skipped_decoder_layers": float(dec_skip),
                "morphdrop_mean_active_decoder_layers": float(self.n_decoder_layers),
                "morphdrop_encoder_flops_saved": float(enc_skip / enc_orig),
                "morphdrop_decoder_flops_saved": float(dec_skip / dec_orig) if self._static_original_decoder_layers > 0 else 0.0,
                "morphdrop_total_layer_flops_saved": float((enc_skip + dec_skip) / max(1, self._static_original_encoder_layers + self._static_original_decoder_layers)),
                "morphdrop_pct_batches_reduced": 100.0 if (enc_skip + dec_skip) > 0 else 0.0,
                "morphdrop_drop_scope": str(self.drop_scope),
                "morphdrop_drop_encoder": bool(self.drop_encoder),
                "morphdrop_drop_decoder": bool(self.drop_decoder),
                "morphdrop_n_encoder_layers": int(self._static_original_encoder_layers),
                "morphdrop_n_decoder_layers": int(self._static_original_decoder_layers),
                "morphdrop_static_encoder_skip": json.dumps(self._static_encoder_skip),
                "morphdrop_static_decoder_skip": json.dumps(self._static_decoder_skip),
            }
        if not self._frag_rates:
            return {}

        enc_skipped = np.asarray(self._skipped, dtype=float)
        enc_active = self.n_encoder_layers - enc_skipped

        dec_skipped = np.asarray(self._decoder_skipped, dtype=float) if self._decoder_skipped else np.zeros_like(enc_skipped)
        dec_active = self.n_decoder_layers - dec_skipped if self.n_decoder_layers > 0 else np.zeros_like(dec_skipped)

        band_counts = {f"morphdrop_batches_{b}": int(sum(x == b for x in self._bands)) for b in BAND_ORDER}

        top_langs = {}
        for lang in sorted(set(self._langs))[:20]:
            top_langs[f"morphdrop_lang_batches_{lang}"] = int(sum(x == lang for x in self._langs))

        enc_saved = float(np.mean(enc_skipped) / max(1, self.n_encoder_layers))
        dec_saved = float(np.mean(dec_skipped) / max(1, self.n_decoder_layers)) if self.n_decoder_layers > 0 else 0.0
        total_saved = float(np.mean(enc_skipped + dec_skipped) / max(1, self.n_encoder_layers + self.n_decoder_layers))

        return {
            "morphdrop_mean_frag_rate": round(float(np.mean(self._frag_rates)), 4),
            "morphdrop_mean_effective_frag": round(float(np.mean(self._effective_frags)), 4),

            # Backward-compatible encoder-only names.
            "morphdrop_mean_skipped_layers": round(float(np.mean(enc_skipped)), 3),
            "morphdrop_mean_active_layers": round(float(np.mean(enc_active)), 3),
            "morphdrop_encoder_flops_saved": round(enc_saved, 4),

            # Explicit encoder/decoder names.
            "morphdrop_mean_skipped_encoder_layers": round(float(np.mean(enc_skipped)), 3),
            "morphdrop_mean_active_encoder_layers": round(float(np.mean(enc_active)), 3),
            "morphdrop_mean_skipped_decoder_layers": round(float(np.mean(dec_skipped)), 3),
            "morphdrop_mean_active_decoder_layers": round(float(np.mean(dec_active)), 3) if self.n_decoder_layers > 0 else 0.0,
            "morphdrop_decoder_flops_saved": round(dec_saved, 4),
            "morphdrop_total_layer_flops_saved": round(total_saved, 4),

            "morphdrop_drop_scope": str(self.drop_scope),
            "morphdrop_drop_encoder": bool(self.drop_encoder),
            "morphdrop_drop_decoder": bool(self.drop_decoder),
            "morphdrop_apply_to_decoder": bool(self.drop_decoder),
            "morphdrop_n_encoder_layers": int(self.n_encoder_layers),
            "morphdrop_n_decoder_layers": int(self.n_decoder_layers),

            # Uniform-FixedDrop baseline metadata, useful for reporting exactly
            # which Sajjad-style fixed pruning policy was used.
            "uniform_fixed_keep_frac": (None if self.cfg.uniform_fixed_keep_frac is None else float(self.cfg.uniform_fixed_keep_frac)),
            "uniform_fixed_drop_layers": (None if self.cfg.uniform_fixed_drop_layers is None else int(self.cfg.uniform_fixed_drop_layers)),
            "uniform_fixed_strategy": str(self.cfg.uniform_fixed_strategy),
            "uniform_fixed_protect_first_n": int(self.cfg.uniform_fixed_protect_first_n),
            "uniform_fixed_protect_last_n": int(self.cfg.uniform_fixed_protect_last_n),
            "uniform_fixed_candidate_start_frac": float(self.cfg.uniform_fixed_candidate_start_frac),

            "morphdrop_pct_batches_reduced": round(100.0 * float(np.mean((enc_skipped + dec_skipped) > 0)), 2),
            **band_counts,
            **top_langs,
        }


def build_morphdrop(model: nn.Module, **kwargs) -> MorphDropManager:
    # Backward compatibility: older callers only passed apply_to_decoder=True.
    # New callers should pass drop_scope in {encoder, decoder, both}.
    if "drop_scope" not in kwargs and bool(kwargs.get("apply_to_decoder", False)):
        kwargs["drop_scope"] = "both"
    cfg = MorphDropRuntimeConfig(**kwargs)
    return MorphDropManager(model, cfg)


# ─────────────────────────────────────────────────────────────────────────────
# Legacy banded calibration utility used by scripts/calibrate_morphdrop.py
# ─────────────────────────────────────────────────────────────────────────────

def _ranknorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    ok = np.isfinite(v)
    out = np.zeros_like(v, dtype=float)
    if ok.sum() <= 1:
        return out
    order = np.argsort(v[ok])
    ranks = np.empty(ok.sum(), dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, ok.sum())
    out[ok] = ranks
    return out


def calibrate_masks_from_layer_curves(layer_curves_tsv: str, output_json: str,
                                      keep_frac_by_band: Optional[Mapping[str, float]] = None,
                                      alpha_rc: float = 0.5, beta_ae: float = 0.4, gamma_ci: float = 0.1,
                                      protect_first_n: int = 2, protect_last_n: int = 1,
                                      candidate_start_frac: float = 0.45) -> Dict:
    keep_frac_by_band = dict(keep_frac_by_band or {"low": 0.58, "mid": 0.67, "high": 0.83, "vhigh": 1.0})
    rows: List[Dict[str, str]] = []
    with open(layer_curves_tsv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows.extend(reader)
    if not rows:
        raise ValueError(f"No rows found in {layer_curves_tsv}")
    layer_cols = _parse_layer_columns(rows[0])
    n_layers = len(layer_cols)
    curves: Dict[str, Dict[str, List[np.ndarray]]] = {b: {"rc": [], "ae": [], "ci_importance": []} for b in BAND_ORDER}
    for r in rows:
        try:
            f = float(r.get("frag_rate", "nan"))
        except Exception:
            continue
        b = frag_band(f)
        metric = r.get("metric", "")
        summary = r.get("summary", "")
        if metric == "rc" and summary in {"med", "mean"}:
            key = "rc"
        elif metric == "ae" and summary in {"med", "mean"}:
            key = "ae"
        elif metric in {"ci_importance", "layer_effect_importance"}:
            key = "ci_importance"
        else:
            continue
        vals = np.array([float(r.get(f"layer_{i}", "nan")) for i in layer_cols], dtype=float)
        if np.all(np.isfinite(vals)):
            curves[b][key].append(vals)
    rt_cfg = MorphDropRuntimeConfig(keep_frac_low=keep_frac_by_band.get("low", 0.58),
                                    keep_frac_mid=keep_frac_by_band.get("mid", 0.67),
                                    keep_frac_high=keep_frac_by_band.get("high", 0.83),
                                    keep_frac_vhigh=keep_frac_by_band.get("vhigh", 1.0),
                                    protect_first_n=protect_first_n, protect_last_n=protect_last_n,
                                    candidate_start_frac=candidate_start_frac)
    candidates = _candidate_indices(n_layers, rt_cfg)
    masks: Dict[str, List[int]] = {}
    importance_out: Dict[str, List[float]] = {}
    for b in BAND_ORDER:
        rc = np.mean(curves[b]["rc"], axis=0) if curves[b]["rc"] else np.zeros(n_layers)
        ae = np.mean(curves[b]["ae"], axis=0) if curves[b]["ae"] else np.zeros(n_layers)
        ci = np.mean(curves[b]["ci_importance"], axis=0) if curves[b]["ci_importance"] else np.zeros(n_layers)
        # Legacy weighted importance, preserved for existing experiments.
        def norm01(x):
            x = np.asarray(x, dtype=float)
            if np.nanmax(x) - np.nanmin(x) < 1e-12:
                return np.zeros_like(x)
            return (x - np.nanmin(x)) / (np.nanmax(x) - np.nanmin(x) + 1e-12)
        imp = alpha_rc * norm01(rc) + beta_ae * norm01(ae) + gamma_ci * norm01(ci)
        importance_out[b] = [float(x) for x in imp]
        keep = _keep_count(n_layers, keep_frac_by_band.get(b, 1.0), rt_cfg)
        n_skip = max(0, min(len(candidates), n_layers - keep))
        ranked = sorted(candidates, key=lambda i: (imp[i], -i))
        masks[b] = sorted(ranked[:n_skip])
    payload = {
        "method": "MORPH-DROP",
        "description": "Fragmentation-band layer masks calibrated from residual contribution, attention entropy and CI importance.",
        "n_layers": n_layers,
        "indexing": "1-indexed",
        "keep_frac_by_band": dict(keep_frac_by_band),
        "weights": {"rc": alpha_rc, "ae": beta_ae, "ci": gamma_ci},
        "protected": {"first_n": protect_first_n, "last_n": protect_last_n},
        "skip_layers": {b: [i + 1 for i in masks[b]] for b in BAND_ORDER},
        "importance": {b: {f"layer_{i+1}": importance_out[b][i] for i in range(n_layers)} for b in BAND_ORDER},
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


# ─────────────────────────────────────────────────────────────────────────────
# New premium-calibrated calibration utility.
# ─────────────────────────────────────────────────────────────────────────────

def calibrate_premium_masks_from_layer_curves(layer_curves_tsv: str, output_json: str,
                                             target_keep_frac: float = 0.80,
                                             protect_first_n: int = 2,
                                             protect_last_n: int = 1,
                                             candidate_start_frac: float = 0.50) -> Dict:
    """Build language-conditioned masks using effective fragmentation ranks.

    Inputs are the v6/v7 analysis ``layer_curves.tsv`` rows. The file should
    contain, per language, ``frag_rate`` and ideally ``premium_corpus`` and
    ``effective_frag_rate``. If effective fragmentation is absent, it is
    reconstructed as ``frag_rate * premium_corpus`` when possible.

    Only one compute knob is exposed: ``target_keep_frac`` (kappa). A scalar
    offset is chosen automatically so the average retained depth matches kappa.
    """
    rows: List[Dict[str, str]] = []
    with open(layer_curves_tsv, "r", encoding="utf-8") as f:
        rows.extend(csv.DictReader(f, delimiter="\t"))
    if not rows:
        raise ValueError(f"No rows found in {layer_curves_tsv}")
    layer_cols = _parse_layer_columns(rows[0])
    n_layers = len(layer_cols)
    cfg = MorphDropRuntimeConfig(protect_first_n=protect_first_n, protect_last_n=protect_last_n,
                                 candidate_start_frac=candidate_start_frac,
                                 uniform_keep_frac=target_keep_frac)
    candidates = _candidate_indices(n_layers, cfg)

    per_lang: Dict[str, Dict[str, object]] = {}
    for r in rows:
        lang = r.get("stem") or r.get("language") or r.get("src_lang")
        if not lang:
            continue
        d = per_lang.setdefault(lang, {"rc": [], "ae": [], "frag": np.nan, "premium": np.nan, "eff": np.nan})
        for key, col in [("frag", "frag_rate"), ("premium", "premium_corpus"), ("eff", "effective_frag_rate")]:
            try:
                val = float(r.get(col, "nan"))
                if np.isfinite(val):
                    d[key] = val
            except Exception:
                pass
        metric = r.get("metric", "")
        summary = r.get("summary", "")
        if metric == "rc" and summary in {"med", "mean"}:
            vals = np.array([float(r.get(f"layer_{i}", "nan")) for i in layer_cols], dtype=float)
            if np.all(np.isfinite(vals)):
                d["rc"].append(vals)
        elif metric == "ae" and summary in {"med", "mean"}:
            vals = np.array([float(r.get(f"layer_{i}", "nan")) for i in layer_cols], dtype=float)
            if np.all(np.isfinite(vals)):
                d["ae"].append(vals)
    langs = sorted(per_lang)
    if not langs:
        raise ValueError("No language rows found in layer curves")
    burdens = []
    for lang in langs:
        d = per_lang[lang]
        eff = float(d.get("eff", np.nan))
        frag = float(d.get("frag", np.nan))
        prem = float(d.get("premium", np.nan))
        if not np.isfinite(eff) and np.isfinite(frag) and np.isfinite(prem):
            eff = frag * prem
            d["eff"] = eff
        if not np.isfinite(eff):
            eff = frag if np.isfinite(frag) else 1.0
            d["eff"] = eff
        burdens.append(eff)
    order = np.argsort(np.asarray(burdens, dtype=float))
    ranks = np.empty(len(langs), dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, len(langs)) if len(langs) > 1 else np.array([0.5])
    Dmax = len(candidates)

    def counts_for_gamma(gamma: float) -> List[int]:
        out = []
        for r in ranks:
            d = int(np.rint(Dmax * (1.0 - float(r)) + gamma))
            out.append(max(0, min(Dmax, d)))
        return out

    target_drop_mean = n_layers * (1.0 - float(target_keep_frac))
    gammas = np.linspace(-Dmax, Dmax, 2001)
    best_gamma = min(gammas, key=lambda g: abs(np.mean(counts_for_gamma(float(g))) - target_drop_mean))
    drop_counts = counts_for_gamma(float(best_gamma))

    language_masks: Dict[str, List[int]] = {}
    language_stats: Dict[str, Dict[str, float]] = {}
    importance: Dict[str, Dict[str, float]] = {}
    for lang, rnk, dcount in zip(langs, ranks, drop_counts):
        d = per_lang[lang]
        rc = np.mean(d["rc"], axis=0) if d["rc"] else np.zeros(n_layers)
        ae = np.mean(d["ae"], axis=0) if d["ae"] else np.zeros(n_layers)
        # Proposed no-weight importance: keep if either RC or AE is high.
        imp = np.maximum(_ranknorm(rc), _ranknorm(ae))
        ranked = sorted(candidates, key=lambda i: (imp[i], -i))
        skip = sorted(ranked[:int(dcount)])
        language_masks[lang] = [i + 1 for i in skip]
        language_stats[lang] = {
            "frag_rate": float(d.get("frag", np.nan)),
            "premium_corpus": float(d.get("premium", 1.0)) if np.isfinite(float(d.get("premium", np.nan))) else 1.0,
            "effective_frag_rate": float(d.get("eff", np.nan)),
            "burden_rank": float(rnk),
            "drop_count": int(dcount),
            "keep_count": int(n_layers - dcount),
            "keep_frac": float((n_layers - dcount) / max(1, n_layers)),
        }
        importance[lang] = {f"layer_{i+1}": float(imp[i]) for i in range(n_layers)}

    payload = {
        "method": "Premium-Calibrated MORPH-DROP",
        "description": "Language-conditioned masks using f_eff=f_src*premium, rank-normalized burden, and max(ranknorm(RC),ranknorm(AE)) layer importance.",
        "n_layers": n_layers,
        "indexing": "1-indexed",
        "target_keep_frac": float(target_keep_frac),
        "actual_mean_keep_frac": float(np.mean([(n_layers - c) / n_layers for c in drop_counts])),
        "gamma_auto": float(best_gamma),
        "protected": {"first_n": protect_first_n, "last_n": protect_last_n},
        "candidate_layers": [i + 1 for i in candidates],
        "policy": "premium_calibrated_rank_budget",
        "language_masks": language_masks,
        "language_stats": language_stats,
        "importance": importance,
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload