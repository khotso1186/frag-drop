#!/usr/bin/env python3
"""
scripts/prepare_zero_shot_policy_checkpoints.py
===============================================

Download/store raw Hugging Face checkpoints once, then expose the same raw
weights under multiple inference-policy directories.

This is for zero-shot inference experiments where the model is NOT fine-tuned.
The policy directories make the existing evaluation style easy:

  runs_zero_shot/<model_key>/<policy>/seed_<seed>/<epoch_subdir>/

Each policy directory points to the same raw checkpoint. Evaluation scripts then
apply layer dropping at inference time based on the policy folder name.

IMPORTANT UPDATE
----------------
This script now stores raw checkpoints using huggingface_hub.snapshot_download
instead of AutoModel.from_pretrained(...).save_pretrained(...).

Why?
  Some MPT checkpoints ship old remote modeling code that imports
  triton_pre_mlir, which is unavailable in many Colab environments. Calling
  AutoModelForCausalLM.from_pretrained with trust_remote_code=True imports that
  remote code during checkpoint preparation and fails before model weights are
  saved. snapshot_download downloads tokenizer/config/weights directly without
  importing modeling code, so raw checkpoints can be prepared reliably.

Works for:
  - encoder-decoder Seq2Seq models, e.g. facebook/nllb-200-distilled-600M
  - decoder-only causal LMs, e.g. gretelai/mpt-7b

Examples
--------
# Store raw NLLB and prepare policy dirs.
PYTHONPATH=src python scripts/prepare_zero_shot_policy_checkpoints.py \
  --model_name facebook/nllb-200-distilled-600M \
  --model_key nllb-600m \
  --architecture seq2seq \
  --raw_root /content/drive/MyDrive/ladbc/raw_checkpoints \
  --output_runs /content/drive/MyDrive/ladbc/runs_zero_shot \
  --seed 42 \
  --epoch_subdir raw \
  --policies full_depth uniform_random_p20 uniform_fixed_drop morphdrop_premium

# Store raw MPT and prepare policy dirs. No remote model import is performed here.
PYTHONPATH=src python scripts/prepare_zero_shot_policy_checkpoints.py \
  --model_name gretelai/mpt-7b \
  --model_key mpt-7b \
  --architecture causal \
  --raw_root /content/drive/MyDrive/ladbc/raw_checkpoints \
  --output_runs /content/drive/MyDrive/ladbc/runs_zero_shot \
  --seed 42 \
  --epoch_subdir raw \
  --policies full_depth uniform_random_p20 uniform_fixed_drop morphdrop_premium \
  --trust_remote_code \
  --force
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Iterable

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer


WEIGHT_PATTERNS = [
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "model.safetensors",
    "model-*.safetensors",
    "pytorch_model.bin.index.json",
    "model.safetensors.index.json",
    "tf_model.h5",
    "model.ckpt.index",
    "flax_model.msgpack",
]

REQUIRED_TOKENIZER_PATTERNS = [
    "tokenizer.json",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "vocab.txt",
    "spiece.model",
    "merges.txt",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--model_name", required=True, help="HF model id or local path.")
    p.add_argument("--model_key", required=True, help="Filesystem-safe model key, e.g. mpt-7b.")
    p.add_argument("--architecture", choices=["auto", "causal", "seq2seq"], default="auto")
    p.add_argument("--raw_root", default="raw_checkpoints")
    p.add_argument("--output_runs", default="runs_zero_shot")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument(
        "--policies",
        nargs="+",
        default=["full_depth", "uniform_random_p20", "uniform_fixed_drop", "morphdrop_premium"],
    )
    p.add_argument("--copy", action="store_true", help="Copy raw checkpoint to each policy dir instead of symlink.")
    p.add_argument(
        "--force",
        action="store_true",
        help="Delete and re-download raw checkpoint and recreate policy dirs.",
    )
    p.add_argument(
        "--force_download",
        action="store_true",
        help="Alias for --force; kept for compatibility with earlier instructions.",
    )
    p.add_argument("--trust_remote_code", action="store_true", help="Allow tokenizer/config remote code if needed.")
    p.add_argument("--torch_dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"],
                   help="Recorded in metadata only; raw checkpoint is downloaded without loading the model.")
    p.add_argument("--revision", default=None)
    p.add_argument("--hf_token", default=None, help="Optional Hugging Face token for private/gated repos.")
    p.add_argument(
        "--local_files_only",
        action="store_true",
        help="Only use files already available in the Hugging Face cache/local path.",
    )
    p.add_argument(
        "--allow_patterns",
        nargs="*",
        default=None,
        help="Optional allow-patterns passed to snapshot_download. Leave unset for full checkpoint.",
    )
    p.add_argument(
        "--ignore_extra_patterns",
        nargs="*",
        default=[],
        help="Additional ignore-patterns passed to snapshot_download.",
    )
    p.add_argument(
        "--no_validate_tokenizer",
        action="store_true",
        help="Skip tokenizer reload validation after snapshot_download.",
    )
    return p.parse_args()


def _dtype_arg(name: str):
    """Kept for backward compatibility; not used to load model weights anymore."""
    if name == "auto":
        return "auto"
    import torch
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def _glob_any(path: Path, patterns: Iterable[str]) -> bool:
    return any(list(path.glob(pat)) for pat in patterns)


def has_model_weights(path: str | Path) -> bool:
    path = Path(path)
    return path.exists() and _glob_any(path, WEIGHT_PATTERNS)


def has_tokenizer_files(path: str | Path) -> bool:
    path = Path(path)
    return path.exists() and _glob_any(path, REQUIRED_TOKENIZER_PATTERNS)


def list_weight_files(path: str | Path) -> list[str]:
    path = Path(path)
    found: list[str] = []
    for pat in WEIGHT_PATTERNS:
        found.extend(str(p.name) for p in path.glob(pat))
    return sorted(set(found))


def infer_architecture(model_name: str, trust_remote_code: bool, revision: str | None, token: str | None) -> str:
    cfg = AutoConfig.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        revision=revision,
        token=token,
    )
    if bool(getattr(cfg, "is_encoder_decoder", False)):
        return "seq2seq"
    return "causal"


def _is_local_model_path(model_name: str) -> bool:
    return Path(model_name).exists()


def _copy_local_checkpoint(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _download_snapshot(args: argparse.Namespace, raw_dir: Path) -> None:
    ignore_patterns = [
        "*.msgpack",
        "*.h5",
        "*.ot",
        "onnx/*",
        "tf_model*",
        "flax_model*",
        ".git/*",
    ] + list(getattr(args, "ignore_extra_patterns", []) or [])

    snapshot_download(
        repo_id=args.model_name,
        revision=args.revision,
        token=args.hf_token,
        local_dir=str(raw_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        local_files_only=bool(args.local_files_only),
        allow_patterns=args.allow_patterns,
        ignore_patterns=ignore_patterns,
    )


def _validate_tokenizer(args: argparse.Namespace, raw_dir: Path) -> None:
    if args.no_validate_tokenizer:
        return
    tok = AutoTokenizer.from_pretrained(
        str(raw_dir),
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
        token=args.hf_token,
    )
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
        tok.save_pretrained(str(raw_dir))


def save_raw_checkpoint(args: argparse.Namespace, raw_dir: Path) -> None:
    """Store raw HF checkpoint without importing the model implementation.

    This avoids Colab failures caused by MPT remote code importing
    unavailable packages such as triton_pre_mlir.
    """
    force = bool(args.force or args.force_download)

    if raw_dir.exists() and force:
        print(f"[raw] Removing existing checkpoint due to --force: {raw_dir}")
        shutil.rmtree(raw_dir)

    if raw_dir.exists():
        if has_model_weights(raw_dir):
            print(f"[raw] Reusing existing checkpoint: {raw_dir}")
            return
        print(f"[raw] Existing checkpoint is incomplete/no weights: {raw_dir}")
        print(f"[raw] Removing incomplete checkpoint: {raw_dir}")
        shutil.rmtree(raw_dir)

    raw_dir.mkdir(parents=True, exist_ok=True)

    arch = args.architecture
    if arch == "auto":
        # AutoConfig does not import modeling code. This is safe for MPT.
        arch = infer_architecture(args.model_name, args.trust_remote_code, args.revision, args.hf_token)

    print(f"[raw] Snapshot-downloading/storing {args.model_name} as {arch} -> {raw_dir}")

    if _is_local_model_path(args.model_name):
        _copy_local_checkpoint(Path(args.model_name), raw_dir)
    else:
        _download_snapshot(args, raw_dir)

    if not has_model_weights(raw_dir):
        files_preview = "\n".join(f"  - {p.name}" for p in sorted(raw_dir.iterdir())[:30])
        raise RuntimeError(
            f"Downloaded checkpoint at {raw_dir} has no model weight files.\n"
            f"Expected one of: {', '.join(WEIGHT_PATTERNS)}\n"
            f"Found files:\n{files_preview}\n\n"
            "This usually means the download was interrupted, the repo is gated/private, "
            "or allow/ignore patterns excluded the weights. Delete the folder or rerun "
            "with --force after confirming access."
        )

    # Validate tokenizer after weights are present. This may execute tokenizer/config
    # remote code, but it does not import AutoModel/modeling_mpt.py.
    _validate_tokenizer(args, raw_dir)

    meta = {
        "model_name": args.model_name,
        "model_key": args.model_key,
        "architecture": arch,
        "revision": args.revision,
        "trust_remote_code": bool(args.trust_remote_code),
        "torch_dtype": args.torch_dtype,
        "stored_with": "huggingface_hub.snapshot_download",
        "note": "Model weights were downloaded without importing AutoModel remote modeling code.",
        "weight_files": list_weight_files(raw_dir),
    }
    (raw_dir / "zero_shot_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[raw] Saved raw checkpoint: {raw_dir}")
    print(f"[raw] Weight files: {', '.join(meta['weight_files'][:8])}")


def _is_valid_policy_dir(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_symlink():
        try:
            return has_model_weights(path.resolve())
        except Exception:
            return False
    return has_model_weights(path)


def link_or_copy(src: Path, dst: Path, copy: bool, force: bool) -> None:
    if not has_model_weights(src):
        raise RuntimeError(f"Cannot create policy dir from incomplete raw checkpoint: {src}")

    if dst.exists() or dst.is_symlink():
        if force or not _is_valid_policy_dir(dst):
            if not _is_valid_policy_dir(dst):
                print(f"[policy] Existing policy dir is incomplete; replacing: {dst}")
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        else:
            print(f"[policy] Reusing existing: {dst}")
            return

    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copytree(src, dst)
    else:
        try:
            os.symlink(src.resolve(), dst, target_is_directory=True)
        except OSError:
            # Google Drive / some filesystems may not support symlinks.
            shutil.copytree(src, dst)


def prepare_policy_dirs(args: argparse.Namespace, raw_dir: Path) -> None:
    base = Path(args.output_runs) / args.model_key
    force = bool(args.force or args.force_download)
    for policy in args.policies:
        dst = base / policy / f"seed_{args.seed}" / args.epoch_subdir
        link_or_copy(raw_dir, dst, copy=args.copy, force=force)
        print(f"[policy] {policy:<22} -> {dst}")


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_root) / args.model_key / args.epoch_subdir
    save_raw_checkpoint(args, raw_dir)
    prepare_policy_dirs(args, raw_dir)
    print("\nDone.")
    print(f"Raw checkpoint root : {raw_dir}")
    print(f"Policy runs root    : {Path(args.output_runs) / args.model_key}")


if __name__ == "__main__":
    main()