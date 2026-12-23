#!/usr/bin/env python3
"""
scripts/prepare_zero_shot_seq2seq_policy_checkpoints.py
=======================================================

Store raw Hugging Face encoder-decoder checkpoints once, then expose the same
raw weights under multiple inference-policy directories.

This script is intentionally SEPARATE from the existing fine-tuned pipeline.
It does not modify any existing checkpoints. It only creates this layout:

  raw_checkpoints/<model_key>/raw/
  runs_zero_shot/<model_key>/<policy>/seed_<seed>/raw/

The policy directories point to the same raw checkpoint. Evaluation scripts
then apply inference-time layer dropping based on the policy folder name.

Supported encoder-decoder MT families:
  - NLLB-200        e.g. facebook/nllb-200-distilled-600M
  - M2M-100         e.g. facebook/m2m100_418M
  - mBART-50        e.g. facebook/mbart-large-50-many-to-many-mmt
  - mT5             e.g. google/mt5-small

Why snapshot_download?
----------------------
We download raw checkpoint files directly instead of importing model code during
preparation. This avoids remote-code/runtime issues and also validates that the
checkpoint directory contains actual model weights before reuse.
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
    "model.safetensors",
    "tf_model.h5",
    "model.ckpt.index",
    "flax_model.msgpack",
    "pytorch_model-*.bin",
    "model-*.safetensors",
    "pytorch_model.bin.index.json",
    "model.safetensors.index.json",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Single-model mode.
    p.add_argument("--model_name", default="", help="HF model id or local path.")
    p.add_argument("--model_key", default="", help="Filesystem-safe key, e.g. nllb-600m.")

    # Multi-model convenience mode.
    p.add_argument("--models", nargs="*", default=None, help="List of HF model ids.")
    p.add_argument("--model_keys", nargs="*", default=None, help="List of filesystem-safe model keys.")

    p.add_argument("--raw_root", default="raw_checkpoints")
    p.add_argument("--output_runs", default="runs_zero_shot")
    p.add_argument("--epoch_subdir", default="raw")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--policies",
        nargs="+",
        default=["full_depth", "uniform_random_p20", "uniform_fixed_drop", "morphdrop_premium"],
    )
    p.add_argument("--copy", action="store_true", help="Copy raw checkpoint to each policy dir instead of symlink.")
    p.add_argument("--force", action="store_true", help="Overwrite existing raw/policy dirs.")
    p.add_argument("--revision", default=None)
    p.add_argument("--hf_token", default=None, help="Optional Hugging Face token.")
    p.add_argument("--trust_remote_code", action="store_true", help="Passed only to tokenizer/config validation.")
    p.add_argument("--local_files_only", action="store_true")
    p.add_argument("--allow_patterns", nargs="*", default=None)
    p.add_argument(
        "--ignore_patterns",
        nargs="*",
        default=["*.msgpack", "*.h5", "*.ot", "onnx/*", "tf_model*", "flax_model*"],
    )
    return p.parse_args()


def model_pairs(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.models:
        if not args.model_keys or len(args.model_keys) != len(args.models):
            raise ValueError("--model_keys must be provided and have the same length as --models")
        return list(zip(args.models, args.model_keys))
    if not args.model_name or not args.model_key:
        raise ValueError("Provide either --model_name/--model_key or --models/--model_keys")
    return [(args.model_name, args.model_key)]


def has_model_weights(path: str | Path) -> bool:
    path = Path(path)
    if not path.exists():
        return False
    return any(list(path.glob(pat)) for pat in WEIGHT_PATTERNS)


def validate_seq2seq_checkpoint(path: Path, trust_remote_code: bool = False, revision: str | None = None) -> dict:
    cfg = AutoConfig.from_pretrained(
        str(path),
        trust_remote_code=trust_remote_code,
        revision=revision,
        local_files_only=True,
    )
    is_enc_dec = bool(getattr(cfg, "is_encoder_decoder", False))
    # Some T5 variants are encoder-decoder; this check catches accidental causal models.
    if not is_enc_dec:
        raise ValueError(
            f"Checkpoint at {path} is not encoder-decoder according to config "
            f"(model_type={getattr(cfg, 'model_type', 'unknown')})."
        )

    tok = AutoTokenizer.from_pretrained(
        str(path),
        trust_remote_code=trust_remote_code,
        revision=revision,
        local_files_only=True,
    )
    # Save tokenizer back to ensure tokenization config is complete.
    tok.save_pretrained(str(path))

    return {
        "model_type": getattr(cfg, "model_type", "unknown"),
        "is_encoder_decoder": is_enc_dec,
        "vocab_size": int(getattr(cfg, "vocab_size", 0) or 0),
        "encoder_layers": int(
            getattr(cfg, "encoder_layers", 0)
            or getattr(cfg, "num_encoder_layers", 0)
            or getattr(cfg, "num_layers", 0)
            or 0
        ),
        "decoder_layers": int(
            getattr(cfg, "decoder_layers", 0)
            or getattr(cfg, "num_decoder_layers", 0)
            or getattr(cfg, "num_layers", 0)
            or 0
        ),
    }


def save_raw_checkpoint(
    model_name: str,
    model_key: str,
    args: argparse.Namespace,
    raw_dir: Path,
) -> None:
    if raw_dir.exists() and args.force:
        print(f"[raw] Removing existing checkpoint because --force was set: {raw_dir}")
        shutil.rmtree(raw_dir)

    if raw_dir.exists():
        if has_model_weights(raw_dir):
            print(f"[raw] Reusing existing checkpoint with weights: {raw_dir}")
            return
        print(f"[raw] Found incomplete checkpoint without weights; deleting: {raw_dir}")
        shutil.rmtree(raw_dir)

    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[raw] Snapshot-downloading {model_name} -> {raw_dir}")
    snapshot_download(
        repo_id=model_name,
        revision=args.revision,
        token=args.hf_token,
        local_dir=str(raw_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        local_files_only=args.local_files_only,
        allow_patterns=args.allow_patterns,
        ignore_patterns=args.ignore_patterns,
    )

    if not has_model_weights(raw_dir):
        raise RuntimeError(
            f"Downloaded checkpoint at {raw_dir} has no model weights. "
            f"Expected one of: {WEIGHT_PATTERNS}"
        )

    ckpt_info = validate_seq2seq_checkpoint(
        raw_dir,
        trust_remote_code=args.trust_remote_code,
        revision=args.revision,
    )

    meta = {
        "model_name": model_name,
        "model_key": model_key,
        "architecture": "seq2seq",
        "revision": args.revision,
        "trust_remote_code": bool(args.trust_remote_code),
        **ckpt_info,
    }
    (raw_dir / "zero_shot_model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[raw] Stored raw encoder-decoder checkpoint: {raw_dir}")


def link_or_copy(src: Path, dst: Path, copy: bool, force: bool) -> None:
    if dst.exists() or dst.is_symlink():
        if force:
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)
        else:
            if has_model_weights(dst):
                print(f"[policy] Reusing existing: {dst}")
                return
            print(f"[policy] Existing policy dir is incomplete; deleting: {dst}")
            if dst.is_symlink() or dst.is_file():
                dst.unlink()
            else:
                shutil.rmtree(dst)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copytree(src, dst)
    else:
        try:
            os.symlink(src.resolve(), dst, target_is_directory=True)
        except OSError:
            shutil.copytree(src, dst)


def prepare_policy_dirs(args: argparse.Namespace, raw_dir: Path, model_key: str) -> None:
    base = Path(args.output_runs) / model_key
    for policy in args.policies:
        dst = base / policy / f"seed_{args.seed}" / args.epoch_subdir
        link_or_copy(raw_dir, dst, copy=args.copy, force=args.force)
        print(f"[policy] {policy:<22} -> {dst}")


def main() -> None:
    args = parse_args()

    for model_name, model_key in model_pairs(args):
        raw_dir = Path(args.raw_root) / model_key / args.epoch_subdir
        save_raw_checkpoint(model_name, model_key, args, raw_dir)
        prepare_policy_dirs(args, raw_dir, model_key)
        print("\nDone.")
        print(f"Model              : {model_name}")
        print(f"Raw checkpoint root : {raw_dir}")
        print(f"Policy runs root    : {Path(args.output_runs) / model_key}\n")


if __name__ == "__main__":
    main()
