#!/usr/bin/env bash
# =============================================================================
# run_zero_shot_inference.sh
# =============================================================================
# End-to-end zero-shot inference-only evaluation for raw HF checkpoints.
#
# It does NOT modify the existing fine-tuning/evaluation pipeline.
#
# Workflow:
#   1) Store/download a raw HF checkpoint once.
#   2) Expose the same raw checkpoint under policy folders:
#        full_depth, uniform_random_p20, uniform_fixed_drop, morphdrop_premium
#   3) Evaluate zero-shot MT under inference-time layer-dropping policies.
#
# Examples
# --------
# Decoder-only MPT:
#   ARCH=causal \
#   MODEL_NAME=mosaicml/mpt-7b-instruct \
#   MODEL_KEY=mpt-7b-instruct \
#   TEST_FILE=test_data/tur_Latn_en_parallel.tsv \
#   SOURCE_LANG=tur_Latn LANG_PAIR=tur_en \
#   TRUST_REMOTE_CODE=1 \
#   bash run_zero_shot_inference.sh
#
# Raw HF NLLB:
#   ARCH=seq2seq \
#   MODEL_NAME=facebook/nllb-200-distilled-600M \
#   MODEL_KEY=nllb-600m \
#   TEST_FILE=test_data/tur_Latn_en_parallel.tsv \
#   SOURCE_LANG=tur_Latn LANG_PAIR=tur_en \
#   bash run_zero_shot_inference.sh
# =============================================================================
set -euo pipefail

ARCH="${ARCH:-causal}"   # causal or seq2seq
MODEL_NAME="${MODEL_NAME:-mosaicml/mpt-7b-instruct}"
MODEL_KEY="${MODEL_KEY:-mpt-7b-instruct}"

RAW_ROOT="${RAW_ROOT:-raw_checkpoints}"
RUNS_ROOT="${RUNS_ROOT:-runs_zero_shot}"
EVAL_ROOT="${EVAL_ROOT:-eval_zero_shot}"
EPOCH_SUBDIR="${EPOCH_SUBDIR:-raw}"
SEED="${SEED:-42}"

TEST_FILE="${TEST_FILE:-test_data/tur_Latn_en_parallel.tsv}"
SOURCE_LANG="${SOURCE_LANG:-tur_Latn}"
TARGET_LANG="${TARGET_LANG:-eng_Latn}"
LANG_PAIR="${LANG_PAIR:-tur_en}"
DATASET="${DATASET:-flores200}"
CONTEXT_LEN="${CONTEXT_LEN:-1}"

POLICIES="${POLICIES:-full_depth uniform_random_p20 uniform_fixed_drop morphdrop_premium}"
REFERENCE_STRATEGY="${REFERENCE_STRATEGY:-full_depth}"

BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_BEAMS="${NUM_BEAMS:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-0}"
PROFILE_WARMUP_BATCHES="${PROFILE_WARMUP_BATCHES:-2}"

MASK_JSON="${MASK_JSON:-premium_morphdrop_masks.json}"
GLOBAL_RC_PATH="${GLOBAL_RC_PATH:-mda_validation/layer_curves.tsv}"

DROP_SCOPE="${DROP_SCOPE:-decoder}"
UNIFORM_DROP_PROB="${UNIFORM_DROP_PROB:-0.20}"
UNIFORM_KEEP_FRAC="${UNIFORM_KEEP_FRAC:-0.9167}"
CANDIDATE_START_FRAC="${CANDIDATE_START_FRAC:-0.50}"
PROTECT_FIRST_N="${PROTECT_FIRST_N:-2}"
PROTECT_LAST_N="${PROTECT_LAST_N:-1}"

TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
COPY_CHECKPOINTS="${COPY_CHECKPOINTS:-0}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"

PYTHONPATH="${PYTHONPATH:-src}"
export PYTHONPATH

TRUST_FLAG=""
[[ "${TRUST_REMOTE_CODE}" -eq 1 ]] && TRUST_FLAG="--trust_remote_code"

COPY_FLAG=""
[[ "${COPY_CHECKPOINTS}" -eq 1 ]] && COPY_FLAG="--copy"

FORCE_FLAG=""
[[ "${FORCE_PREPARE}" -eq 1 ]] && FORCE_FLAG="--force"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "Zero-shot inference-only evaluation"
echo "  ARCH       : ${ARCH}"
echo "  MODEL_NAME : ${MODEL_NAME}"
echo "  MODEL_KEY  : ${MODEL_KEY}"
echo "  TEST_FILE  : ${TEST_FILE}"
echo "  DROP_SCOPE : ${DROP_SCOPE}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

echo "[1/2] Preparing raw checkpoint and policy directories"
python scripts/prepare_zero_shot_policy_checkpoints.py \
  --model_name "${MODEL_NAME}" \
  --model_key "${MODEL_KEY}" \
  --architecture "${ARCH}" \
  --raw_root "${RAW_ROOT}" \
  --output_runs "${RUNS_ROOT}" \
  --seed "${SEED}" \
  --epoch_subdir "${EPOCH_SUBDIR}" \
  --policies ${POLICIES} \
  --torch_dtype "${TORCH_DTYPE}" \
  ${TRUST_FLAG} \
  ${COPY_FLAG} \
  ${FORCE_FLAG}

RUNS_DIR="${RUNS_ROOT}/${MODEL_KEY}"

echo "[2/2] Running zero-shot MT evaluation"
if [[ "${ARCH}" == "causal" ]]; then
  python scripts/evaluate_causal_mt_zero_shot.py \
    --runs_dir "${RUNS_DIR}" \
    --backbone "${MODEL_KEY}" \
    --test_file "${TEST_FILE}" \
    --source_lang "${SOURCE_LANG}" \
    --target_lang "${TARGET_LANG}" \
    --lang_pair "${LANG_PAIR}" \
    --dataset "${DATASET}" \
    --context_len "${CONTEXT_LEN}" \
    --epoch_subdir "${EPOCH_SUBDIR}" \
    --seed "${SEED}" \
    --batch_size "${BATCH_SIZE}" \
    --num_beams "${NUM_BEAMS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --eval_max_examples "${EVAL_MAX_EXAMPLES}" \
    --reference_strategy "${REFERENCE_STRATEGY}" \
    --eval_output_dir "${EVAL_ROOT}_decoder_only" \
    --morphdrop_mask_path "${MASK_JSON}" \
    --morphdrop_global_rc_path "${GLOBAL_RC_PATH}" \
    --morphdrop_drop_scope "${DROP_SCOPE}" \
    --morphdrop_uniform_drop_prob "${UNIFORM_DROP_PROB}" \
    --morphdrop_uniform_keep_frac "${UNIFORM_KEEP_FRAC}" \
    --morphdrop_candidate_start_frac "${CANDIDATE_START_FRAC}" \
    --morphdrop_protect_first_n "${PROTECT_FIRST_N}" \
    --morphdrop_protect_last_n "${PROTECT_LAST_N}" \
    --profile_warmup_batches "${PROFILE_WARMUP_BATCHES}" \
    --torch_dtype "${TORCH_DTYPE}" \
    ${TRUST_FLAG}
elif [[ "${ARCH}" == "seq2seq" ]]; then
  python scripts/evaluate_hf_seq2seq_zero_shot.py \
    --runs_dir "${RUNS_DIR}" \
    --backbone "${MODEL_KEY}" \
    --test_file "${TEST_FILE}" \
    --source_lang "${SOURCE_LANG}" \
    --target_lang "${TARGET_LANG}" \
    --lang_pair "${LANG_PAIR}" \
    --dataset "${DATASET}" \
    --context_len "${CONTEXT_LEN}" \
    --epoch_subdir "${EPOCH_SUBDIR}" \
    --seed "${SEED}" \
    --batch_size "${BATCH_SIZE}" \
    --num_beams "${NUM_BEAMS}" \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --eval_max_examples "${EVAL_MAX_EXAMPLES}" \
    --reference_strategy "${REFERENCE_STRATEGY}" \
    --eval_output_dir "${EVAL_ROOT}_seq2seq" \
    --morphdrop_mask_path "${MASK_JSON}" \
    --morphdrop_global_rc_path "${GLOBAL_RC_PATH}" \
    --morphdrop_drop_scope "${DROP_SCOPE}" \
    --morphdrop_uniform_drop_prob "${UNIFORM_DROP_PROB}" \
    --morphdrop_uniform_keep_frac "${UNIFORM_KEEP_FRAC}" \
    --morphdrop_candidate_start_frac "${CANDIDATE_START_FRAC}" \
    --morphdrop_protect_first_n "${PROTECT_FIRST_N}" \
    --morphdrop_protect_last_n "${PROTECT_LAST_N}" \
    --profile_warmup_batches "${PROFILE_WARMUP_BATCHES}" \
    --torch_dtype "${TORCH_DTYPE}" \
    ${TRUST_FLAG}
else
  echo "[ERROR] ARCH must be causal or seq2seq, got: ${ARCH}" >&2
  exit 1
fi

echo "Done."
