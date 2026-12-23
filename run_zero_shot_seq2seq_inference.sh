#!/usr/bin/env bash
# =============================================================================
# run_zero_shot_seq2seq_inference.sh
# =============================================================================
# End-to-end zero-shot encoder-decoder MT inference runner.
#
# This runner is additive and does not modify the existing fine-tuned pipeline.
# It prepares raw checkpoints once, exposes them under inference-policy folders,
# then evaluates full-depth and layer-dropping policies.
#
# Supported MODEL_FAMILY:
#   nllb, m2m100, mbart, mt5, auto
#
# Example NLLB:
#   MODEL_NAME=facebook/nllb-200-distilled-600M MODEL_KEY=nllb-600m \
#   MODEL_FAMILY=nllb TEST_FILE=test_data/tur_Latn_en_parallel.tsv \
#   SOURCE_LANG=tur_Latn TARGET_LANG=eng_Latn LANG_PAIR=tur_en \
#   bash run_zero_shot_seq2seq_inference.sh
#
# Example M2M-100:
#   MODEL_NAME=facebook/m2m100_418M MODEL_KEY=m2m100-418m MODEL_FAMILY=m2m100 \
#   bash run_zero_shot_seq2seq_inference.sh
#
# Example mBART-50:
#   MODEL_NAME=facebook/mbart-large-50-many-to-many-mmt MODEL_KEY=mbart50-mmt MODEL_FAMILY=mbart \
#   bash run_zero_shot_seq2seq_inference.sh
#
# Example mT5:
#   MODEL_NAME=google/mt5-small MODEL_KEY=mt5-small MODEL_FAMILY=mt5 \
#   bash run_zero_shot_seq2seq_inference.sh
# =============================================================================
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(pwd)}"
SCRIPTS_DIR="${SCRIPTS_DIR:-${PROJECT_ROOT}/scripts}"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"

MODEL_NAME="${MODEL_NAME:-facebook/nllb-200-distilled-600M}"
MODEL_KEY="${MODEL_KEY:-nllb-600m}"
MODEL_FAMILY="${MODEL_FAMILY:-nllb}"

RAW_ROOT="${RAW_ROOT:-${PROJECT_ROOT}/raw_checkpoints}"
RUNS_ROOT="${RUNS_ROOT:-${PROJECT_ROOT}/runs_zero_shot}"
EVAL_ROOT="${EVAL_ROOT:-${PROJECT_ROOT}/eval_zero_shot_seq2seq}"
EPOCH_SUBDIR="${EPOCH_SUBDIR:-raw}"
SEED="${SEED:-42}"

POLICIES="${POLICIES:-full_depth uniform_random_p20 uniform_fixed_drop morphdrop_premium}"

TEST_FILE="${TEST_FILE:-${PROJECT_ROOT}/test_data/tur_Latn_en_parallel.tsv}"
SOURCE_LANG="${SOURCE_LANG:-tur_Latn}"
TARGET_LANG="${TARGET_LANG:-eng_Latn}"
LANG_PAIR="${LANG_PAIR:-tur_en}"
DATASET="${DATASET:-flores200}"
CONTEXT_LEN="${CONTEXT_LEN:-1}"

BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_BEAMS="${NUM_BEAMS:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-0}"
PROFILE_WARMUP_BATCHES="${PROFILE_WARMUP_BATCHES:-3}"

MASK_JSON="${MASK_JSON:-${PROJECT_ROOT}/premium_morphdrop_masks.json}"
GLOBAL_RC_PATH="${GLOBAL_RC_PATH:-${PROJECT_ROOT}/mda_validation/layer_curves.tsv}"
DROP_SCOPE="${DROP_SCOPE:-decoder}"
UNIFORM_DROP_PROB="${UNIFORM_DROP_PROB:-0.20}"
UNIFORM_KEEP_FRAC="${UNIFORM_KEEP_FRAC:-0.9167}"

# Uniform-FixedDrop baseline knobs (Sajjad et al. fixed layer dropping).
# These are separate from MORPH-DROP and Uniform-RandomDrop.
UNIFORM_FIXED_KEEP_FRAC="${UNIFORM_FIXED_KEEP_FRAC:-}"
UNIFORM_FIXED_DROP_LAYERS="${UNIFORM_FIXED_DROP_LAYERS:-}"
UNIFORM_FIXED_STRATEGY="${UNIFORM_FIXED_STRATEGY:-top}"
UNIFORM_FIXED_PROTECT_FIRST_N="${UNIFORM_FIXED_PROTECT_FIRST_N:-0}"
UNIFORM_FIXED_PROTECT_LAST_N="${UNIFORM_FIXED_PROTECT_LAST_N:-0}"
UNIFORM_FIXED_CANDIDATE_START_FRAC="${UNIFORM_FIXED_CANDIDATE_START_FRAC:-0.0}"

CANDIDATE_START_FRAC="${CANDIDATE_START_FRAC:-0.50}"
PROTECT_FIRST_N="${PROTECT_FIRST_N:-2}"
PROTECT_LAST_N="${PROTECT_LAST_N:-1}"

TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
COPY_CHECKPOINTS="${COPY_CHECKPOINTS:-0}"

TRUST_FLAG=""
[[ "${TRUST_REMOTE_CODE}" -eq 1 ]] && TRUST_FLAG="--trust_remote_code"
FORCE_FLAG=""
[[ "${FORCE_PREPARE}" -eq 1 ]] && FORCE_FLAG="--force"
COPY_FLAG=""
[[ "${COPY_CHECKPOINTS}" -eq 1 ]] && COPY_FLAG="--copy"

echo "[1/3] Preparing raw seq2seq checkpoint and policy dirs"
python "${SCRIPTS_DIR}/prepare_zero_shot_seq2seq_policy_checkpoints.py" \
  --model_name "${MODEL_NAME}" \
  --model_key "${MODEL_KEY}" \
  --raw_root "${RAW_ROOT}" \
  --output_runs "${RUNS_ROOT}" \
  --epoch_subdir "${EPOCH_SUBDIR}" \
  --seed "${SEED}" \
  --policies ${POLICIES} \
  ${TRUST_FLAG} \
  ${FORCE_FLAG} \
  ${COPY_FLAG}

echo "[2/3] Evaluating zero-shot seq2seq policies"
python "${SCRIPTS_DIR}/evaluate_hf_seq2seq_zero_shot.py" \
  --runs_dir "${RUNS_ROOT}/${MODEL_KEY}" \
  --backbone "${MODEL_KEY}" \
  --model_family "${MODEL_FAMILY}" \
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
  --reference_strategy full_depth \
  --eval_output_dir "${EVAL_ROOT}" \
  --morphdrop_mask_path "${MASK_JSON}" \
  --morphdrop_global_rc_path "${GLOBAL_RC_PATH}" \
  --morphdrop_uniform_drop_prob "${UNIFORM_DROP_PROB}" \
  --morphdrop_uniform_keep_frac "${UNIFORM_KEEP_FRAC}" \
  --uniform_fixed_keep_frac "${UNIFORM_FIXED_KEEP_FRAC:-${UNIFORM_KEEP_FRAC}}" \
  --uniform_fixed_strategy "${UNIFORM_FIXED_STRATEGY}" \
  --uniform_fixed_protect_first_n "${UNIFORM_FIXED_PROTECT_FIRST_N}" \
  --uniform_fixed_protect_last_n "${UNIFORM_FIXED_PROTECT_LAST_N}" \
  --uniform_fixed_candidate_start_frac "${UNIFORM_FIXED_CANDIDATE_START_FRAC}" \
  ${UNIFORM_FIXED_DROP_LAYERS:+--uniform_fixed_drop_layers "${UNIFORM_FIXED_DROP_LAYERS}"} \
  --morphdrop_candidate_start_frac "${CANDIDATE_START_FRAC}" \
  --morphdrop_protect_first_n "${PROTECT_FIRST_N}" \
  --morphdrop_protect_last_n "${PROTECT_LAST_N}" \
  --morphdrop_drop_scope "${DROP_SCOPE}" \
  --profile_warmup_batches "${PROFILE_WARMUP_BATCHES}" \
  ${TRUST_FLAG}

echo "[3/3] Plotting zero-shot efficiency"
python "${SCRIPTS_DIR}/plot_zero_shot_seq2seq_efficiency.py" \
  --eval_dir "${EVAL_ROOT}/${LANG_PAIR}/${DATASET}/ctx${CONTEXT_LEN}" \
  --output_dir "${EVAL_ROOT}/${LANG_PAIR}/${DATASET}/ctx${CONTEXT_LEN}/plots" \
  --reference_strategy full_depth

echo "Done."
