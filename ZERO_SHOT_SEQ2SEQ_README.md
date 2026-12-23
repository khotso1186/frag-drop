# Zero-shot Seq2Seq MT Inference Extension

This extension is additive. It does not modify the existing fine-tuned pipeline.

## Added scripts

- `scripts/prepare_zero_shot_seq2seq_policy_checkpoints.py`
- `scripts/evaluate_hf_seq2seq_zero_shot.py`
- `scripts/plot_zero_shot_seq2seq_efficiency.py`
- `run_zero_shot_seq2seq_inference.sh`

## Supported encoder-decoder model families

- NLLB-200: `facebook/nllb-200-distilled-600M`
- M2M-100: `facebook/m2m100_418M`
- mBART-50: `facebook/mbart-large-50-many-to-many-mmt`
- mT5: `google/mt5-small`

MPT/causal-LM support has intentionally been removed from this extension.

## Layer-drop ablation scopes

Use:

```bash
--morphdrop_drop_scope encoder
--morphdrop_drop_scope decoder
--morphdrop_drop_scope both
```

## Example: NLLB

```bash
cd /content/drive/MyDrive/ladbc

MODEL_NAME=facebook/nllb-200-distilled-600M \
MODEL_KEY=nllb-600m \
MODEL_FAMILY=nllb \
TEST_FILE=/content/drive/MyDrive/ladbc/test_data/tur_Latn_en_parallel.tsv \
SOURCE_LANG=tur_Latn \
TARGET_LANG=eng_Latn \
LANG_PAIR=tur_en \
DATASET=flores200 \
BATCH_SIZE=32 \
NUM_BEAMS=1 \
DROP_SCOPE=decoder \
UNIFORM_DROP_PROB=0.20 \
UNIFORM_KEEP_FRAC=0.9167 \
bash run_zero_shot_seq2seq_inference.sh
```

## Example: M2M-100

```bash
cd /content/drive/MyDrive/ladbc

MODEL_NAME=facebook/m2m100_418M \
MODEL_KEY=m2m100-418m \
MODEL_FAMILY=m2m100 \
TEST_FILE=/content/drive/MyDrive/ladbc/test_data/tur_Latn_en_parallel.tsv \
SOURCE_LANG=tur_Latn \
TARGET_LANG=eng_Latn \
LANG_PAIR=tur_en \
DATASET=flores200 \
BATCH_SIZE=16 \
NUM_BEAMS=1 \
DROP_SCOPE=decoder \
bash run_zero_shot_seq2seq_inference.sh
```

## Example: mBART-50

```bash
cd /content/drive/MyDrive/ladbc

MODEL_NAME=facebook/mbart-large-50-many-to-many-mmt \
MODEL_KEY=mbart50-mmt \
MODEL_FAMILY=mbart \
TEST_FILE=/content/drive/MyDrive/ladbc/test_data/tur_Latn_en_parallel.tsv \
SOURCE_LANG=tur_Latn \
TARGET_LANG=eng_Latn \
LANG_PAIR=tur_en \
DATASET=flores200 \
BATCH_SIZE=8 \
NUM_BEAMS=1 \
DROP_SCOPE=decoder \
bash run_zero_shot_seq2seq_inference.sh
```

## Example: mT5

```bash
cd /content/drive/MyDrive/ladbc

MODEL_NAME=google/mt5-small \
MODEL_KEY=mt5-small \
MODEL_FAMILY=mt5 \
TEST_FILE=/content/drive/MyDrive/ladbc/test_data/tur_Latn_en_parallel.tsv \
SOURCE_LANG=tur_Latn \
TARGET_LANG=eng_Latn \
LANG_PAIR=tur_en \
DATASET=flores200 \
BATCH_SIZE=16 \
NUM_BEAMS=1 \
DROP_SCOPE=decoder \
bash run_zero_shot_seq2seq_inference.sh
```
