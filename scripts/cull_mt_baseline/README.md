# CULL-MT baseline add-on for FRAG-DROP / LADBC

This directory is deliberately **additive**.  It requires **no edits** to
`src/`, `scripts/evaluate_hf_seq2seq_zero_shot.py`, or any current FRAG-DROP
script.

## What is implemented

A matched, training-free adaptation of CULL-MT's greedy layer-identification
procedure:

1. start with no removed decoder layers;
2. try each legal remaining layer;
3. evaluate each tentative removal on a held-out calibration set;
4. permanently choose the layer giving the highest MT quality;
5. recompute all remaining candidates and repeat until exactly `K` decoder
   layers have been selected.

For the main fair comparison, use `--objective chrf`, the exact same candidate
layer set, fixed K, calibration size, checkpoint, beam size, and final test set
as FRAG-DROP.  Healing / LoRA / knowledge distillation is intentionally omitted.
Therefore report this baseline as **"CULL-MT-Greedy (adapted, no healing)"**, not
as an exact reproduction of the complete CULL-MT pipeline.

## Required placement

From the LADBC repository root:

```text
ladbc/
├── scripts/
│   └── cull_mt_baseline/
│       ├── calibrate_cull_mt_greedy.py
│       ├── run_cull_mt_baseline.py
│       ├── cull_mt_languages.csv
│       └── README.md
└── calibration_data/
    └── flores200_dev/
        ├── README.md
        ├── sat_Olck_en_parallel.tsv
        ├── tzm_Tfng_en_parallel.tsv
        ├── ...
        └── ind_Latn_en_parallel.tsv
```

Do not edit existing source files.

## Why the policy is named `cull_mt_premium` internally

The existing evaluator activates `premium_calibrated` masks whenever the policy
folder name contains `premium`.  The add-on uses that existing interface solely
to apply an explicit static decoder mask.  The scientific method remains
CULL-MT greedy selection; no MORPH/fragmentation fallback is enabled.

The scripts also pass `--no_morphdrop_nearest_language_fallback`, so a missing
source-language mask cannot silently fall back to another language.

## Run all eight matched directions

First make sure the raw NLLB-600M checkpoint already used by FRAG-DROP exists,
for example:

```text
raw_checkpoints/nllb-600m/raw/
```

Then run:

```bash
cd /content/drive/MyDrive/ladbc
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"

python scripts/cull_mt_baseline/run_cull_mt_baseline.py \
  --checkpoint_dir raw_checkpoints/nllb-600m/raw \
  --languages_csv scripts/cull_mt_baseline/cull_mt_languages.csv \
  --output_dir results/cull_mt_baseline \
  --backbone nllb-600m \
  --model_family nllb \
  --dataset flores200 \
  --n_decoder_layers 12 \
  --drop_layers 3 \
  --candidate_layers 6,7,8,9,10 \
  --objective chrf \
  --calibration_max_examples 350 \
  --batch_size 32 \
  --num_beams 1 \
  --max_new_tokens 128 \
  --resume
```

**Important:** change `--candidate_layers` if your actual FRAG-DROP experiment
used a different candidate set.  It must be identical for a fair comparison.

## Run one direction only: Persian -> English

```bash
python scripts/cull_mt_baseline/calibrate_cull_mt_greedy.py \
  --checkpoint_dir raw_checkpoints/nllb-600m/raw \
  --calibration_file calibration_data/flores200_dev/pes_Arab_en_parallel.tsv \
  --source_lang pes_Arab \
  --target_lang eng_Latn \
  --lang_pair pes_en \
  --output_dir results/cull_mt_baseline/pes_en/calibration \
  --candidate_layers 6,7,8,9,10 \
  --drop_layers 3 \
  --objective chrf \
  --eval_max_examples 350
```

The selected mask is written to:

```text
results/cull_mt_baseline/pes_en/calibration/cull_mt_mask.json
```

## Outputs

For every direction:

```text
results/cull_mt_baseline/<lang_pair>/
├── calibration/
│   ├── cull_mt_mask.json
│   ├── calibration_history.csv
│   ├── calibration_history.json
│   ├── candidate_masks/
│   └── candidate_evaluations/
└── test_evaluation/
    └── <lang_pair>/flores200/ctx1/
        ├── full_depth_seed42_scores.json
        ├── cull_mt_premium_seed42_scores.json
        └── eval_summary_seed42.csv
```

Aggregate results are written to:

```text
results/cull_mt_baseline/cull_mt_baseline_summary.csv
```

## Fairness checklist

For the paper table, verify all of the following are identical between
FRAG-DROP and CULL-MT-Greedy:

- checkpoint: NLLB-200 distilled 600M;
- pruning scope: decoder only;
- candidate-layer set;
- number of removed layers K;
- calibration examples per direction;
- calibration objective (ChrF++ for the matched comparison);
- final test split;
- beam size, max new tokens, batch size, dtype, and hardware;
- no recovery training for either method.

CULL-MT is calibrated directly on each evaluation direction.  When comparing
against FRAG-DROP **transfer to an uncalibrated direction**, label CULL-MT as a
**direction-specific oracle baseline** because it receives calibration references
from the evaluation direction while transferred FRAG-DROP does not.
