# FRAG-DROP

Code for **Pruning Decoders by Translation Direction for Memory-Efficient Multilingual Machine Translation**

FRAG-DROP is a training-free layer-pruning method for the decoder of multilingual encoder-decoder
translation models. It chooses which decoder layers to remove using translation-validated calibration,
indexes the resulting masks by source-side fragmentation so they can be transferred across languages,
and physically removes the selected layers before deployment.

## Setup

```bash
pip install -r requirements.txt
export PYTHONPATH=src
```

## Quick start

Zero-shot comparison of full depth against layer-dropping policies (NLLB-600M, Turkish to English):

```bash
MODEL_NAME=facebook/nllb-200-distilled-600M MODEL_KEY=nllb-600m MODEL_FAMILY=nllb \
TEST_FILE=test_data/tur_Latn_en_parallel.tsv SOURCE_LANG=tur_Latn TARGET_LANG=eng_Latn LANG_PAIR=tur_en \
bash run_zero_shot_seq2seq_inference.sh
```

Calibrate masks from a layer-curve analysis (`layer_curves.tsv` comes from `measure_stabilisation_depth.py`):

```bash
python scripts/calibrate_premium_morphdrop.py \
  --layer_curves mda_multimodel_v6_effective/layer_curves.tsv \
  --output premium_morphdrop_masks.json --target_keep_frac 0.80
```

Sweep decoder masks per language (e.g. drop 3 of 12 layers) to compare against the empirical best:

```bash
python scripts/run_multilingual_mask_sweep.py \
  --checkpoint_dir raw_checkpoints/nllb-600m/raw \
  --languages_csv scripts/mask_sweep_languages.csv \
  --drop_layers 3 --sweep exhaustive
```

More detail: [`ZERO_SHOT_SEQ2SEQ_README.md`](ZERO_SHOT_SEQ2SEQ_README.md),
[`scripts/FRAGMENTATION_TRANSFER_DEFENSE_README.md`](scripts/FRAGMENTATION_TRANSFER_DEFENSE_README.md),
[`scripts/cull_mt_baseline/README.md`](scripts/cull_mt_baseline/README.md).