# FRAG-DROP

Code for **Pruning Decoders by Translation Direction for Memory-Efficient Multilingual Machine Translation**

FRAG-DROP is a training-free layer-pruning method for the decoder of multilingual encoder-decoder
translation models. It chooses which decoder layers to remove using translation-validated calibration,
indexes the resulting masks by source-side fragmentation so they can be transferred across languages,
and physically removes the selected layers before deployment.

> **Status: work in progress.** This is a research-code snapshot shared early. Interfaces, defaults and
> documentation will change, and some scripts still carry Colab-style paths (see [Notes](#notes)).

## Repository layout

```
src/ladbc/training/morphdrop.py   core: mask construction, calibration, layer-dropping hooks
scripts/
  calibrate_premium_morphdrop.py      calibrate language-conditioned masks (one compute knob: target keep fraction)
  calibrate_morphdrop.py              fragmentation-band masks from layer curves
  calibrate_angular_blockdrop.py      angular-distance contiguous-block baseline (Gromov et al., ICLR 2025), per language
  calibrate_global_angular_blockdrop.py   same baseline, one global multilingual block
  run_multilingual_mask_sweep.py      exhaustive / sampled sweep of decoder masks for every language
  evaluate_hf_seq2seq_zero_shot.py    zero-shot evaluation with layer-dropping policies (NLLB, M2M-100, mBART, mT5)
  evaluate_causal_mt_zero_shot.py     zero-shot evaluation for causal LMs
  prepare_zero_shot_*_checkpoints.py  set up raw checkpoints as policy folders
  plot_*.py                           figures (mask transfer, fragmentation retrieval, efficiency)
  cull_mt_baseline/                   CULL-MT-style greedy layer-selection baseline (adapted, no healing)
  reviewer_addons/                    extra metrics: xCOMET, MetricX-24, GEMBA-MQM, larger NLLB backbones
measure_stabilisation_depth.py    layer-curve and fragmentation analysis; writes layer_curves.tsv
run_zero_shot_seq2seq_inference.sh   end-to-end zero-shot runner (prepare, evaluate, plot)
```

**Naming.** The internal Python package is called `ladbc` and the method appears as `morphdrop` in
file names, flags and policy names (e.g. `morphdrop_premium`); this is the earlier name of FRAG-DROP.
The code is released as-is, so these names are unchanged.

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

## Notes

- Test data, model checkpoints and result files are not included. You supply parallel test files
  (tab-separated, e.g. FLORES-200 / JW300 splits) and download checkpoints from Hugging Face.
- Several scripts, `scripts/mask_sweep_languages.csv` and the per-folder READMEs use paths of the form
  `/content/drive/MyDrive/ladbc/...` (the Colab layout used during development). Override them with the
  corresponding arguments or environment variables, or edit the CSV.
- The documents mention a fine-tuning-time variant and an `evaluate.py` pipeline from the original
  working repository; those are not part of this release, which covers the training-free (zero-shot) path.
- Running the sweep and evaluation requires a GPU.

## Citation

A citation entry will be added once the paper is public.
