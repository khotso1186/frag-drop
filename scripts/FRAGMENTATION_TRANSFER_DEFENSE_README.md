# Fragmentation-transfer defensive validation

This addition produces one compact three-panel ACL figure designed to answer the
main reviewer concern about whether source-side fragmentation is an informative
mask-transfer feature rather than an arbitrary correlate.

## Panels

1. **Retrieval controls:** leave-one-language-out mean retention loss for nearest
   fragmentation versus every available control: random donor, globally best mask,
   nearest source-token/word length, nearest vocabulary coverage, same script, and
   same family.
2. **Paired gains:** evaluation-language-level improvement of nearest fragmentation
   over the strongest non-fragmentation control, avoiding conclusions based only on
   an overall average.
3. **Adjusted association:** the relationship between fragmentation distance and
   transfer degradation after residualizing available confounders.

The eight languages used in the main paper table are excluded by default from
both donor and evaluation roles:
`sat_Olck,tzm_Tfng,mal_Mlym,pol_Latn,fin_Latn,cat_Latn,hat_Latn,ind_Latn`.

## Minimum input columns

The script accepts aliases, but the recommended schema is:

- `eval_lang`
- `donor_lang`
- `mask`
- `chrf` (or another transferred score)
- `full_score`
- `eval_frag`
- `donor_frag`

For the strongest graph, additionally include paired evaluation/donor columns:

- `eval_tokens`, `donor_tokens`
- `eval_words`, `donor_words`
- `eval_vocab`, `donor_vocab`
- `eval_script`, `donor_script`
- `eval_family`, `donor_family`
- `donor_cal_retention`

## Colab command

```bash
%cd /content/drive/MyDrive/ladbc
!bash scripts/run_fragmentation_transfer_defense_colab.sh
```

## Outputs

- `fragmentation_transfer_defensive_validation.pdf`
- `fragmentation_transfer_defensive_validation.png`
- `retrieval_method_language_results.tsv`
- `retrieval_method_summary.tsv`
- `fragmentation_paired_gains.tsv`
- `fragmentation_transfer_defense_report.json`

The script never labels fragmentation as causal or optimal. It tests the narrower,
defensible claim that nearest-fragmentation retrieval is informative, competitive
with plausible alternatives, and retains an association after available controls.
