# Model 2: frozen XL-LEXEME with per-word sense clustering

Model 1 (fine-tuned XLM-R base, A2/A3) did not beat one cluster per word on 1a or the
frozen pretrained baseline on 1b, and Subtask 2 was near random. The A3 error analysis
put the blame on the clustering step and the single Subtask 2 threshold, not mainly on
the encoder. Model 2 therefore starts from frozen XL-LEXEME, the strongest system in A1,
and works on the clustering. Frozen means deterministic: no seeds, no collapse.

## Results (Swedish dev, A3 nested leave-one-word-out, official scorer)

| System | 1a B3 F1 | 1b rho | 1b within-era | S2 macro F1 |
|---|---|---|---|---|
| One cluster per word | 0.756 | 0.000 | - | 0.361 |
| Frozen XLM-R (A3 pretrained baseline) | 0.735 | 0.496 | 0.502 | 0.442 |
| Model 1 (5 seeds) | 0.716 | 0.208 | - | 0.465 |
| Model 2.0 (XL-LEXEME + A3 clustering) | 0.773 | 0.446 | 0.509 | 0.545 |
| **Model 2 final** | **0.815** | **0.556** | **0.622** | **0.636** |

Run folder: `results/runs/20261207-151211_model2_m2_final_seed42/` (predictions in the
official format, `scores.json`, `per_word.csv`, `clusters_per_usage.csv` with the cluster
of every usage, `selection.json` with the setting chosen for each test word).
All runs and what they show: `EXPERIMENTS.md`.

## Method

1. **Encoder.** Frozen `pierluigic/xl-lexeme` (XLM-R large trained on WiC), raw spelling
   and original case, target marked with `<t> </t>`, mean of the target's sub-words in the
   last layer (`src/m2_encode.py` -> `vectors/xllex_raw.npz`).
2. **Clustering.** Average-linkage agglomerative clustering on cosine distance for each
   word. Cut thresholds are percentiles of the pooled within-word distances of all words
   (one distance scale for all words); clusters smaller than m join the nearest large
   cluster. The (threshold, m) setting for each test word is the one with the best mean
   1a BCubed F1 on the other 9 words. In all 10 folds m = 5, so small senses survive.
3. **Change (1b).** JSD between the cluster distributions of consecutive periods
   (computed by the official scorer from the 1a labels).
4. **Subtask 2.** XL-LEXEME cosine between the usage and the definition (as a pseudo-usage
   "word: definition"), ranked within each word. A usage is 1 if it is in the top 20% of its
   word OR its Model 2 cluster has a mean cosine to the definition >= 0.8393, so a whole
   cluster that matches the definition is positive (fixes exportera 0.24 -> 0.93, fru 0.26 ->
   0.47; no other word changes). Both thresholds chosen on the 9 non-test words, same in all
   10 folds. Dev 0.636 (rank alone 0.545). Rejected: per-word mixture 0.503, cluster smoothing
   0.515, absolute cosine 0.591, relative to word max 0.629 (hurts kvinna), open-weight LLM
   (Qwen2.5-7B-Instruct) 0.453 / 0.449, cosine + LLM 0.534.

Five other clustering variants were tried and rejected (per-word cuts, dominant +
outlier clusters, APD-agreement selection); see `EXPERIMENTS.md`.

## Reproduce

```
python -m src.m2_encode                       # vectors/xllex_raw.npz (already in the repo)
python -m src.model2 --systems m2_final       # about 1 minute
python -m src.model2                          # all variants
python -m src.m2_compare results/runs/20261207-150156_model2_m2_0_seed42 results/runs/20261207-151211_model2_m2_final_seed42 --target 1a
```

## Submission (frozen: `configs/m2_final.yaml`)

All settings were the same in all 10 folds: cut at the 80th percentile of the pooled
within-word distances, min cluster size 5, Subtask 2 rank 0.8 OR cluster-mean cosine >= 0.8393.
No GPU is needed.

```
python -m src.m2_predict --data <test data dir> --language EN --out submissions/EN
```

This writes `EN_subtask1.jsonl`, `EN_subtask2.jsonl` and `EN_submission.zip` for Codabench.
On the dev data, the predictor reproduces 0.815 / 0.556 / 0.636 with no gold labels, and the
official format check passes.

## Subtask 2 with an open-weight LLM on a GPU (tried, not used)

`src/m2_llm_local.py` runs Qwen2.5-Instruct locally: one forward pass per usage, score =
log P(YES) - log P(NO), cached in `results/llm_cache/`. Open-weight systems are the ones that
compete for the task prize. GPU with 16 GB or more: `Qwen/Qwen2.5-7B-Instruct` (default);
8-12 GB: `--model Qwen/Qwen2.5-3B-Instruct`.

```
python -m src.m2_llm_local                       # writes results/llm_cache/Qwen__Qwen2.5-7B-Instruct.jsonl
python -m src.m2_subtask2 --systems s4_local s4_local_zs
```

`s4_local` tunes the score threshold on the 9 non-test words (0.453); `s4_local_zs` uses
score > 0 (0.449). Both are below the cosine rank (0.545), so the LLM is not used. The 7B run took 14 minutes on a 6 GB laptop GPU (RTX 4050, part of the model
offloaded to CPU). On Windows with the newest `transformers`, hub kernels are switched off
(`USE_HUB_KERNELS=NO`, set by the script) because they need `triton`.

## Optional checks

- **Synthetic English outside check** (1a on 100 held-out synthetic words; needs the
  Codabench synthetic set in `data/external/synthetic_en`):
  `python -m src.m2_outside --m2_0 results/runs/20261207-150156_model2_m2_0_seed42 --final results/runs/20261207-151211_model2_m2_final_seed42`
- **Official XL-LEXEME wrapper** (`WordTransformer`): A1 used it; its pooling may give
  different vectors. Not used here.
- **Current dev data:** after unzipping the new dev.zip to a separate folder, check it
  matches the split:
  `python -c "from src.splits import load_splits; load_splits('data/splits/SV_splits.json', data_dir='<new folder>'); print('data OK')"`
