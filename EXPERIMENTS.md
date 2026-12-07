# Model 2 experiment log

Branch `model2`, built on the A3 code (tag `a3-submission`). Model 1 results stay as
reported in A3; nothing here changes an A3 number.

## Set-up shared by every Model 2 run

- **Encoder:** `pierluigic/xl-lexeme`, frozen (nothing trained, no seeds, deterministic).
  Raw spelling, original case. Target wrapped in `<t> ... </t>` (already in the model's
  vocabulary); last layer, mean over the target's sub-words (markers excluded).
  Loaded with plain transformers (`src/m2_encode.py`), not the `WordTransformer` wrapper.
  Vectors: `vectors/xllex_raw.npz` (1,983 usages + 10 definitions, 23 min on CPU).
- **Split and scoring:** A3 nested leave-one-word-out (`data/splits/SV_splits.json`),
  official scorer through `src/evaluate.py`. Every choice for a test word is made on
  the other 9 words.
- **Subtask 2 and graded change:** the same in every run (usage-definition cosine,
  within-word rank, threshold tuned on the 9 non-test words; APD), so only the
  clustering differs between runs.
- **Comparison:** `src/m2_compare.py prev cand --target 1a|1b|2` prints per-word wins,
  pooled and within-era rho, the shuffle control, and a keep/reject verdict (target metric
  higher; wins on most words that differ, or both 1b rhos higher; no other metric down
  by more than 0.02).

## Clustering variants

| ID | Variant | Grid | Setting chosen |
|---|---|---|---|
| m2_0 | Model 2.0: A3 pretrained-baseline clustering on XL-LEXEME vectors | pooled distance percentiles {5,...,90} x min cluster size m {5,10,15,20,30} | per fold on 9 words, 'combined' (best 1b among settings within 0.03 of one-cluster 1a) |
| **m2_final** | **same as m2_0** | same | **per fold on 9 words, best mean 1a F1** |
| m2_c1 | C1 dominant + outlier clusters | own-distance cut p {10,20,30,50} x relative m {0.03,0.05,0.08} x separation {0.1,0.2,0.3} | per fold on 9 words, 'combined' |
| m2_c1_1a | C1, chosen on 1a | C1 grid | per fold on 9 words, 1a |
| m2_c2 | C2 APD agreement | one cluster, or own-distance cut x relative m | per word, best Spearman(JSD, APD) over its period pairs |
| m2_c1c2 | C1 grid chosen by APD agreement | one cluster + C1 grid | as C2 |
| m2_relm | per-word cut + relative m | own-distance cut x relative m | per fold on 9 words, 'combined' |

Graph clustering (C3) was not run: the gold senses are a dictionary-style inventory,
not DWUG usage graphs (TASK_NOTES.md).

## Run log

| Date | Run folder (results/runs/) | System | 1a | 1b | 1b within-era | S2 | vs m2_0 |
|---|---|---|---|---|---|---|---|
| 2026-12-07 | 20261207-150156_model2_m2_0_seed42 | m2_0 | 0.773 | 0.446 | 0.509 | 0.545 | reference |
| 2026-12-07 | 20261207-150245_model2_m2_c1_seed42 | m2_c1 | 0.670 | 0.192 | 0.120 | 0.545 | reject (1a 3 wins / 5 losses) |
| 2026-12-07 | 20261207-150302_model2_m2_c2_seed42 | m2_c2 | 0.536 | 0.069 | -0.056 | 0.545 | reject (1b lower) |
| 2026-12-07 | 20261207-150320_model2_m2_c1c2_seed42 | m2_c1c2 | 0.572 | 0.182 | 0.044 | 0.545 | reject (1b lower) |
| 2026-12-07 | 20261207-150339_model2_m2_c1_1a_seed42 | m2_c1_1a | 0.670 | 0.192 | 0.120 | 0.545 | reject (same choices as C1) |
| 2026-12-07 | 20261207-150356_model2_m2_relm_seed42 | m2_relm | 0.643 | -0.088 | -0.220 | 0.545 | reject (1a 2 / 7) |
| 2026-12-07 | 20261207-151211_model2_m2_final_seed42 | **m2_final** | **0.815** | **0.556** | **0.622** | **0.545** | **keep (1a 3 wins / 0 losses, 1b up)** |

Summary table: `results/summary/m2_step2.csv`. Verdict files: `compare_vs_*.json` in
the run folders.

## What the runs show

- **Per-word cuts hurt.** C1, C2 and the relative-m variant set the cut from each word's
  own distances. That fragments the dominant sense of near-monosemous words (fru, kvinna
  became 2 clusters) and makes cluster sizes incomparable across words, which breaks
  the pooled 1b ranking. APD agreement (C2) overfits: a word has only 4-9 period
  pairs, so the best-agreeing clustering is mostly noise (up to 8 clusters).
- **The pooled grid works for XL-LEXEME.** One distance scale for all words with
  m = 5 (chosen in all 10 folds) lets small senses survive. The "m = 30" problem was
  a Model 1 problem.
- **Choosing the setting on 1a helps both 1a and 1b.** The 'combined' objective picks
  the highest 1b on the 9 training words, which overfits to their ~54 period pairs; the
  1a objective is steadier and gives 0.815 / 0.556. This is m2_final.
- **Shuffle control.** Shuffling the labels across periods inside each word still gives
  1b 0.455 (m2_final), against 0.556 observed. So part of the 1b score comes from which
  words get more clusters, not from when senses change. Report both numbers.
- **A1 comparison.** A1 reported XL-LEXEME raw spelling 1a 0.742 / 1b 0.617 (single run,
  official wrapper). The A1 selection code on our vectors gives exactly our m2_0 numbers,
  so the difference is in the vectors (wrapper vs plain transformers pooling), not in the
  protocol. Report our numbers for Model 2; quote 0.617 only as the A1 result.

## Against the baselines (A3 tables)

| System | 1a | 1b | S2 |
|---|---|---|---|
| One cluster per word | 0.756 | 0.000 | 0.361 |
| Random | 0.314 | 0.104 | 0.441 |
| Classical (A1 baseline A) | 0.697 | 0.001 | 0.430 |
| Frozen XLM-R | 0.735 | 0.496 | 0.442 |
| Model 1 (5 seeds) | 0.716 | 0.208 | 0.465 |
| Model 2.0 | 0.773 | 0.446 | 0.545 |
| **Model 2 final** | **0.815** | **0.556** | **0.545** |

Model 2 final is above every baseline on all three metrics.

## Subtask 2 variants (Subtask 1 = Model 2 final in every run)

| Date | Run folder (results/runs/) | Method | S2 macro F1 |
|---|---|---|---|
| 2026-12-07 | 20261207-153508_model2_m2_final_s0_rank_seed42 | s0 cosine rank, threshold on 9 words (0.8 in all folds) | **0.545** |
| 2026-12-07 | 20261207-153529_model2_m2_final_s1_gmm_seed42 | s1 per-word 2-component mixture on cosine | 0.503 |
| 2026-12-07 | 20261207-153549_model2_m2_final_s2_cluster_seed42 | s2 usage rank + cluster mean rank | 0.515 |
| 2026-12-07 | 20261207-233803_model2_m2_final_s4_local_Qwen2.5-7B-Instruct_seed42 | s4 Qwen2.5-7B-Instruct logP(YES)-logP(NO), threshold on 9 words | 0.453 |
| 2026-12-07 | 20261207-233831_model2_m2_final_s4_local_zs_Qwen2.5-7B-Instruct_seed42 | s4 same scores, zero-shot score > 0 | 0.449 |

Per-word AUC, cosine vs LLM: dumpa 0.60/0.54, exportera 0.99/0.81, fru 0.48/0.39, fröken
0.81/0.67, förort 0.51/0.58, herre 0.79/0.85, kvinna 0.32/0.65, motiv 0.97/0.87, skär
0.50/0.53, suga 0.97/0.48. The LLM helps only where the cosine fails (kvinna, förort, herre).
Averaging the two within-word ranks (cosine weight 0.25 / 0.5 / 0.75, threshold on 9 words)
gives 0.497 / 0.534 / 0.526, still below 0.545.

| 2026-12-08 | 20261208-003507_model2_m2_final_s5_rank_or_cluster_seed42 | **s5 s0 OR cluster-mean cosine >= t (rank 0.8, t 0.8393 in 10/10 folds)** | **0.636** |

Label-free positive-rate rules, each tuned per fold on the 9 non-test words (local macro F1):
absolute cosine 0.591, s5 rank OR cluster 0.636, cosine minus word max 0.629 (kvinna 0.46 -> 0.24),
cluster-mean cosine alone 0.501, within-word z-score 0.498. s5 changes only exportera (0.238 -> 0.934)
and fru (0.256 -> 0.472). Paired tests: s5 is significantly above every baseline and all 5 Model 1
seeds on Subtask 2; vs s0 +0.091, p = 0.50 (two words). **Subtask 2 = s5 from now on.**

Per-word AUC of the usage-definition cosine (XL-LEXEME): exportera 0.99, motiv 0.97, suga 0.97,
fröken 0.81, herre 0.79, dumpa 0.60, förort 0.52, skär 0.50, fru 0.48, kvinna 0.32. Gold positive
rates range from 0.057 (fröken) to 0.946 (exportera). No threshold on this score can fix the
words whose AUC is at or below 0.5: their senses differ in pragmatics. The LLM run above was the attempt to fix
this; it did not beat the cosine rank overall.

## Frozen predictor and checks (src/m2_predict.py, configs/m2_final.yaml)

- **Dev check:** the predictor with the frozen settings and no gold labels reproduces the dev
  scores exactly: 1a 0.815, 1b 0.556, Subtask 2 (rank fallback) 0.545.
- **Official format check:** `src.scoring.validate_submission` on the SV zip: no problems.
- **English smoke test:** 2 toy words (bank, mouse), 6 usages each, 4 periods. The pipeline runs
  and writes valid EN files. With m = 5 each toy word stays one cluster (3 usages per sense);
  with m = 2 the vectors split both words perfectly into their two senses, so the encoder works
  for English. Real test words have about 100-300 usages, as in the dev data.
