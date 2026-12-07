# Deviations from the Assignment 2 protocol

Every change to the experimental protocol of Assignment 2 (report Sections 1-3 and 7-10) is
recorded here, with the reason and its effect on the results. Additions that do not change any
existing result (new options, new scripts) are listed separately at the end.
Everyone adds their own entries; the paper summarises this file in Section 6.6.

## Changes to the protocol

### D1. Compute platform: Kaggle instead of Google Colab (24 Nov 2026)
- **What:** seeds 87, 1234 and 2027 of the main system and the frozen last-layer run (E2) ran on
  Kaggle (`notebooks/a3_main_runs_kaggle.ipynb`). Seeds 42 and 13 (Assignment 2) ran on Colab.
- **Why:** no Colab GPU could be assigned on 24 Nov 2026.
- **Effect:** same GPU type (Tesla T4) and the same code. Library versions differ: Colab used
  PyTorch 2.14.1 and Transformers 5.22.1, Kaggle PyTorch 2.11.0 and Transformers 5.20.2. Both are
  recorded in every `run_info.json`. Small numerical differences between platforms are possible and
  cannot be separated from seed variation with five seeds. The Stage A training data was identical
  on both platforms (672,420 lines, 35,692 removed, 2,193 training words; see `training_history.json`).

### D2. Synthetic set stored as `sentences.bin` on Kaggle (24 Nov 2026)
- **What:** `sentences.zip` was uploaded to a private Kaggle dataset under the name `sentences.bin`
  and unpacked by the notebook.
- **Why:** Kaggle unpacks uploaded zip files and rejects four file names that contain an apostrophe
  (for example `devil's bird.jsonl`).
- **Effect:** none. The file content is unchanged and all 2,347 word files were read. The code reads
  the word from the `lemma` field, not from the file name. `metadata.zip` is not read by any code
  and is not needed.

### D3. Runs started from a git clone (24 Nov 2026)
- **What:** the Assignment 3 runs were started from a fresh clone of the repository at commit
  `6278e43`, with no local changes (`uncommitted_changes: false` in `run_info.json`).
- **Why:** the Assignment 2 runs copied the code from a Drive zip, so their `run_info.json` has
  `"git": null`. Section 10.3 of Assignment 2 requires the commit of every reported number.
- **Effect:** the commit is known for every Assignment 3 run. Seeds 42 and 13 keep `git: null`;
  their code is the Assignment 2 code that `run_pipeline verify` still reproduces exactly.

### D4. Name of the frozen last-layer run (E2) (24 Nov 2026)
- **What:** E2 runs as `proposed_frozen_last` (`--name frozen_last --set training.enabled=false
  --set model.layer=-1`).
- **Why:** every frozen run is otherwise named `proposed_frozen`, and the summary keeps only the
  latest run of a name, so the Assignment 2 layer-8 run would have disappeared from the tables.
- **Effect:** both frozen runs appear in `results/summary/` (layer 8: `proposed_frozen`; last
  layer: `proposed_frozen_last`).

### D5. Seed 87: Stage A collapsed; kept in the results (24 Nov 2026)
- **What happened:** in the run of seed 87, Stage A lowered the pair AUC on the held-out synthetic
  words from 0.608 to 0.511 (chance level). The other four seeds raised it to 0.735-0.759. Its final
  Stage A loss was 0.073 (others 0.059-0.061), its Stage B losses stayed near 0.064 in every fold
  (others fall to about 0.025), and its Subtask 2 threshold reached 1.0 in five folds. The vectors of
  this run carry almost no sense information: 1b rho -0.238, APD rho 0.055.
- **Decision:** seed 87 stays in all five-seed results exactly as it ran. It is not replaced by
  another seed and not rerun, because choosing seeds after seeing their results would bias the
  mean. The collapse is reported as a finding about training stability.
- **Not done:** a rerun of the seed-87 Stage A (to tell a reproducible instability from a
  non-deterministic GPU effect) and a Stage A run with a sixth seed were prepared
  (`notebooks/a3_seed87_diagnosis_kaggle.ipynb`) but could not run before the deadline,
  because no Kaggle GPU became free. The cause of the collapse is therefore open.
- **Effect:** the standard deviations over seeds include this run. Under Assignment 2 the
  collapse was not caught because Stage A keeps its final weights by design (it only monitors
  the held-out AUC), while Stage B keeps its best epoch.

### D6. Stage A guard for the final configuration (24 Nov 2026)
- **What:** new key `training.stage_a_guard` (default `false`). With `true`, Stage A keeps its
  pre-training weights if training does not raise the pair AUC on the held-out synthetic words.
  It is switched on only in `configs/final.yaml`.
- **Why:** the official submission trains one model, so a collapse like seed 87 would decide the
  whole submission. The guard uses only held-out synthetic English words, never Swedish data.
- **Effect:** no reported result uses the guard (all runs have `stage_a_guard: false`). The default
  keeps the Stage A checkpoint key unchanged (pinned in `tests/test_final_config.py`).

### D7. Final configuration (E8) includes seed 87 (24 Nov 2026)
- **What:** `configs/final.yaml` fixes the Stage B epochs, t, m and tau to their medians over all
  50 folds of the five seeds (`python -m src.final_config`): 1 epoch, t = 0.2117, m = 30,
  tau = 0.7855. Per-fold values: `results/summary/final_config.json`.
- **Why:** the planned rule uses all five seeds; dropping one after seeing it would be a choice
  based on results.
- **Effect:** without seed 87 the medians are the same except tau (0.7814 instead of 0.7855).

### D8. GPU memory logged only on Kaggle (24 Nov 2026)
- **What:** peak GPU memory comes from `nvidia-smi`, logged every 5 s during the Kaggle runs
  (`results/compute/`). It was not logged for the Assignment 2 Colab runs.
- **Effect:** the compute table reports peak memory for E2 and seeds 87, 1234 and 2027 only
  (1.7 GiB frozen; 6.6-8.2 GiB fine-tuning).

## Additions (no existing result changes)

- **K-means clustering** (`clustering.method=kmeans`, K = 2-10 chosen by silhouette on the word's
  own vectors) for E4.
- **Pooling options** (`model.pooling` = `target_mean` | `first_subword` | `sentence_mean`) for E6.
  `sentence_mean` averages every real token, including the `<t>` `</t>` markers. A non-default
  pooling retrains Stage A.
- **JSD + APD combination** (`src/combine_change.py`) for E3: mean of the two percentile ranks per
  period pair, ranks taken over all 65 consecutive pairs (not only the 60 the scorer keeps).
- **Final configuration** script (`src/final_config.py`) and compute record (`results/compute/`).
- **Comparisons and subgroups over seeds** (`src/seed_stats.py`): `results/summary/seed_comparisons.csv` (see D11) and `subgroups_seed_mean.csv` (mean, min and max over seeds of each run's `subgroups.csv`). **Figures** (`src/make_figures.py`, reads only `results/summary/`) in `results/figures/`.
- **Reproducibility package** (3 Dec 2026): `REPRODUCE.md` (run order, expected outputs,
  data and split, where checkpoints and vectors are) and `requirements-lock.txt` (the package
  versions recorded in `run_info.json`). Documentation only; no code or result changes.

## Further entries

<!-- Add new deviations below in the same format (D9, D10, ...). -->

### D9. Training ablations (E5-E7) on seeds 1234 and 2027 instead of 42 and 13 (28 Nov 2026)
- **What:** the ten training ablations run with seeds 1234 and 2027
  (`notebooks/Ablations_seed1234_kaggle.ipynb`, `notebooks/Ablations_seed2027_kaggle.ipynb`).
  The work plan named seeds 42 and 13.
- **Why:** an ablation is compared with the main run of the same seed. Seeds 42 and 13 ran on
  Colab (PyTorch 2.14.1, Transformers 5.22.1); the ablations can only run on Kaggle (no Colab GPU,
  see D1). Seeds 1234 and 2027 ran on Kaggle (PyTorch 2.11.0, Transformers 5.20.2), so with them
  the ablation and its reference differ only in the ablated setting, not in the platform. The
  choice was made before any ablation was run, from the platform alone; seed 87 was not
  considered because the plan uses two of the healthy reference runs.
- **Effect:** seeds 42 and 13 have no training ablations. Cell 7 of each notebook checks that
  Kaggle reproduces the reference run's Stage A (the `abl_nospell` run has the same Stage A key).
- **Result of the check:** not bit-identical on either seed. Held-out synthetic pair AUC before
  Stage A 0.6036 in all runs; after Stage A, seed 1234: 0.7469 (main run) vs 0.7487
  (`abl_nospell`), difference 0.0018; seed 2027: 0.7358 vs 0.7350, difference 0.0007. All runs
  used the same environment (Python 3.13.16, PyTorch 2.11.0+cu130,
  Transformers 5.20.2, Tesla T4), and the code between commit `6278e43` (main runs) and
  `30965fb` (ablations) leaves the default settings unchanged (the new options are off by
  default; the default pooling mask is the same code moved into `pooling_mask`). The
  difference is therefore GPU run-to-run non-determinism that `training.deterministic: true`
  does not remove. It is about a tenth of the spread of this AUC over seeds (0.735-0.759);
  ablation differences of this size are not attributed to the ablated setting.

### D10. Two seeds for the training ablations, five for the others (28 Nov 2026)
- **What:** E5-E7 use two seeds; E3 and E4 (no training: they reuse saved predictions or
  vectors) use all five seeds. The Assignment 2 protocol planned five seeds for every ablation.
- **Why:** five seeds for E5-E7 would be 50 runs of about 40 minutes; the time before the
  deadline allowed 20 (decided in the work plan of 21 Nov 2026).
- **Effect:** the training ablations are compared on two seeds only; Section 8.1 treats
  them as indicative, and a difference counts only under the decision rule.

### D11. Decision rule over several seeds (28 Nov 2026)
- **What:** `src/seed_stats.py` applies the rule of Assignment 2 Section 10.2 ("applied to the
  scores averaged over seeds"). For 1a and Subtask 2 the per-word scores are averaged over the
  paired seeds and the exact sign-flip test is run on the 10 per-word differences. For 1b and
  APD, rho is one number over 60 period pairs and has no per-word score to average, so each seed
  is tested on its own (exact per-word swap test) and a difference counts only if every seed
  meets the rule. Systems without any random choice (majority, classical, pretrained, the
  frozen-encoder runs) are compared with every seed of the main system.
- **Why:** Assignment 2 did not say how to average rho over seeds.
- **Effect:** `results/summary/seed_comparisons.csv`; the single-seed tests in
  `comparisons.csv` are unchanged.

### D12. E4 re-clustering run on a laptop CPU from the saved vectors (29 Nov 2026)
- **What:** the E4 runs (`*_proposed_ft_syn_sv_kmeans_absolute_seed*` for all five seeds; the
  `nine_words`, `fixed` and `validation_bcubed` rules for seeds 13, 87, 1234 and 2027) ran with
  `python -m src.proposed recluster` on a Windows laptop (CPU; scipy 1.16.3, scikit-learn 1.6.1,
  as on Colab and Kaggle) from the `vectors/` folders of the five main runs (Kaggle output of
  the main-runs notebook; Assignment 2 Drive for seeds 42 and 13). The seed-42 rule runs are
  the Assignment 2 ones.
- **Check before use:** re-clustering each vectors folder with the default settings reproduced
  the main run's 1a, 1b and Subtask 2 scores exactly for all five seeds, and APD exactly for
  seeds 13, 42, 1234 and 2027. For seed 87 the APD values differ by at most 6e-8 (GPU vs CPU
  float rounding); because the collapsed seed-87 vectors give several almost-tied APD values,
  this swaps 6 of 65 ranks and moves APD rho from 0.055 to 0.056.
- **Effect:** E4 only changes the clusters, so its 1a and 1b comparisons are unaffected. Its
  APD differences for seed 87 (about 0.002) come from this rounding, not from the clustering;
  Section 8.1 reports no APD result for E4. The vectors are not stored in the repository
  (`.gitignore`); they stay on Kaggle and the Assignment 2 Drive.

### D13. Error categories: one usage rule amended before inspecting examples (30 Nov 2026)
- **What:** the error categories of Section 8.2 were written down in `ERROR_CATEGORIES.md`
  before any example was read, as the work plan requires. The usage-level rule of
  `over_split_dominant` was then changed once: the first version tagged "misplaced usages of the
  dominant sense"; it now tags the dominant-sense usages outside the cluster that holds most of
  them. The word-level rule and every threshold are unchanged.
- **Why:** a unit test on a synthetic word (`tests/test_error_analysis.py::test_over_split_dominant`)
  showed that the first version cannot detect the case it was written for: when the dominant
  sense is split into two clusters, both clusters have it as their majority sense, so none of
  its usages counts as misplaced. The change was made before any real example was inspected.
- **Effect:** only the `over_split_dominant` usage counts in `results/error_analysis/` and
  `results/tables/` (proposed system 149.0 usages per run on average, K-means 402.6). All other
  categories are as first written. A manual check of the automatic `ocr_damaged` tag (seed-42
  run, 11 usages, 2 real OCR errors) is reported in Section 8.2; that rule was not changed.

### D14. Model 2: frozen XL-LEXEME replaces Model 1 as the submitted system (7 Dec 2026)
- **What:** after the A3 evaluation, the submission moved from Model 1 (fine-tuned XLM-R base,
  `configs/final.yaml`) to Model 2 (`configs/m2_final.yaml`): frozen XL-LEXEME, raw spelling,
  agglomerative clustering with the setting chosen on the 9 non-test words by 1a.
- **Why:** Model 1 did not beat one cluster per word on 1a (0.716 vs 0.756) or frozen XLM-R on
  1b (0.208 vs 0.496). Model 2 scores 1a 0.815, 1b 0.556, Subtask 2 0.545 under the same split
  and scorer (`MODEL2.md`, `EXPERIMENTS.md`). All Model 1 results stay as reported.
- **Effect:** `configs/final.yaml` is kept for the record; `m2_final.yaml` is the submission.

### D15. XL-LEXEME loaded without the official wrapper (7 Dec 2026)
- **What:** the weights of `pierluigic/xl-lexeme` are loaded with plain transformers
  (`src/m2_encode.py`): `<t> </t>` markers, last layer, mean over the target's sub-words.
- **Why:** the `WordTransformer` package was not installed in the Model 2 environment.
- **Effect:** the vectors differ from A1's (A1 raw-spelling 1b 0.617 was not reproduced: the A1
  selection code on the new vectors gives 0.446 with the 'combined' objective). Model 2 numbers
  are reported from these vectors only.

### D16. Clustering setting chosen by 1a instead of the 'combined' objective (7 Dec 2026)
- **What:** Model 2 final picks the (threshold, min size) setting per fold by mean 1a F1 on the
  9 non-test words, instead of A1/A3's 'combined' objective (best 1b within 0.03 of one cluster).
- **Why:** 'combined' picks the best 1b on the 9 training words' ~54 period pairs, which does not
  carry over to the test word (Model 2.0: 1a 0.773, 1b 0.446). Choosing on 1a gives 0.815 / 0.556.
  The objective was compared on the dev words, so this is a dev-set choice; the frozen setting
  (80th percentile, m = 5) was the same in all 10 folds.

### D17. Open-weight LLM for Subtask 2 tried, not used (7 Dec 2026)
- **What:** every usage was scored with `Qwen/Qwen2.5-7B-Instruct` run locally
  (`src/m2_llm_local.py`, prompt v1): score = log P(YES) - log P(NO) for "is the target used
  in this sense?", threshold tuned on the 9 non-test words of each fold. All scores are stored
  in `results/llm_cache/`.
- **Why:** encoder-based variants did not beat the cosine-rank floor (0.545), and the cosine
  AUC is near or below chance on fru, förort, kvinna and skär.
- **Effect:** the LLM scored 0.453 (tuned) and 0.449 (zero-shot), and a cosine + LLM rank
  average at most 0.534, so the submission keeps the cosine rank (`method: rank`, 0.545).
  The LLM helps on kvinna, förort and herre but loses badly on suga, exportera and motiv.

### D18. Re-downloaded dev data differs in five skär sentences (8 Dec 2026)
- **What:** the dev.zip downloaded from Codabench on 8 Dec 2026 differs from the copy in `data/SV/`
  in 5 of 1,983 usages, all of *skär* (1896-1899). The new file crops 20-36 characters of earlier
  context so that the given offsets point at the target; our copy has the full sentence with offsets
  that the shared loader already repairs. Labels, definitions and all other usages are identical.
- **Effect:** none. Re-encoding the 5 sentences from the new file and re-running Model 2 changes the
  pooled cut from 0.38353 to 0.3836 and changes no cluster label and no Subtask 2 label, so all scores
  stay 0.815 / 0.556 / 0.545. `data/SV/` is kept unchanged so that the split fingerprint and every
  earlier run remain reproducible.

### D19. Subtask 2 rule changed to rank OR cluster (8 Dec 2026)
- **What:** Subtask 2 labels a usage 1 if it is in its word's top 20% by usage-definition cosine
  OR its Model 2 cluster has a mean cosine to the definition >= 0.8393 (both chosen on the 9
  non-test words, the same in all 10 folds). Dev macro F1 0.636 (was 0.545).
- **Why:** the error analysis showed the fixed 20% positive share fails words whose target
  sense is the dominant one (exportera, fru).
- **Caveat:** the rule was picked among seven label-free rules tried on the same ten words after
  seeing the error analysis, and its gain comes from two words (vs the rank rule: +0.091,
  p = 0.50). The cluster threshold is an absolute cosine value and may not transfer unchanged to
  other languages.
