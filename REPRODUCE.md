# Reproducing the Assignment 3 paper

This file is the reproducibility package for the SenseShift Assignment 3 paper (SemEval-2027
Task 3, Swedish). It gives the run order, what each step should print or write, the package
versions, the data and split, and where the large files are.

All results are local: nested leave-one-word-out (LOWO) on the 10 labelled Swedish development
words. The hidden test data is released on 10 January 2027, after the Assignment 3 deadline, so
no official test score exists yet.

## 0. Environment

- Python 3.12 or newer, 64-bit. The GPU runs used Python 3.13.16 on a Tesla T4 (Kaggle and Colab).
- `requirements.txt` has the minimum versions. `requirements-lock.txt` pins the versions the
  reported runs used, and lists the three run environments and which runs used each.
- Every run folder records its own environment, git commit and data fingerprint in
  `results/runs/<run>/run_info.json`.

```bash
git clone <repository URL> SenseShift
cd SenseShift
pip install -r requirements.txt          # or: pip install -r requirements-lock.txt
```

Steps 1-6 need no GPU and no model download. A CPU build of PyTorch is enough; `transformers`
is only needed for step 7.

## 1. Data and split

| What | Where | In git |
|---|---|---|
| Swedish dev data (usages, definitions, gold for 1a/1b and 2) | `data/SV/` | yes |
| Nested LOWO split: per fold 1 test, 1 validation, 8 training words | `data/splits/SV_splits.json` | yes |
| Synthetic English training set (Stage A only) | `data/external/synthetic_en/` | no, see `data/external/README.md` |

- The official source of the dev data is the Codabench competition
  (https://www.codabench.org/competitions/17510/, `dev.zip`). The copy in `data/SV/` is the final
  dev release of 5 Oct 2026.
- The split is fixed and must not be edited. `python -m src.splits` checks it against a
  fingerprint of the data; `tests/test_data_pipeline.py` checks it too.
- Models read the repaired offsets (`model_start` / `model_end`); five *skär* offsets in the
  gold data are wrong and are fixed by `data_loader.py`.
- The synthetic English set is needed only to retrain the encoder (step 7). Download
  `sentences.zip` from Codabench into `data/external/synthetic_en/` and unzip it there.

## 2. Tests

```bash
python -m pytest tests -q
```

Expected: `70 passed` with PyTorch installed (64 passed, 6 skipped without it). No test
downloads a model. About 2 minutes on a laptop CPU.

## 3. Re-score every run from its saved predictions

```bash
python -m src.run_pipeline verify
```

Re-scores the official-format prediction files of all 67 folders in `results/runs/` with
`src/evaluate.py` and compares every number with the saved `scores.json`.
Expected: one `OK` line per folder, no `FAIL`, and the last line
`Every run folder is reproduced exactly from its saved predictions.` About 20-30 minutes on a
laptop CPU (the bootstrap intervals are recomputed).

## 4. Summary tables and paired tests

```bash
python -m src.run_pipeline report
```

Writes `results/summary/` (`summary.csv`, `summary.md`, `comparisons.csv`,
`seed_comparisons.csv`, `subgroups_seed_mean.csv`, `runs.json`). It runs every paired test with
its bootstrap, so it can take more than an hour on a laptop CPU. Expected main rows
(mean ± sd over seeds 13, 42, 87, 1234, 2027, or one seed with a 95% interval):

| system | 1a BCubed F1 | 1b Spearman | 2 macro F1 | APD (local) |
|---|---|---|---|---|
| `proposed_ft_syn_sv` (proposed system) | 0.716 ± 0.022 | 0.208 ± 0.280 | 0.465 ± 0.055 | 0.523 ± 0.267 |
| `baseline_majority` (one cluster per word) | 0.756 | 0.000 | 0.361 | - |
| `baseline_pretrained_frozen_xlmr` (layer 8) | 0.735 | 0.496 | 0.442 | 0.614 |
| `baseline_classical` | 0.697 | 0.001 | 0.430 | - |
| `baseline_random` | 0.314 ± 0.002 | 0.104 ± 0.124 | 0.441 ± 0.005 | 0.019 ± 0.107 |

`git status` should show no change after this step: the committed `results/summary/` is the
output of this command.

## 5. Figures

```bash
python -m src.make_figures
```

Reads only `results/summary/` and writes four figures (PDF and PNG) to `results/figures/`:
main results with intervals, seed-to-seed variation, the 1a vs 1b trade-off, ablation effects.
The image files are not byte-identical to the committed ones (`git status` shows them as
modified: the matplotlib version and the PDF creation time differ), but they plot the same
values, because `results/summary/` is unchanged. Use `git checkout results/figures` to drop them.

## 6. Error analysis and tables

```bash
python -m src.error_analysis tag
python -m src.tables
```

- `error_analysis tag` applies the categories of `ERROR_CATEGORIES.md` to every run and writes
  `results/error_analysis/error_counts.csv`, `error_counts_seed_mean.csv`, `error_examples.csv`
  and the per-usage, per-word and per-pair files of seed 42 (`main_seed42_*.csv`).
- `tables` writes `results/tables/efficiency.csv`, `subgroups.csv`, `subgroup_errors.csv` and
  `error_counts.csv`. `--latex DIR` also writes LaTeX versions to a folder outside the repo.

Both read only committed files, so the CSVs come out identical to the committed ones.

## 7. Re-running the experiments (GPU)

Not needed to check the paper: steps 3-6 rebuild every reported number from the committed
predictions. To retrain, use a T4-class GPU and a fresh git clone, so that `run_info.json`
records the commit.

| What | Command | Time on a T4 |
|---|---|---|
| Baselines | `python -m src.baselines --which simple classical pretrained` | about 10 min |
| Proposed system, one seed | `python -m src.proposed run --set seed=<seed>` | about 38 min |
| Frozen encoder (layer 8 / last layer) | `python -m src.proposed run --set training.enabled=false` (add `--name frozen_last --set model.layer=-1` for E2) | about 1 min |
| Clustering ablations (E4) on saved vectors | `python -m src.proposed recluster --run <run folder> --set clustering.method=kmeans` | about 1 min |
| JSD / APD combination (E3) | `python -m src.combine_change --run <run folder> --mode both` | seconds |
| Final configuration (E8) | `python -m src.final_config` writes `configs/final.yaml` | seconds |
| Everything | `python -m src.run_pipeline run --systems baselines proposed frozen --seeds 42 13 87 1234 2027` | about 3.5 GPU hours (5 × 38 min plus baselines) |

Times are from `results/compute/compute.csv` (37.9 ± 2.7 GPU minutes per run of the proposed
system). The notebooks that produced the runs are in `notebooks/`: `proposed_model.ipynb` and
`baselines.ipynb` (Colab, Assignment 2), `a3_main_runs_kaggle.ipynb`,
`Ablations_seed1234_kaggle.ipynb` and `Ablations_seed2027_kaggle.ipynb` (Kaggle, Assignment 3).
Kaggle runs pass `--set output.results_dir=... --set output.checkpoints_dir=...`; the exact
command of every run is in its `run_info.json`. Copy new run folders into
`results/runs/`, then run steps 3-6 again.

Retraining will not give bit-identical vectors: the GPU kernels, the platform and the library
versions differ between Colab and Kaggle (`DEVIATIONS.md`, D1), and seed 87 collapsed in Stage A
(D5). Expect the means to move within the seed-to-seed spread.

## 8. Checkpoints and vectors (not in git)

| File | Size | Where it is |
|---|---|---|
| Fine-tuned encoder checkpoints (`checkpoints/`) | about 1.1 GB each (XLM-R base, 278M parameters, fp32) | written to the temporary disk of the Kaggle/Colab session (for example `/tmp/kg/checkpoints` in `run_info.json`), which is deleted when the session ends |
| Usage vectors (`results/runs/<run>/vectors/`), needed for `recluster` and E3/E4 | excluded by `.gitignore` | Kaggle runs: Output of the private Kaggle main-runs notebook; seeds 42 and 13: the private Assignment 2 Google Drive |
| Synthetic English set | about 670,000 sentences | Codabench (organisers' licence); not redistributed |

Why they are not shared: one checkpoint is over GitHub's 100 MB file limit, and a full run
writes one per fold; the vectors sit on private team accounts; the synthetic set belongs to the
organisers. None of them is needed to check a reported number, because every number is
recomputed from the committed prediction files (steps 3-6). The vectors can be regenerated with
the commands in step 7.

## 9. Where each number in the paper comes from

| Paper | File |
|---|---|
| Results tables and paired tests (Section 7) | `results/summary/summary.csv`, `comparisons.csv`, `seed_comparisons.csv` |
| Figures | `results/figures/` |
| Ablation analysis (Section 8.1) | `results/summary/summary.csv` (`proposed_abl_*`, `*_changeboth`, `*_kmeans_absolute`, ...) |
| Error analysis (Section 8.2) | `results/error_analysis/error_counts_seed_mean.csv`, `error_examples.csv`, `results/tables/subgroup_errors.csv` |
| Comparison and efficiency (Section 9) | `results/tables/efficiency.csv`, `results/compute/compute.csv` |
| Protocol changes | `DEVIATIONS.md` |
| Error categories (written before looking at examples) | `ERROR_CATEGORIES.md` |

All numbers are rounded to three decimals.

## 10. Model 2 (final system)

Model 2 is the frozen XL-LEXEME encoder with pooled sense clustering (details: `MODEL2.md`;
every run and variant: `EXPERIMENTS.md`). It trains nothing and needs no GPU. Steps 1-2 above
(data, split, tests) apply unchanged; the tests then include the Model 2 tests
(`tests/test_model2.py`).

```bash
python -m src.model2 --systems m2_final     # about 1 minute on a CPU
python -m src.m2_subtask2 --systems s5_rank_or_cluster
```

- The XL-LEXEME vectors are committed (`vectors/xllex_raw.npz`), so no model download is
  needed. To rebuild them: `python -m src.m2_encode` (downloads `pierluigic/xl-lexeme`,
  about 23 minutes on a laptop CPU).
- Expected scores (official scorer, nested leave-one-word-out): 1a **0.815**, 1b **0.556**,
  Subtask 2 **0.636** (run folders `results/runs/*_model2_m2_final_seed42` and
  `*_model2_m2_final_s5_rank_or_cluster_seed42`).
- Paired tests of Model 2 against any other run:
  `python -m src.evaluate compare <Model 2 run>/scores.json <other run>/scores.json --metric 1a`
  (also `1b`, `2`).
- Frozen submission configuration: `configs/m2_final.yaml`. Predictor for new data without
  labels: `python -m src.m2_predict --data <test data dir> --language <LANG> --out submissions/<LANG>`.
  On the dev data it reproduces 0.815 / 0.556 / 0.636 without gold labels.
- The optional open-weight LLM run (Qwen2.5-7B-Instruct, not used in the final system) needs a
  GPU; its scores are cached in `results/llm_cache/`, so its table rows can be checked without one.

## 11. Submitted version

| Tag | What it is |
|---|---|
| `a3-final` | The version that goes with the submitted Assignment 3 paper (Model 1 and Model 2) |
| `a3-submission` | Model 1 only, as handed in on 3 Dec 2026 (kept for reference) |
| `m2-final` | First complete Model 2 (before the final Subtask 2 rule) |

```bash
git checkout a3-final
```
