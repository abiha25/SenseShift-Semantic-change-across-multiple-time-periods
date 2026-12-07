# Handoff: Person A (Steps 1-2) -> Person B (Step 3)

Date: 7 Dec 2026. Branch `model2`. Tags: `m2-rules` (rules before any run),
`m2-floor` and `m2-s1` (this hand-over).

## What you get

| Item | Where |
|---|---|
| Rules, grids, run log, rule-1 diagnosis, decision D3 | `EXPERIMENTS.md` |
| Rules research (R1, R1b, R2, R5), data warning, email draft | `RULES_NOTES.md` |
| Frozen XL-LEXEME vectors (raw spelling, original case), 1,983 usages + 10 definitions | `vectors/xllex_raw.npz` (`src/m2_encode.py`, 23 min on CPU) |
| Model 2 runner (Model 2.0 + 6 clustering variants) | `src/model2.py` |
| Keep/reject rule 3 | `src/m2_compare.py prev cand --target 1a|1b|2` |
| Outside check (rule 4) | `src/m2_outside.py` (needs synthetic English) |
| Chosen clustering, per-word cluster files for all 10 words | `results/runs/20261207-150156_model2_m2_0_seed42/` (`clusters_per_usage.csv`, `SV_subtask1.jsonl`, `selection.json`) |
| Model 2 Step 2 scores | `results/summary/m2_step2.csv` |

## Scores (A3 nested LOWO, official scorer, deterministic)

| System | 1a B3 F1 | 1b rho | 1b within-era | S2 macro F1 |
|---|---|---|---|---|
| One cluster per word (bar) | 0.756 | 0.000 | - | 0.361 |
| Frozen XLM-R (A3 pretrained baseline, bar for 1b) | 0.735 | 0.496 | 0.502 | 0.442 |
| Model 1 (A3, 5 seeds) | 0.716 | 0.208 | - | 0.465 |
| **Model 2.0 = hand-over** | **0.773** | **0.446** | **0.509** | **0.545** |

Model 2.0 beats one cluster on 1a and Model 1 on all three metrics, and its Subtask 2 floor
(0.545, cosine rank threshold) is already above Model 1. It is **below frozen XLM-R on 1b**
(0.446 vs 0.496). APD graded rho from the same vectors is 0.669, so the change signal is in
the vectors; the clusters lose part of it (same story as Model 1, smaller gap).

## Half-page note: what was tried and why it was kept or rejected

Five clustering variants were fixed in `EXPERIMENTS.md` before any real run and compared
with Model 2.0 under rule 3. All were rejected, by wide margins:

- **C1 dominant + outlier** (1a 0.670): the per-word cut at the word's own distance
  percentiles fragments the dominant sense, and the separation test lets a second cluster
  through on nearly every word, so near-monosemous words (fru, kvinna) became 2 clusters.
- **C4 = C1 chosen on 1a only**: picked the same settings as C1, so the same result.
- **C2 APD agreement** (1a 0.536, 1b 0.069): with 4-9 period pairs per word, the best
  agreeing clustering is noise; it over-splits (up to 8 clusters) and even 1b falls.
  This is the overfitting the plan warned about.
- **C1+C2** (1a 0.572): same problem.
- **C5 per-word cut + relative m** (1b -0.088): per-word percentile cuts are not comparable
  across words, which destroys the pooled 1b ranking.

Lesson: the A3 pooled-threshold grid with absolute m chosen on 9 words already gives
XL-LEXEME a good cut (m = 5 chosen in all 10 folds, so "m = 30" was a Model 1 problem, not a
problem here). Per-word cuts from a word's own distances hurt because the pooled 1b ranking
needs one shared distance scale. **Decision D3: Model 2.0 clustering** (rule 6).

Rule 1 diagnosis: the A1 code on the same vectors reproduces 0.773 / 0.446 exactly, so the
gap to A1's 0.617 is in the vectors (A1 used the official wrapper), not in the protocol.
Do not quote 0.617 for Model 2. Diagnostic only, not used: objective '1a' would give
0.815 / 0.556 on these vectors. Changing the objective after seeing this would break the
rules, so it is noted for the report only.

## Open items

| # | Item | Owner | How |
|---|---|---|---|
| 1 | Email Dr. Fatima (D1 paid LLM in A3, D7 deadline, Model 2 inside A3) | A | Draft in `RULES_NOTES.md` |
| 2 | Outside check (rule 4) | A | Download synthetic English, then `python -m src.m2_outside --m2_0 results/runs/20261207-150156_model2_m2_0_seed42 --c1 results/runs/20261207-150245_model2_m2_c1_seed42` |
| 3 | Official WordTransformer wrapper: try it and re-encode; if its 1b is higher, it is a pooling change that goes through rule 3 against Model 2.0 | A or B | `pip install git+https://github.com/pierluigic/xl-lexeme.git`, then adapt `src/m2_encode.py` |
| 4 | Seed-87 Stage A rerun (about 8 min, GPU) | A | `notebooks/a3_person1_seed87_diagnosis_kaggle.ipynb` on Kaggle |
| 5 | Re-download dev.zip (FAQ: old link until 2 Dec) and verify the split fingerprint | B | `RULES_NOTES.md`, data warning |
| 6 | R4 reading (Periti and Tahmasebi 2024; Montariol et al. 2021) | A | for the report; no run depends on it now |

## For Person B (Step 3)

- Subtask 2 floor to beat: **0.545** (XL-LEXEME cosine, within-word rank, threshold on
  9 words), not only Model 1's 0.465. S1/S2/S3 start from the same vectors file.
- The task allows proprietary LLMs and API use (RULES_NOTES R1), but an LLM system is
  listed as closed unless the model is open-weight (prize is open-weight only).
- Start with: `python -m src.m2_compare results/runs/20261207-150156_model2_m2_0_seed42 results/runs/20261207-150245_model2_m2_c1_seed42 --target 1a`
