# Model 2 experiments: rules written before any Model 2 run

Written 7 Dec 2026 on branch `model2` (from tag `a3-submission`), committed and
tagged `m2-rules` **before** the first Model 2 run. Model 1 results stay as
reported in A3; nothing here changes an A3 number.

## Rules (plan Section 5)

1. **Floor first.** Re-run frozen XL-LEXEME (raw spelling, original case) under the
   A3 nested split and the official scorer = **Model 2.0**. Expected about 1a 0.74 /
   1b 0.62 (A1, single run, A1 protocol). If it is far off (more than 0.05 on either),
   stop and find out why before Step 2.
2. **Bars to clear.** One cluster per word 1a 0.756; frozen XLM-R 1b 0.496; Model 1
   Subtask 2 0.465; random Subtask 2 0.441. Model 2.0 is added to the A3 tables as a
   baseline.
3. **Keep rule** (`src/m2_compare.py`). A change is kept only if, against the previous
   step:
   - its target metric mean is higher, and
   - 1a / Subtask 2: it wins on at least 60% of the words where the two runs differ
     (|diff| >= 0.001, at least 3 such words; with no ties this is "6 of 10 words").
     Ties are common on 1a because many words stay one cluster in both runs; this
     tie rule is fixed here, before any run;
   - 1b: both pooled and within-era Spearman rho are higher;
   - no other official metric (1a, 1b, 2) drops by more than 0.02.
4. **Outside check.** Every clustering change is also scored on 100 held-out
   synthetic English words (1a only). A change that wins on Swedish and loses outside
   is rejected. *Status: the synthetic set is not on this machine
   (`data/external/README.md`: Codabench download). Pending, see HANDOFF.md.*
5. **Limited tries.** At most 6 clustering variants and 3 Subtask 2 variants reach
   the full LOWO run. Every run, including failures, gets a dated row below.
6. **Fallback.** If no change passes: Model 2.0 for Subtask 1 and the better of S1/S2
   for Subtask 2.
7. **Freeze before 10 Jan** (tag `m2-submission`).

The A3 significance rule (CI excludes 0 and p < 0.05) is still reported, but with
10 words it can almost never pass; rule 3 is used for engineering decisions.

## Fixed set-up for every Model 2 run

- Encoder: `pierluigic/xl-lexeme`, frozen; raw spelling, original case; target in
  `<t> ... </t>`; last layer, mean over the target's sub-words (markers excluded).
  The official `WordTransformer` wrapper was not installed here (the install was not
  run in this environment; see HANDOFF.md, open item). The same weights are loaded
  with plain transformers (`src/m2_encode.py`): A1-style target-mean pooling. Vectors:
  `vectors/xllex_raw.npz` (all runs read these; deterministic, no seeds).
- Split `data/splits/SV_splits.json` (A3 nested LOWO); official scorer via
  `src/evaluate.py`.
- Subtask 2 and graded change are the same in every clustering run (XL-LEXEME
  usage-definition cosine, within-word rank, threshold tuned on the 9 non-test
  words; APD), so the clustering is the only thing that changes. Subtask 2
  variants are Step 3 (Person B).

## Clustering variants (grids fixed now; code `src/model2.py`)

| ID | Variant | Grid | How the setting is chosen | Target (rule 3) | Compared with |
|---|---|---|---|---|---|
| m2_0 | Model 2.0: A3 pretrained-baseline clustering on XL-LEXEME vectors | pooled distance percentiles {5,10,15,20,30,40,50,60,70,80,90} x absolute m {5,10,15,20,30} | per fold on the 9 non-test words, 'combined' (A1/A3) | floor | bars (rule 2) |
| m2_c1 | C1 dominant + outlier | own-distance cut percentile p {10,20,30,50} x relative m r {0.03,0.05,0.08} (m = max(3, ceil(r n))) x separation delta {0.10,0.20,0.30} | per fold on the 9 non-test words, 'combined' | 1a | m2_0 |
| m2_c2 | C2 APD agreement | one cluster, or own-distance cut p {5,10,20,30,40,50} x relative m r {0.03,0.05,0.10,0.15} | per word, highest Spearman(JSD per pair, APD per pair); ties: fewer clusters | 1b | m2_0 |
| m2_c1c2 | C1 grid chosen by APD agreement | one cluster + the C1 grid | as C2 | 1b | m2_0 |

C1 separation: a non-dominant cluster C (size >= m) is kept if
(mean distance C-to-dominant - mean distance within C) / mean distance of the word >= delta.
Usages of dropped clusters go to the nearest kept centroid. The dominant cluster is never split.

| m2_c1_1a | C4: C1 chosen on 1a only | the C1 grid | per fold on the 9 non-test words, objective '1a' | 1a | m2_0 |
| m2_relm | C5: per-word cut + relative m alone (A3 merge rule otherwise; isolates the "absolute m = 30" fix) | own-distance cut p {5,10,20,30,40,50} x relative m r {0.03,0.05,0.10,0.15} | per fold on the 9 non-test words, 'combined' | 1a | m2_0 |

C4 and C5 were added on 7 Dec 2026 after the code test on random vectors and
**before** the first run on real XL-LEXEME vectors. That makes 6 clustering variants,
the maximum (rule 5); no more clustering variants reach the full LOWO run.

C3 (graph clustering) is not run: R2 shows the gold is a dictionary-style inventory,
not DWUG usage graphs (RULES_NOTES.md).

**Choice (D3).** Among variants that pass rule 3 against Model 2.0, take the one with
the highest mean of (1a, 1b). If none passes, Model 2.0 clustering is the hand-over.

## Run log

| Date | Run folder | System | 1a | 1b | 1b within-era | S2 | Rule 3 verdict | Note |
|---|---|---|---|---|---|---|---|---|
| 2026-12-07 | 20261207-150156_model2_m2_0_seed42 | m2_0 (Model 2.0, floor) | 0.773 | 0.446 | 0.509 | 0.545 | floor | 1a above one cluster (0.756); 1b below A1's 0.617 by 0.17 -> rule 1 diagnosis below |
| 2026-12-07 | 20261207-150245_model2_m2_c1_seed42 | m2_c1 | 0.670 | 0.192 | 0.120 | 0.545 | REJECT (1a: 3 wins / 5 losses) | splits near-monosemous words into 2 |
| 2026-12-07 | 20261207-150302_model2_m2_c2_seed42 | m2_c2 | 0.536 | 0.069 | -0.056 | 0.545 | REJECT (1b pooled and within-era lower) | APD agreement over-splits (up to 8 clusters) |
| 2026-12-07 | 20261207-150320_model2_m2_c1c2_seed42 | m2_c1c2 | 0.572 | 0.182 | 0.044 | 0.545 | REJECT (1b lower) | |
| 2026-12-07 | 20261207-150339_model2_m2_c1_1a_seed42 | m2_c1_1a | 0.670 | 0.192 | 0.120 | 0.545 | REJECT (1a: 3 / 5) | same choices as C1 |
| 2026-12-07 | 20261207-150356_model2_m2_relm_seed42 | m2_relm | 0.643 | -0.088 | -0.220 | 0.545 | REJECT (1a: 2 / 7) | |

Verdicts: `compare_vs_*.json` in each run folder (`python -m src.m2_compare`).
Subtask 2 is the same in every run (0.545), so its column does not decide anything here.

### Rule 1 diagnosis (7 Dec 2026)

The A1 selection code (`src/pretrained_baseline.run_subtask1`, 9-word LOWO) on the same
new vectors gives exactly 1a 0.773 / 1b 0.446 with the 'combined' objective, so the A3
nested pipeline reproduces the A1 protocol. The gap to A1's 0.617 is in the **vectors**:
A1's raw-spelling XL-LEXEME vectors came from the official wrapper and behave
differently (A1 K-means rho 0.65 vs 0.28 now; A1 1a 0.742 vs 0.773 now). So the A1
number 0.617 is **not confirmed** and must not be quoted for Model 2 (plan, Component 1).
Diagnostic only, not a variant and not used for any choice: objective '1a' on these
vectors would give 1a 0.815 / 1b 0.556; '1b' gives 0.759 / 0.378.

### Decision D3 (end of Step 2)

No clustering variant passes rule 3. **Model 2.0's clustering is the hand-over**
(rule 6). Against the bars (rule 2): 1a 0.773 > 0.756 (one cluster) **passes**;
1b 0.446 < 0.496 (frozen XLM-R) **fails**; Subtask 2 0.545 > 0.465 (Model 1) and
> 0.441 (random) **passes**.
Rule 4 (outside check on synthetic English) is still pending: data not on this machine.
