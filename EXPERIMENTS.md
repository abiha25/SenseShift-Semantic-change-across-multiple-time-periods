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
  The official `WordTransformer` wrapper does not install on Python 3.14 /
  transformers 5, so the same weights are loaded with plain transformers
  (`src/m2_encode.py`), which is the wrapper's target pooling. Vectors:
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
