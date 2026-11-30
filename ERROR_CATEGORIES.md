# Error categories (Assignment 3, Person 3)

Written and frozen on 30 Nov 2026, **before** any example was inspected, as the
assignment brief requires. Every rule and threshold below is applied
automatically by `src/error_analysis.py` (`python -m src.error_analysis tag`);
none was changed after the counts were seen. If a rule is ever changed, the
change goes into `DEVIATIONS.md` with the reason.

Notation. For one word, a usage's *gold sense* is its first gold sense (as in
the Assignment 2 diagnostics); `senses` is the full gold set. The *majority
sense* of a predicted cluster is the most frequent gold sense among its usages.
A usage is **misplaced** when the majority sense of its predicted cluster is not
its gold sense. Era: a period starting before 1950 is *historical*, otherwise
*modern* (same boundary as `src/evaluate.py`).

## Subtask 1a (usage and word level)

| Category | Level | Rule (fixed) |
|---|---|---|
| `over_split_dominant` | word | The dominant gold sense covers >= 60% of the word's usages, the system predicts >= 2 clusters, and its BCubed F1 is below the one-cluster-per-word F1 of that word. Usages tagged: dominant-sense usages outside the dominant sense's *home* cluster (the cluster holding most of them). *Amended, see below.* |
| `era_driven_cluster` | cluster | Only words with usages in both eras. A predicted cluster with >= 5 usages, >= 90% of them from one era, whose majority sense has >= 20% of its usages in the *other* era. Usages tagged: all usages in such a cluster whose gold sense is the majority sense (the sense was split by era). |
| `merged_rare_sense` | gold sense | A gold sense with < 10% of the word's usages (and >= 2 usages) whose usages are mostly (> 50%) in predicted clusters whose majority sense is a *different* sense. Usages tagged: those usages. |
| `multi_sense_usage` | usage | A misplaced usage with >= 2 gold senses, where one of its *other* gold senses is the cluster's majority sense. It is an error only because we score the first sense: annotation ambiguity, not a system error. |
| `ocr_damaged` | usage | A misplaced usage whose sentence looks OCR-damaged: offsets had to be repaired (`offset_status != ok`), or >= 15% of its whitespace tokens contain a character outside letters (incl. å ä ö é ü), digits and ordinary punctuation, or mix letters and digits. |
| `other_misplaced` | usage | A misplaced usage that falls in none of the categories above. |

**Amendment (30 Nov 2026, before any example was inspected).** The first
version tagged "misplaced usages of the dominant sense". A unit test on a
synthetic word (`tests/test_error_analysis.py::test_over_split_dominant`)
showed that this misses the very case it is meant for: when the dominant sense
is split into two clusters, both clusters have it as their majority sense, so
none of its usages is "misplaced". The usage rule was changed to the home-cluster
rule above. The word-level rule and threshold are unchanged. Note also that the
`misplaced` count itself rewards splitting (more, purer clusters), so it is a
diagnostic, not a score: K-means has fewer misplaced usages yet a lower BCubed F1.

A usage can have several categories; counts are reported per category, so
they can sum to more than the number of misplaced usages.

## Subtask 1b (word-period pairs scored by the official Spearman)

| Category | Rule (fixed) |
|---|---|
| `tied_zero_single_cluster` | Predicted JSD is 0 for the pair because the word has a single predicted cluster, while gold JSD > 0. |
| `tied_zero_other` | Predicted JSD is 0 for another reason (both periods have the same cluster shares), while gold JSD > 0. |
| `cross_era_over` | The pair crosses the 1950 boundary and its predicted rank percentile is >= 0.25 above its gold rank percentile (the cross-era step: change predicted where gold sees little). |
| `cross_era_under` | Crosses the boundary, predicted rank >= 0.25 below gold. |
| `within_era_over` / `within_era_under` | Same 0.25 rule for pairs inside one era. |

Rank percentiles are taken over all scored pairs, as the official Spearman does.

## Subtask 2 (usage level, per word)

| Category | Rule (fixed) |
|---|---|
| `false_positive` | Predicted 1 (target sense), gold 0. |
| `false_negative` | Predicted 0, gold 1. |
| `positive_rate_over` (word) | Predicted positive rate exceeds the gold positive rate by > 0.20. |
| `positive_rate_under` (word) | Predicted positive rate is below the gold rate by > 0.20. |
| `single_class_word` (word) | The system predicts only one class for the whole word. |

## Example table

For every category, `src/error_analysis.py` exports a fixed-seed sample
(seed 42) of up to 3 examples per category from the main system's seed-42 run,
with: word, period, a text snippet with the target marked `[[...]]`,
prediction, gold, and an explanation generated from the rule that fired.
