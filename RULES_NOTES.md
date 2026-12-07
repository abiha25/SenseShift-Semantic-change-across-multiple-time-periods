# Rules research (Model 2, Step 1, Person A)

Source: the Codabench task page (competition 17510): Overview, Task and Evaluation, FAQ
(added 1 Dec 2026), read on 7 Dec 2026. Points the page does not settle are marked
**OPEN**.

## R1: rules

| Question | Answer | Source |
|---|---|---|
| Proprietary LLMs allowed? | **Yes.** Open-weight and closed models both allowed; they are listed separately in the task paper. Only open-weight systems compete for the prize (one free ACL registration; priority to the 1a and Subtask 2 winners). | FAQ 3, 9; news 7 Oct 2026 |
| Send test text to an API? | **Yes.** Third-party inference services (Bedrock, OpenRouter, ...) allowed; every model, service and setting must be documented. | FAQ 3 |
| External labelled data (DWUG, WiC, WSD)? | **Yes**, documented. SemEval-2020 LSC data (DWUG), the synthetic English set, WiC and WSD sets are recommended. Fine-tuning on external sense-labelled data is allowed for Subtask 1. | FAQ 5, 7 |
| Submission limits | 5 per day, 100 in total per participant, same in the evaluation phase. One team account submits for the team. | FAQ 1, 8 |
| System paper | Required for the proceedings ("according to the SemEval guidelines"). **OPEN:** page limit and deadline not on the task page; check the SemEval-2027 call (usually 5 pages + references for one task). | Overview |
| Code | Organisers will ask for the code (reproducibility). | FAQ 9 |

**D1 consequence:** the task allows an LLM for Subtask 2 (S3). The course side
(Dr. Fatima: paid LLM inside A3, new A3 deadline D7) still has to be asked; the email is
Nabia's to send (draft below). Note for the report: an LLM-based Subtask 2 makes the
system "closed" unless the LLM is open-weight, which matters for the prize.

## R1b: DWUG overlap

DWUG Swedish (SemEval-2020) is built from Kubhist, like the dev data. **OPEN, not
checked:** DWUG is not downloaded here. Before using it, drop every DWUG word that is one
of the 10 dev words (dumpa, exportera, fru, fröken, förort, herre, kvinna, motiv, skär,
suga) and any sentence that also appears in `data/SV/usages.jsonl`.

## R2: how the gold senses were made

The sense inventory is hidden on purpose, and each sense has a written definition
(Subtask 2 gives one; the FAQ gives the distinguishing features for fru, fröken, dumpa).
So the gold is a **dictionary-style sense inventory** that annotators assigned
usages to (several senses per usage allowed), **not** DWUG-style usage-pair graphs.
**Decision:** C3 (graph clustering on the usage graph) is not run. The fine distinctions
in the FAQ (social class for fru, title vs occupation for fröken) explain why a frozen
encoder merges senses: they are pragmatic, not topical.

## R5: test format

- 1b on Codabench is computed **from the 1a labels only** (consecutive-period JSD
  between the sense distributions). There is no separate 1b file. Confirmed in the task
  text and FAQ 7.
- **Several labels per usage are accepted** (the example output has `[1, 2]`). Our
  writer emits one label per usage; that is allowed.
- 1a and 1b get separate rankings, so one Subtask 1 file is ranked twice.

## Data warning (new, FAQ 4)

The Codabench download link pointed to the old dev data (wrong offsets) until
**2 Dec 2026**. Our loader repairs the five known skär offsets (`start_fixed`), and the
split stores a data fingerprint. **Action (B, Step 3):** download the current dev.zip once
and check that `python -m src.splits` still verifies the fingerprint; if it does not,
tell the team before re-running anything. Also note: the copy of the repo in
`F:\SenseShift-Semantic-change-across-multiple-time-periods-main` has data files that
differ from this one; this repo (`F:\work\SenseShift`) is the one all Model 2 numbers
come from.

## Draft email to Dr. Fatima (D1, D7) - for Nabia to send

> Subject: SenseShift A3: revised deadline and Model 2
>
> Dear Dr. Fatima,
> After the full A3 evaluation our proposed Model 1 did not beat the one-cluster
> baseline on Subtask 1a or the frozen pretrained baseline on 1b. Based on the error
> analysis we built Model 2 on frozen XL-LEXEME, our strongest A1 system, with per-word
> clustering. Three questions: (1) What is the deadline for the revised A3? (2) May
> Model 2 be included inside the revised A3 (as a new section after the Model 1
> evaluation, with all Model 1 results kept), or should it be an addendum? (3) May we
> use a paid LLM API for Subtask 2? The SemEval organisers allow it.
> Kind regards, Nabia
