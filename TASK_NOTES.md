# Task notes (SemEval-2027 Task 3)

Source: the Codabench task page (competition 17510): Overview, Task and Evaluation and
FAQ (added 1 Dec 2026), read on 7 Dec 2026.

## Models, services and data

| Question | Answer | Source |
|---|---|---|
| LLMs, including paid / proprietary ones? | **Allowed.** Open-weight and closed models are both allowed and are listed separately in the task paper. The prize (one free ACL registration) is for open-weight systems only. | FAQ 3, 9 |
| Sending test text to an API? | **Allowed** (Bedrock, OpenRouter, ...). All models, services and settings must be documented. | FAQ 3 |
| External labelled data (DWUG, WiC, WSD, synthetic English)? | **Allowed**, documented. Fine-tuning on external sense-labelled data is allowed for Subtask 1. | FAQ 5, 7 |
| Submissions | 5 per day, 100 in total; one account submits for the team. | FAQ 1, 8 |
| System paper | Required for the proceedings, SemEval guidelines. Page limit and deadline: check the SemEval-2027 call. | Overview |
| Code | The organisers will ask for it. | FAQ 9 |

Course side: the teacher confirmed that an LLM may be used.

## DWUG overlap

DWUG Swedish (SemEval-2020) comes from Kubhist, like the dev data. If DWUG is used, drop
the 10 dev words (dumpa, exportera, fru, fröken, förort, herre, kvinna, motiv, skär,
suga) and any sentence that also appears in `data/SV/usages.jsonl`.

## How the gold senses were made

The sense inventory is hidden on purpose and every sense has a written definition
(Subtask 2 gives one; the FAQ explains fru, fröken and dumpa). So the gold is a
**dictionary-style inventory** that annotators assigned usages to (several senses per
usage allowed), not DWUG usage-pair graphs. Graph clustering on the usage graph is
therefore not used. The FAQ examples (social class for fru, title vs occupation for
fröken) are pragmatic distinctions, which explains why frozen encoders merge such senses.

## Submission format

- 1b is computed **from the 1a labels only** (consecutive-period JSD); there is no
  separate 1b file. 1a and 1b are ranked separately.
- **Several labels per usage are accepted** (the task example has `[1, 2]`). Our writer
  gives one label per usage, which is allowed.

## Data warning

The Codabench download link pointed to the old dev data (wrong offsets) until
**2 Dec 2026** (FAQ 4). Our loader repairs the five known skär offsets (`start_fixed`)
and the split stores a fingerprint of the data files. After downloading the current
dev.zip, check it with the command in MODEL2.md before replacing `data/SV`.
