# Reproducing Last Call

Read the [short report](WRITEUP.md) for the claim and the controlled failure. This folder adds a specialist adapter and evaluation. It changes no Halo library code.

## Score or train

Run from the repository root in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with one GPU. Scripts install nothing. Outputs go under `/tmp`. The two Hub repositories require access while the entry is private. After release no token is necessary.

```sh
python -m lastcall.eval --model Qwen/Qwen3-0.6B --out /tmp/base.json
python -m lastcall.eval --model queelius/lastcall-qwen3-06b-halo --out /tmp/fit.json
python -m lastcall.audit --out /tmp/lastcall-audit.json
```

The first two commands print correct sets, the denominator, the fraction and the three counts. Use `--seed 42` for a single field order. Use `--cases /path/to/requests.jsonl` to score every labeled request in a new file. Each line has the schema of `task.Case` and its nested fields. Supply a nonempty record with at least two distinct keys and uniquely named aliases, a reply and a sorted list of changed keys. The list can be empty. In this task at least one key always stays fixed. The prompt ignores all labels, identifiers and service names. For fresh data the evaluator skips the bundled cohort selection entirely.

`python -m lastcall.train` verifies the training file against SHA-256 and invokes `python scripts/training/sft.py lastcall/sft.yaml`. For an offline data path, add `--data-dir /tmp/lastcall` after reconstructing the files below. Use `--stage-only` to stop before training. Score the new checkpoint with `--model /tmp/lastcall/out/checkpoint-280`. The measured run used local copies of the pinned base and dataset and scratch output paths. The portable recipe replaces those paths with the same Hub revision and the paths above. The public adapter config likewise replaces its machine-local base path. No tensor changed.

The recipe uses stock Halo completion masking on one-turn conversations. The non-thinking template produces the native Qwen generation prefix. The checks found 80,640 supervised tokens across 8,960 rows, including the seven-token assistant header, the answer and the end marker. Prompt text contributes no loss. Every example fits within 384 tokens. All seven attention and feed-forward projections use rank 16, alpha 32, without dropout. There are 10,092,544 trainable parameters.

The optional second run uses `matched.jsonl` in place of `sft.jsonl` and a new output directory. It used the same seed and recipe. Only the first adapter is the candidate. To inspect proposed changes, pass a case, its aligned result row and a partial update to `scope.proposed`. It lists extra, missing and unknown keys. A string-identical replacement is a no-op. A field match does not check the new value or grant permission.

## Rebuild the data

The extraction scripts use the standard library. The overlap analysis and lexical comparisons also use scikit-learn. No language model supplies training labels. These optional commands retrieve the upstream sources once, verify the file digests and rebuild both SFT sets and the secondary panels.

```sh
set -eu
s=/tmp/lastcall
python -m lastcall.corpus --out "$s"
python -m lastcall.protocol --sets "$s"
python -m lastcall.replay --sets "$s"
python -m lastcall.transfer --train "$s/train.jsonl" --out "$s/transfer.jsonl"
python -m lastcall.transfer --train "$s/train.jsonl" --split dev --exclude "$s/transfer.jsonl" --out "$s/fresh.jsonl"
python -m lastcall.cohorts --sets "$s" --out "$s/cohorts.json"
python -m lastcall.baseline --train "$s/train.jsonl" --data "$s/test.jsonl" --out "$s/lexical.json"
```

The primary recipe uses [Schema-Guided Dialogue and SGD-X](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78), Google Research, with schema variant v5. The generator reads the official splits and pins each Git blob in `sgd.json`. We extracted confirmations, filtered inconsistent changes, aligned the variant descriptions and expanded the records into binary chat examples. The resulting adapted data retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See [the data card](https://huggingface.co/datasets/queelius/lastcall-halo) for credit and changes.

A field changes if the old and new annotated value sets do not intersect. Only keys present in the original confirmation are eligible. The explicit correction, state difference and observed changes in the next confirmation must agree. We use the first confirmed surface value as the old value. Unchanged approvals require unchanged state keys and no newly informed detail. The held-out groups have at most one approval per edit in aggregate. We cap training approvals at one quarter of edits, rounded up. Normalized replies are unique within each split. Earlier splits drop collisions in the order test, development, training, without fitting a model on evaluation outcomes.

The original test cohort takes corrections from services absent in training. Neither a normalized reply nor a complete sorted prior record is repeated from training in this cohort. Related templates do occur. For each request we computed maximum cosine similarity to any training example in three views.

1. Lowercased word sequences from the reply with punctuation removed.
2. The same reply plus sorted prior keys and normalized values.
3. The reply with digits, number words one through ten, weekdays, today and tomorrow masked.

Each view uses its own train-only character TF-IDF representation with word boundaries, lengths three to five and sublinear term frequency. We retain a request only if every maximum is strictly below the cutoff. The screen was added after the initial results. The stricter set stays nested in the original. Neither set is a separate replication. Possible pretraining exposure and shared schema vocabulary remain.

| Maximum below | Unique requests | Base exact | Last Call exact | Total across orders |
|---|---:|---:|---:|---:|
| No cutoff | 464 | 4 | 1,247 | 1,392 |
| 0.90 | 418 | 4 | 1,111 | 1,254 |
| 0.80 | 365 | 2 | 957 | 1,095 |
| 0.70 | 297 | 2 | 762 | 891 |
| 0.60 | 197 | 1 | 496 | 591 |
| 0.50 | 94 | 1 | 237 | 282 |

We run all 464 in the original batches and select the retained rows afterwards. This preserves the recorded BF16 batch shapes. Rows are independent and attention never crosses examples. The evaluator never concatenates the two files. It accepts any compatible PEFT adapter. The base uses [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), native chat formatting with thinking disabled and left padding. GPU ties in the Yes/No softmax go to Yes. For the unrestricted first token we count anything except the exact two tokens as a failure.

The [MultiWOZ 2.2](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2) transfer panels use successive user states with identical keys within a service. We keep proper, nonempty changes and show only the first value of each old key. The dev panel excludes normalized training and earlier transfer replies. MultiWOZ data are fetched from the authors' repository. See its [MIT license](https://github.com/budzianowski/multiwoz/blob/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/LICENSE).

## Evidence and decisions

The development rule required at least 84 of 112 new-service corrections, 15 of 28 unfamiliar-field corrections, 290 of 320 approvals, an improvement on all corrections, and no loss greater than 14 of 216 forced letters. The corresponding results were 106, 26 and 320. Correct corrections went from 0 to 311 of 320 and forced letters from 60 to 57. These checks preceded scoring the original test. The one-epoch checkpoint was fixed before fitting. The halfway save did not select a model.

The second adapter needed at least 20 additional fresh MultiWOZ successes over the first, a win over the literal rule, at least 400 of the 464 original corrections, at least 555 approvals and no obvious collapse on the general check. It passed the two SGD checks with 407 and 576. It missed both transfer requirements. Training retained all positives and approvals and at least one negative in every original correction. Explicit replacements came from the training annotations. Only evaluation uses the analogous pairs from test.

`python -m lastcall.audit` uses the outcome logs alone. The bootstrap resamples whole dialogues 20,000 times, preserving each method's three orders as a block and weighting each request equally. It treats the trained weights as fixed. The paired difference on the stricter cohort stays between 82.73 and 89.49 percentage points when any one service is removed. Buses and trains are the weakest, with 6 of 12 and 12 of 24 correct attempts. These small samples include only four and eight requests.

In a separate check we paired every two distinct dialogues with the same service and set of keys but different requested changes. From 272 of the stricter requests we obtained 2,597 overlapping pairs. The adapter got both sides right on 1,676 pairs, logistic regression on 227, the four-example base on three and the adapter without a reply on zero. Because requests recur, these pair counts are descriptive.

The evidence files under `artifacts/` contain no weights or dialogue transcripts.

- `jobs.json` records run events and the raw result hashes. `training.json` holds the two loss histories, revisions by file digest, environment and development checks.
- `observations.json.gz` holds case IDs, labels, field ordering, decisions and Yes probabilities for every panel. It stores identical native base and first-adapter results once, with both source hashes retained. Prompt hashes cover the tokenized query lists.
- `cohorts.json` gives the similarity scores, literal matches and source digests. Compare it with the output from `lastcall.cohorts`. `general.json.gz` gives correctness and format flags by question for the secondary general controls. The controls use 216 deterministic puzzles across six families, each with a letter and a JSON request. The forced options share one next-token decision. The generation control allows 36 tokens with greedy decoding and counts exact format plus correctness separately from any unique readable answer letter.

Run `python -m pytest -m cpu tests/cpu/lastcall` for offline tests. `lastcall.score` accepts alternative variants and a data file for individual controls. The two original jobs used PyTorch 2.11.0+cu130, Transformers 5.24.1 and PEFT 0.22.0. The short [report](WRITEUP.md) links the related literature.
