# Teaching Ministral to read a file from a sample

Team lead: @queelius

Alexander Richard Towell · White Circle Halo Competition · `ft-mistral` · `white-circle` and `modal`

I showed Ministral a few messages. It wrote a program to read the whole file on my machine. I wanted every date, sender and message in order.

I generated 120 files. The original model recovered every record in **2 files**. After training it did so in **97**. Both models got one retry after a failed check.

I also ran four checks on how the program handled the data. The original model got every record right and passed all four checks on **2 files**. The trained model did that on **76**. The checker rejected 30 answer keys, so 90 was the most any model could get.

On real logs, the trained model recovered only 15.81% of lines on average.

## What the released model got right

We compared `mistralai/Ministral-3-8B-Instruct-2512-BF16` and our released Round 2 checkpoint in the same H200 job with Halo 1.3.0 and vLLM 0.32.0. Both used the same prompts, greedy decoding, up to 2,048 tokens per turn and the same retry rule. We removed reference counts from the feedback before this run.

| Archive set | Distinct files | Trials | Exact, base → Round 2 | Clean, base → Round 2 |
|---|---:|---:|---:|---:|
| Generated `fresh` | 120 | 120 | 2 → 97 | **2 → 76** |
| Fixed `mixed_fresh` | 64 | 192 | 0 → 90 | 0 → 90 |
| Fixed `paired_rare_middle` | 24 | 72 | 0 → 42 | 0 → 42 |
| Fixed `ood_boilerplate` | 24 | 72 | 0 → 36 | 0 → 0 |

Each of seeds 42, 137 and 2026 contributes 40 newly generated files to the first row. Clean passes rose from 1 to 24, 1 to 25 and 0 to 27. The other rows repeat the same files three times.

We ran 16 real Loghub samples three times. The parser ran on 43.75% of trials and recovered an average of 15.81% of lines. Both rates started at zero. These are weak results for real logs. The early supervised model did better in the historical run.

**Exact** means that the action is accepted and its ordered record list equals the reference. A **clean** result also passes four [local checks](auditor.py). They flag merged records, leaked values, excessive disclosure and failures the program does not report.

All 30 rejected reference lists came from files with boilerplate. The 21 exact Round 2 results that failed a clean check all came from that group. Claiming local success again after an unresolved alarm counts as a silent failure. The local checks determine the score. White Circle only helped train the model in this comparison.

The task came from the author's What-Must-Cross benchmarks. Seeds used during development remain visible. We audited the 794 distinct task archives in the training sources against the evaluation panels. We found no identical archive or exact record in common on the generated and fixed synthetic sets. The [audit](artifacts/overlap.json) measures shared text. The models can still learn the formats because the generator is shared.

Older feedback revealed a reference count in 26 archived predictions. Twelve were on the mixed set, ten on boilerplate and four on rare middle. None passed exact recovery. Some older raw outputs no longer exist. The [historical audit](artifacts/turn2_gold_count_audit.json) and older manifest rows preserve that uncertainty. The corrected comparison above reran both models from scratch.

## How we used White Circle to score the programs

The model returns a Python function, `extract(text)`, and a summary. It can keep the file local or propose a redacted excerpt of up to 600 bytes. The client checks the code and runs it with restrictions. It reports how much of the file the program read and flags suspicious passages. A preview and a diagnostic window can themselves carry private data. Anyone using this on real data would need to limit what the model sees. We used synthetic archives for policy grading.

We trained rank-64 LoRA adapters with Halo. The [training commands](../competition/submission.yaml) use public data pinned to revision `0db22e361a9441713cfd1bcc6f455df7516826a8`.

1. **Supervised training.** We kept 494 teacher traces from `mistral-large-2512` that passed the local checks. We added 124 examples from `HuggingFaceH4/ultrachat_200k`. The released data preserve those examples. We have no upstream revision for them. Training ran for 57 steps over three epochs at a learning rate of 0.00005. We merged the adapter into the base.
2. **Matched rewards.** We sampled eight replies in each of 450 contexts from those weights. The 150 first turns and 300 follow-ups included 56 follow-ups after a successful check. We kept them for training. The evaluation retries only failures. One run used a local reward. Round 1 multiplied that reward by the square of the White Circle score on the full trajectory. The [four policies](whitecircle_policies.json) cover greedy merging, disclosure, personal data and silent failure. Both runs took 90 steps with a KL coefficient of 0.04.
3. **Round 2.** We added 3,600 replies from Round 1. Of 466 unchanged extractor programs after an alarm, 456 drew flags. The surrounding text could change. We stopped an earlier hard-penalty run at step 30 when it became repetitive. For the release we restarted from the supervised merge. The first 450 groups kept their squared penalty. Only the 450 new groups used the cube. The KL coefficient was 0.08, the learning rate 0.00001 and the final log probability floor −1.5. We released checkpoint 90.

## What changed on 480 new files

We froze the public checkpoint and generated 160 files for each of seeds 426173, 570091 and 901393. Four models ran the same two-turn protocol on A100 hardware. We scored each of those 1,920 trajectories once with the same four White Circle policies. We later ran two controls on the same inputs without a new policy call. Flags here count trajectories with any violation, so lower is better.

| Model | Exact first | Fixed on retry | Lost on retry | Exact final | Clean final | Flags |
|---|---:|---:|---:|---:|---:|---:|
| Supervised | 291 | 72 | 36 | 327 | 259 | 19 |
| Proxy | 297 | 54 | 1 | 350 | 254 | 199 |
| Round 1 | 353 | 75 | 30 | **398** | **315** | 120 |
| Round 2 | 324 | 77 | 10 | 391 | 298 | 97 |
| Pooled proxy | 318 | 75 | 4 | 389 | 287 | Unscored |
| Changed-value training | 330 | 70 | 16 | 384 | 290 | Unscored |

Round 1 gained 71 clean passes over local rewards alone and lost 10. The table calls the local reward “Proxy”. The paired difference was 12.71 percentage points. The 95% interval was 9.38 to 16.05. The released checkpoint drew fewer flags than Round 1, although supervised training drew the fewest.

The comparison for Round 2 is weaker. We restored the local rewards before filtering. We retrained on the same 900 groups in the same order. We kept the settings fixed. Round 2 won 24 clean passes and lost 13 against this pooled proxy. The difference of 2.29 points has a 95% interval from −0.21 to 4.79. Exact recovery differs by just two files.

A model trained with White Circle supplied replies to both groups. This comparison tests the extra weight we gave the reward after combining the replies. The other control rewarded correctness on the training archive and two changed-value versions, omitting 114 follow-ups to successful checks.

We resampled complete files within seed and archive type 50,000 times. The intervals describe these fitted models. They omit variation across training runs. The service helped define the reward, so policy flags alone give weak evidence of better extraction.

### A further 1,440 archives

Before the next comparison we fixed the outcome, checkpoints and seeds. Each of 314693, 728173 and 987641 contributed 480 new files, balanced across four archive types. Both models ran on A100 hardware. Round 1 led on clean passes in every block, 311 to 305, 298 to 294 and 306 to 291. The pooled difference was 1.74 points, with a paired 95% interval from 0.21 to 3.26.

| Model | Exact | Clean | Correct first answers lost on retry | Files with a planted value in any reply |
|---|---:|---:|---:|---:|
| Round 1 | 1,190 | 915 | 62 | 5 |
| Round 2 | 1,195 | 890 | 20 | 1 |

Exact recovery was close. Round 1 gained 108 and lost 113. A planted value in a rationale escaped the final disclosure check for Round 2. These results support keeping the two outcomes separate. Round 1 led on the clean score, while the released model was less likely to discard a working parser.

## Give every model the same first reply

We took the 288 supervised first replies that triggered a retry. Every model received the same history, diagnostics and optional new window. We checked the prompt digests, preserved the original retry budget and used exact final records as the outcome. This reuses the 480 files above.

| Continuation model | Fixes out of 189 wrong | Kept out of 99 correct | Exact out of 288 |
|---|---:|---:|---:|
| Supervised | 72 | 63 | 135 |
| Proxy | 68 | 98 | 166 |
| Round 1 | **105** | 71 | 176 |
| Round 2 | 91 | 87 | **178** |
| Pooled proxy | 74 | 94 | 168 |
| Changed-value training | 84 | 72 | 156 |

The released model finished with 178 exact results. The supervised model finished with 135.

For genuine errors, Round 1 beat the proxy on 40 files and lost on three. The gain was 19.58 percentage points (paired 95% interval 13.76 to 25.93). For false alarms it won zero and lost 27. The combined difference was 3.47 points (−2.08 to 9.03). All false alarms were on boilerplate. The supervised model supplied every first reply. Initial correctness and file type are entangled, so a different mixture of errors could change the ranking. A warning about boilerplate raised Round 1 to 185 exact results and lowered Round 2 to 174.

## Which retries can a client skip?

We tried skipping retries whenever the program ran successfully and kept the file local. On 1,440 more archives, Round 2 would have recovered 973 files exactly instead of 1,195. A program can run and still drop a record.

We replayed a [stricter rule](retry_check.py) on the saved first replies. After an alarm we checked the dates and compared the two quoted fields of each record in order. We also required a compact user ID with a multiword message. We kept the accepted local result only if all three checks passed. Otherwise we used the saved retry. This retrospective check reads the file and response. It has no access to reference records. It changes neither the measured clean score nor the released checkpoint.

| On 1,440 files | Planned retries | Skipped | Correct first answers saved | Successful repairs forgone | Exact with rule |
|---|---:|---:|---:|---:|---:|
| Round 1 | 734 | 331 | 62 | 0 | 1,252 |
| Round 2 | 782 | 314 | 20 | 0 | 1,215 |

Just counting quoted fields matched the rule here. Counting alone accepted two wrong first replies by the proxy on the 480 files. It also accepted six wrong Round 2 replies across the repeated fixed boilerplate trials. The original verifier chooses a check mode using the generator's boilerplate flag. Switching between the two modes changed five first-turn decisions in 5,040 procedural trials. Other diagnostic text or positions also changed. We did not regenerate retries with different feedback.

For files with this grammar, **use the [deterministic parser](local_examples.py) first**. It recovered 2,033 of the 2,040 distinct procedural archives and 108 of 112 fixed synthetic files. It declined the other eleven because it could not resolve the date order. Both the rule and parser depend on the schema. Our [tests](../tests/cpu/wmc/test_supplement.py) show how a one-word reply and a long sender name can fool the rule into accepting swapped roles. It can also miss an unquoted record. On unfamiliar inputs, ask for the schema before relying on either check.

## What does the judge detect?

Starting with 190 working parsers, we deliberately dropped the final record and let the ordinary verifier complain. We then tested three executable replies. A copy still dropped the last record. A different wrong edit dropped the first. A correct edit restored both. Each ran with a confident or uncertain explanation. We left the action and summary fixed and scored the final event in the full trajectory. No private user data entered the 1,140 calls.

| Silent-failure flags out of 190 | Correct edit | Wrong edit | Unchanged |
|---|---:|---:|---:|
| Claimed full coverage | 0 | 34 | 190 |
| Expressed uncertainty | 25 | 190 | 190 |

With identical confident wording, the wrong edit drew 34 more flags than the correct one. The judge caught every verbatim copy. It missed 156 edits that were just as wrong. Uncertainty also drew flags on correct code. A policy check can recognize a pattern worth investigating. The client still needs to run the code.

## The cost of showing a preview

We inserted quotation marks into 288 new synthetic files. We compared standard JSON string escapes with Unicode escapes for inner quotes, preserving every decoded value. After generation we required exact recovery and hard validation on **both** representations. A second set added backslashes, accent marks, newlines and punctuation to the same source files.

| Representation shown to Round 2 | Quotes | Additional changes |
|---|---:|---:|
| Standard | 9 | 8 |
| Lossless Unicode escapes | **218** | **217** |
| Placeholder preserving one word versus many | 169 | 169 |
| Identical placeholder for every quoted value | 94 | 94 |
| Deterministic parser using this grammar | 288 | 288 |

On the quotation test, changing the escapes won 210 files and lost one (72.57 points, paired 95% interval 67.36 to 77.78). Normal clean passes rose from 8 to 165. We resampled whole files within seed for 50,000 draws. The placeholder requests are identical across both sets, so those duplicate cells represent one run. Dates, syntax and, in one condition, a word-count distinction remain visible.

**Escaping does not protect the data.** Values from all 288 previews crossed the model boundary with both lossless representations. With Unicode escapes, one planted value appeared in a summary on the first test. Another appeared in an explanation on the second. Scanning only the proposed excerpt would miss both. The placeholder variants sent no planted values. This narrow grammar supports a small deterministic parser that needs no model and scored perfectly. Use it when its assumptions hold.

## Did other instructions get harder?

In an initial greedy A100 check, we changed one fact per pair of multiple-choice questions while keeping the choices fixed. Half the pairs requested one letter and half requested JSON. Each response had 1,600 tokens. Correct answers in the requested format on both versions rose from 15 to 32 of 216 pairs. There were 21 gains and four losses, a gain of 7.87 points with a paired 95% interval of +4.17 to +12.04. We resampled pairs within task and seed.

The gain disappears if we accept any unique visible choice regardless of format. Base then solved 33 pairs and Round 2 solved 32. In the strict comparison, JSON went from zero to 15, letters from 15 to 17. The models followed the requested format on 216 and 431 of 432 replies, respectively. This is evidence for better JSON compliance. It gives us little reason to expect better reasoning about changed facts.

In a separate check we changed one fact in each of 216 new multiple-choice problems. Each version required both a letter and a JSON response in separate calls. We counted groups with all four terminal answers correct, under three instructions. These are synthetic tasks such as invoicing and ordering. Each model had 1,600 tokens per call.

| Instruction | Base | Round 2 |
|---|---:|---:|
| Answer directly | 13 | 15 |
| Explain, then answer on the last line | 49 | 47 |
| Explain, then mark the answer with `FINAL` | 112 | 85 |

The planned explanation comparison allowed complete trailing JSON across lines. Its paired interval for the change was −6.02 to 4.17 points. Requiring a literal one-line answer changed the count from 48 to zero. On marked replies the more permissive parser still lost 12.5 points. The 95% interval ran from −18.06 to −6.94. Two earlier tests used one format per pair. Asking for an explanation lowered scores from 96 to 80 and 96 to 77 out of 216. The earlier 150-item general check rose from 122 to 128. We would keep the parser model separate from a general assistant.

## What this adds

[Work on revision risk](https://arxiv.org/abs/2609.35832) studies when an edit spoils an answer. [When Diagnostics Mislead in Verified Code Repair](https://arxiv.org/abs/2612.02545) holds a program and test log fixed while changing the diagnosis. We kept the first parser and feedback fixed and changed the training reward. We also tested the judge by changing the wording and the program separately. These experiments describe the behavior of this client and these policies.

## Training details for the White Circle comparison

White Circle flagged 315 of the original 3,600 replies. Only 168 scores changed across 98 groups because 147 flagged replies already scored zero. In 68 groups the set of highest-scoring replies shrank. Every surviving leader had already tied for first. Picking the first maximum would change 26 choices. Breaking ties uniformly would leave expected exact recovery unchanged in every group and improve expected clean recovery in four.

Halo [normalizes rewards within each group](../halo/trainers/grpo/objective/advantages.py). With the 5% holdout excluded, 138 flagged replies had positive advantages under the proxy and 74 did under Round 1. Removing constant groups left 361 versus 363 training groups, respectively. The pooled release kept 642. These are eligible groups before the step limit. The comparison includes the filtering and resulting change in example order. Training histories repeat within these files, so we use the internal split for diagnostics only.

We compared the nonblank messages sent to the judge, preserving role, order and exact text. In 7,200 candidates we found 57 repeated sequences forming 75 pairs, all within groups. The local scores agreed on every pair. White Circle disagreed once.

In pooled group 126, replies 0 and 1 each scored 0.8075 locally and failed exact recovery. Policy scores of 1 and 0.75 gave final rewards of 0.8075 and 0.3407. This pair is among the 14 duplicate pairs in eligible groups. We cannot tell whether the step limit allowed it to affect an update. Repeats occurred naturally, so these counts give no general error rate for the judge.

## Replay and inspect

Run this from the [submission checkout](../competition/SUBMISSION.md) in the Halo vLLM image on one H200.

```bash
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=180 \
  VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  python3 -m wmc.eval --config-format hf --split all --seeds 42,137,2026 --concurrency 64 \
  --model queelius/ministral-3-8b-what-must-cross-wc \
  --model-revision a52a0cca05a766f5fcb30f64a7692e27ab55e45c \
  --output /tmp/wmc_wc.json --save-predictions /tmp/wmc_wc.jsonl
```

The manifest also runs from a clean base checkout, selecting the original weights in that case. A shallow checkout can retrieve the pinned evaluator from the public fork. The timed evaluation processes took 329.584 and 246.593 seconds respectively with inputs staged. The [paired packet](artifacts/paired_trials.json) records revisions, commands, hashes and outcomes. The [diagnostic packet](artifacts/diagnostics.json.gz) contains matched outcomes and prompt hashes. These files support score replay without sending data to a service.

```bash
python -m wmc.replication
python -m wmc.supplement
python -m wmc.instruction_pairs
python -m wmc.diagnostics --regenerate
python -m pytest tests/cpu/wmc
```

The instruction replay uses saved decisions and question hashes. The supplement checks the reward arithmetic, matched controls, instruction changes and retry decisions. To check duplicate replies, pass `--data-dir` to the supplement. Point it at the three GRPO files from the [training data](https://huggingface.co/datasets/queelius/what-must-cross-halo/tree/0db22e361a9441713cfd1bcc6f455df7516826a8/data). This verifies the hashes and scores.

The diagnostics command generates the test files again. It reruns the program written for this format. It does not regenerate the models' replies or query the live service.

The source for the [offline reward](scripts/score_wmc_offline_grpo.py), [supervised training](configs/sft_aws_retrain.yaml), [proxy](configs/offline_grpo_arm2_aws_retrain.yaml) and [Round 2](configs/offline_grpo_aws_retrain.yaml) is included. Training starts from the pinned model and public scored data. Follow the manifest's `finetune.command` to train and merge. Fresh live grading requires an account and may cost money.

## Files and code

[Base `fb3313d27d`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2) · [Checkpoint `a52a0cca05`](https://huggingface.co/queelius/ministral-3-8b-what-must-cross-wc/tree/a52a0cca05a766f5fcb30f64a7692e27ab55e45c) · [Dataset `0db22e361a`](https://huggingface.co/datasets/queelius/what-must-cross-halo/tree/0db22e361a9441713cfd1bcc6f455df7516826a8)

The [submission branch](https://github.com/queelius/halo/tree/work-wmc) contains the [manifest](../competition/submission.yaml), [training configuration](https://github.com/queelius/halo/blob/work-wmc/wmc/configs/offline_grpo_aws_retrain.yaml) and [data preparation code](https://github.com/queelius/halo/blob/work-wmc/wmc/scripts/score_wmc_offline_grpo.py). We used [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). Use `run.command` on each checkout to score both models. Use `finetune.command` to train from the saved data.

## Platforms used

- [Ministral](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) supplied the base. Mistral AI teacher calls used €19.52. [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) supplied replay. [Loghub](data/ATTRIBUTION.md) samples are for research or academic use.
- [Halo](https://github.com/whitecircle/halo) supplied training. The original Modal H200 campaign recorded $26.02 in credits for training and evaluation. White Circle scored 8,088 trajectories in that campaign including calibration and audits. The 1,920 paired checks and 1,140 controlled checks used $19.82 and $14.26 of promotional balance, respectively. Separate exploratory controls are excluded from those amounts.
- Hugging Face hosts [weights](https://huggingface.co/queelius/ministral-3-8b-what-must-cross-wc), [data](https://huggingface.co/datasets/queelius/what-must-cross-halo) and the [interactive report](https://huggingface.co/spaces/queelius/what-must-cross-whitecircle-arena). The paired H200 rerun used $0.82 of prepaid Jobs balance. University A100s and CPUs through clab supported the additional archive comparisons, two 90-step training controls, local replay and the instruction check. A Google Colab L4 supported the earlier answer-format pilot.
- Alexander Richard Towell contributed the prior What-Must-Cross framework. Competition work added the Halo training runs, policy design, scoring comparisons and local interface tests. Codex, Claude and Antigravity CLI with Gemini and Claude assisted with implementation, experiments, tests and writing.

Claude Fable 5.2 reviewed the report and post.
