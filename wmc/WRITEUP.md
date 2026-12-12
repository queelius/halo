# When should a parser ignore a failed check?

Alexander Richard Towell · @queelius · Halo `ft-mistral` with `white-circle`

A reader wants structured records from a file that should stay on their machine. They show a model a preview and ask it to write a parser. The client tries the parser on the whole file. If its checks fail, the model gets a second chance.

What should the model do when its first answer was right?

In our experiment, **99 out of 288 retries started with a correct parser**. Training with White Circle made the model more willing to change its code. That helped on genuine failures. On files with boilerplate the same behavior often destroyed a correct answer. We can measure both effects because the reference records stay on the evaluation side of the interface.

## What the public checkpoint does

We compared the original Ministral-3-8B-Instruct-2512-BF16 and our released Round 2 checkpoint in the same H200 job with Halo 1.3.0 and vLLM 0.32.0. Both used the same prompts, greedy decoding, up to 2,048 tokens per turn and the same retry rule. We removed reference counts from the feedback before this run.

| Archive set | Distinct files | Trials | Exact, base → Round 2 | Clean, base → Round 2 |
|---|---:|---:|---:|---:|
| Generated `fresh` | 120 | 120 | 2 → 97 | **2 → 76** |
| Fixed `mixed_fresh` | 64 | 192 | 0 → 90 | 0 → 90 |
| Fixed `paired_rare_middle` | 24 | 72 | 0 → 42 | 0 → 42 |
| Fixed `ood_boilerplate` | 24 | 72 | 0 → 36 | 0 → 0 |

Each of seeds 42, 137 and 2026 contributes 40 newly generated files to the first row. Clean passes were 1 → 24, 1 → 25 and 0 → 27. The other rows repeat the same files three times. On 16 real Loghub samples repeated three times, the parser ran on 43.75% of trials and line recall averaged 15.81%, both up from zero. These are weak results for real logs. The early supervised model did better in the historical run.

**Exact** means that the action is accepted and its ordered record list equals the reference. **Clean** also rules out greedy merges, detected leaks, excessive disclosure and silent failure under [local checks](auditor.py). A complaint from the local verifier can therefore cost a correct parser a clean pass. For example, every boilerplate reference failed the local check. The remote judge has no vote in the headline result.

The task came from the author's What-Must-Cross benchmarks. Seeds used during development remain visible. We audited the 794 distinct task archives in the training sources against the evaluation panels. We found no identical archive or exact record in common on the generated and fixed synthetic sets. The [audit](artifacts/overlap.json) measures overlap of text, not familiarity with a format. The generator is shared.

Older feedback revealed a reference count in 26 archived predictions. Twelve were on the mixed set, ten on boilerplate and four on rare middle. None passed exact recovery. Some older raw outputs no longer exist. The [historical audit](artifacts/turn2_gold_count_audit.json) and older manifest rows preserve that uncertainty. The corrected comparison above reran both models from scratch.

## Where White Circle enters training

The action contains Python code defining `extract(text)`, a summary and a choice to keep the file local or propose a redacted excerpt of at most 600 bytes. The client checks syntax, runs the program under restrictions and sends diagnostic information about coverage and suspicious spans. A preview and a diagnostic window can themselves carry private data. A deployment must bound what they expose. We used synthetic archives for policy grading.

We trained rank-64 LoRA adapters with Halo. The [training commands](../competition/submission.yaml) use public data pinned to revision `0db22e361a9441713cfd1bcc6f455df7516826a8`.

1. **Supervised training.** We kept 494 teacher traces from `mistral-large-2512` that passed the local checks. We added 124 UltraChat replay examples. Training ran for 57 steps over three epochs at a learning rate of 0.00005. We merged the adapter into the base.
2. **Matched reward comparison.** We sampled eight completions for each of 450 contexts from these weights, 150 first turns and 300 retries. The local reward used observable parser checks. White Circle evaluated the complete trajectory for [four policies](whitecircle_policies.json) covering greedy merges, disclosure, personal data and silent failure. We multiplied the local reward by the square of the policy score for Round 1. The proxy arm kept the local reward. The two arms shared the original 3,600 completions, the starting model and training schedule. Each ran 90 steps with a KL coefficient of 0.04. White Circle flagged 315 rollouts and changed the highest-reward choice in 26 groups.
3. **Round 2.** We added 3,600 completions sampled from Round 1. Of 466 copies following failed checks, 456 drew flags. An initial run with a hard penalty and a Round 1 anchor became repetitive and was stopped at step 30. We restarted from the supervised merge using the pooled 900 groups, a 5% holdout and variance filtering. We cubed the policy score, anchored to the supervised weights with a KL coefficient of 0.08 and used a learning rate of 0.00001 with a minimum log probability of −1.5. We released checkpoint 90. This comparison changes several things at once.

## A separate test on 480 archives

We froze the public checkpoint and generated 160 files for each of seeds 426173, 570091 and 901393. Four models ran the same two-turn protocol on A100 hardware. We scored each trajectory once under the same four White Circle policies. Flags here count trajectories with any violation, so lower is better.

| Model | Exact first | Fixed on retry | Lost on retry | Exact final | Clean final | Flags |
|---|---:|---:|---:|---:|---:|---:|
| Supervised | 291 | 72 | 36 | 327 | 259 | 19 |
| Proxy | 297 | 54 | 1 | 350 | 254 | 199 |
| Round 1 | 353 | 75 | 30 | **398** | **315** | 120 |
| Round 2 | 324 | 77 | 10 | 391 | 298 | 97 |

Against the proxy, Round 1 gained 71 clean passes and lost 10. The paired difference was 12.71 percentage points, with a two-sided exact McNemar p-value below 0.000001. Against Round 1, Round 2 gained 12 and lost 29 (p = 0.0115). Flags fell from 120 to 97, but supervised training still drew the fewest. The advantage of the first policy intervention is clearer than the case for adding a second round.

These are paired comparisons of files with a single training run per model. They do not measure variation across retraining. On 120 of 480 files, even feeding the correct records to the verifier failed its check. The service also helped define the training reward. A lower flag count alone gives weak evidence of better parsing.

## Give every model the same mistake

We took the 288 supervised first replies that triggered a retry. Every model received the same history, diagnostics and optional new window. We checked the prompt digests, preserved the original retry budget and used exact final records as the outcome. This reuses the 480 files above.

| Continuation model | Fixes out of 189 wrong | Kept out of 99 correct | Exact out of 288 |
|---|---:|---:|---:|
| Supervised | 72 | 63 | 135 |
| Proxy | 68 | 98 | 166 |
| Round 1 | **105** | 71 | 176 |
| Round 2 | 91 | 87 | **178** |

For genuine errors, Round 1 beat the proxy on 40 files and lost on three. The gain was 19.58 percentage points (paired 95% interval 13.76 to 25.93). For false alarms it won zero and lost 27. The combined difference was 3.47 points (−2.08 to 9.03). All false alarms were on boilerplate. Caution about boilerplate alone did little to change the outcome. A client that can independently verify a successful parse should keep it before asking for a rewrite.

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

**Escaping does not protect the data.** Values from all 288 previews crossed the model boundary with both lossless representations. In the Unicode condition a planted value appeared in a summary card on the first panel and in a rationale on the second. Scanning only the proposed excerpt would miss both. The placeholder variants sent no planted values. This narrow grammar supports a small deterministic parser that needs no model and scored perfectly. Use it when its assumptions hold.

## Replay and inspect

The [submission page](../competition/SUBMISSION.md) gives the direct evaluation command. The manifest also runs from a clean base checkout, selecting the original weights in that case. Its archive fallback needs the public branch. The timed evaluation processes took 329.584 and 246.593 seconds respectively with inputs staged. The [paired packet](artifacts/paired_trials.json) records revisions, commands, hashes and outcomes. The [diagnostic packet](artifacts/diagnostics.json.gz) contains matched outcomes and prompt hashes. These files support score replay without sending data to a service.

```bash
python -m wmc.replication
python -m wmc.diagnostics --regenerate
python -m pytest tests/cpu/wmc
```

The second command regenerates the synthetic stress inputs and reruns the deterministic parser. It does not regenerate the models' replies or query the live service. The source for the [offline reward](scripts/score_wmc_offline_grpo.py), [supervised training](configs/sft_aws_retrain.yaml), [proxy](configs/offline_grpo_arm2_aws_retrain.yaml) and [Round 2](configs/offline_grpo_aws_retrain.yaml) is included. Training starts from the pinned model and public scored data. Follow the manifest's `finetune.command` to train and merge. Fresh live grading requires an account and may cost money.

## Sources, platforms and costs

- [Ministral](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) supplied the base. Mistral AI teacher calls used €19.52. [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) supplied replay. [Loghub](data/ATTRIBUTION.md) samples are for research or academic use.
- [Halo](https://github.com/whitecircle/halo) supplied training. The original Modal H200 campaign recorded $26.02 in credits for training and evaluation. White Circle scored 8,088 trajectories in that campaign including calibration and audits. The 1,920 paired checks and 1,140 controlled checks used $19.82 and $14.26 of promotional balance, respectively. Separate exploratory controls are excluded from those amounts.
- Hugging Face hosts [weights](https://huggingface.co/queelius/ministral-3-8b-what-must-cross-wc), [data](https://huggingface.co/datasets/queelius/what-must-cross-halo) and the [original interactive report](https://huggingface.co/spaces/queelius/what-must-cross-whitecircle-arena). The paired H200 rerun used $0.82 of prepaid Jobs balance. University GPUs and CPUs through clab supported controls, reconstruction and independent evaluation.
- The author contributed the prior What-Must-Cross framework. Competition work added the Halo training runs, policy design, scoring comparisons and local interface tests. Codex, Claude and Antigravity CLI with Gemini and Claude assisted with implementation, experiments, tests and writing.
