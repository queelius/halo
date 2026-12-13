# Teaching Gemma to show arithmetic a program can check

Team lead: @queelius

Alexander Richard Towell · Southern Illinois University Edwardsville · White Circle Halo Competition · `ft-gemma`

I trained Gemma to show arithmetic a program could check. I tried 150 word problems three times each. Correct answers with checkable work rose from **170 to 227 out of 450**.

Gemma already had the right number in all 60 new passes. Three replies lost a pass. Counting only final answers, the score fell from 427 to 419.

How much could I get just by asking? On 1,169 other problems, I gave both models explicit rules for showing their work. The training advantage shrank from 505 to 72 passes in 3,507 tries.

## A $360 shoe bill

John buys two pairs of shoes for each of his three children. Each pair costs $60. Both models got the total right.

The original model wrote

```text
3 children * 2 pairs/child = 6 pairs
6 pairs * $60/pair = $360
```

After training, Gemma wrote

```text
2 * 3 = 6
6 * 60 = 360
```

I can read both. My checker could read only the second. It accepts numbers and arithmetic signs. It can’t read the units in the first reply.

These are the calculation lines from GSM8K test row 117, counting from zero, with seed 42. Both replies ended with `Final answer: 360`.

## What counts as checkable

The first question is whether the last line gives the reference number. The second is whether the reply also contains a calculation and every equation passes an arithmetic check. I call a reply that passes both tests a **verified hit**. I used verified hits as the competition measure. The checker reads each line with an equals sign. It accepts a small set of arithmetic expressions and compares the two sides as exact fractions. It ignores a named numeric subtotal. Unsupported syntax blocks a hit. Explanations without an equals sign escape the check.

Two further tests help interpret the score. **Connected** requires each result to appear as a separate input to a later calculation. The last calculation has to reach the stated answer. Equal numbers can stand for different quantities. **Operation match** compares operands and operations with the calculator annotations in the reference. It accepts changed order for addition and multiplication and rejects some valid alternative solutions. Only 131 of the first 150 GSM8K references supported that comparison.

## Results on the same questions

I ran both public checkpoints in the same Hugging Face job on one RTX 6000 PRO. I sampled three replies per question with seeds 42, 137 and 2026. I used temperature 0.7, top-p 1 and a limit of 512 output tokens. I disabled top-k and thinking. Each side used a fresh process. The user message starts with the arithmetic instruction in literal tags. Both sides saw exactly the same prompt.

| Task and outcome | Base | Trained | Draws |
|---|---:|---:|---:|
| GSM8K verified hits | 170 | 227 | 450 |
| GSM8K correct number | 427 | 419 | 450 |
| GSM8K correct and connected | 159 | 216 | 450 |
| GSM8K operation match | 111 | 140 | 393 |
| GSM8K checked calculation reaching a different number | 3 | 11 | 450 |
| SVAMP verified hits | 336 | 351 | 450 |
| SVAMP correct number | 424 | 421 | 450 |
| SVAMP operation match | 308 | 328 | 450 |
| Two-stage verified hits | 236 | 251 | 300 |
| Two-stage correct number | 298 | 297 | 300 |
| Short English completions correct | 176 | 176 | 180 |

Pooling three draws gives each question three votes. Verified hits increased on 34 questions and decreased on three. The paired 95% bootstrap interval, sampling whole questions, runs from +8.44 to +17.33 percentage points. At the individual draw level there were 60 gains and three losses. The original answer already had the right number in **all 60 gains**. In 59 the checker could not read the arithmetic. It found no definite error in those 59.

An extra five base and six trained replies gave the right numeral with a percent sign. The strict scorer rejects that spelling. I excluded them from the count of different numbers. The connected subset of the different numbers rose from three to eight. Requiring connections preserves the headline gain. Neither arithmetic task shows better final accuracy on this run.

The original model used 61,833 output tokens on these questions. The trained model used 42,928, about 31% fewer. We did not measure response times. The 60 fill-in-the-blank questions say little about general knowledge, following instructions or using tools.

## Where the arithmetic check stops

Robert has half as many candies as John, who has 54. James has six more than Robert. How many more candies does John have than James?

I paraphrased GSM8K test row 240 above. The trained model gave this reply at seed 42 with the original instruction.

```text
54 / 2 = 27
27 - 6 = 21
54 - 21 = 33

Final answer: 33
```

Every equality holds. Every intermediate result feeds the next calculation. The second line still gives James six **fewer** candies than Robert. The right difference is 21. A calculator can check the work on the page. Someone still has to check that the work fits the question.

## How we scored the training examples

I sampled eight replies per question from base Gemma on 300 GSM8K training questions. I generated two pools with the instruction in different positions. The controls below reuse the same 2,400 instruction-first replies. The reference solution text never went into the training prompts.

| Arithmetic and final answer | Full reward |
|---|---:|
| Definite arithmetic slip, even with a correct answer | −0.25 |
| Other wrong or unreadable final answer | 0 |
| Correct answer, no fully checkable calculation | 0.5 |
| Correct answer and every calculation checks | 1 |

Halo Offline GRPO ran one epoch, seed 42. I used rank-16 LoRA on the attention projections, with alpha 32 and BF16. I set the learning rate to 0.000005. I used DAPO loss, group normalization and zero KL weight. Only 98 of 300 groups had different rewards within a group. The trainer shuffles examples across steps. The training log shows 294 of 300 steps with nonzero gradient norm. Those two counts describe different things.

An answer-only control sees the final answer. A format control keeps the number check and requires readable, defined arithmetic but gives credit for a false equality. The full reward changed just **five of 2,400 scores**, across four questions. Group normalization changed 32 advantages.

| Separate H200 runs, same instruction | Base | Answer only | Format | Full reward |
|---|---:|---:|---:|---:|
| GSM8K verified hits / 450 | 164 | 156 | 222 | 223 |
| Correct number / 450 | 429 | 429 | 423 | 423 |
| Operation match / 393 | 112 | 101 | 136 | 140 |

The effect of checking equality remains unresolved. The interval for the difference between full and format spans roughly −2.4 to +2.9 points. Each arm has one training seed. We cannot establish equivalence.

## Can instructions do the same job?

I set aside the remaining 1,169 public GSM8K test questions for a second comparison. I fixed the prompts, request order and main comparison before running the pair. All questions stayed in the analysis. I found no exact or digit-masked duplicate of a training question, an earlier test question or another question in this panel. These checks say nothing about pretraining.

The original instruction asks for numeric calculations, one per line, then a final answer. The rules list the permitted symbols. They require one equality per line, with no prose or units. The last calculation must reach the answer. Example adds a fixed two-line demonstration using unrelated numbers. The user message changes. The checker stays fixed.

Each row below covers 3,507 responses per model. Both checkpoints ran on the same A100 with the same three seeds. The RTX comparison above remains the rerun target.

| Instruction | Verified hits, base → trained | Correct number | Correct and connected | Checked, different number |
|---|---:|---:|---:|---:|
| Original | 1,597 → 2,102 | 3,281 → 3,241 | 1,507 → 2,015 | 42 → 92 |
| Rules | 2,560 → 2,632 | 3,217 → 3,182 | 2,484 → 2,545 | 194 → 227 |
| Example | 2,769 → 2,854 | 3,165 → 3,174 | 2,691 → 2,776 | 246 → 255 |

Under the original instruction, 526 of 540 newly verified hits already had the right answer. Training lost 35 verified hits and changed 76 correct numbers to misses while recovering 36. Across the 1,022 questions with usable annotations, operation matches rose from 895 to 1,157 of 3,066. With rules the change was 1,351 to 1,392. With the example it was 1,446 to 1,492.

The training gain shrank from **505 to 72 hits** when both models received explicit rules. The difference in gains was −433 of 3,507, or −12.35 percentage points. The three seed differences were −128, −146 and −159. Resampling whole questions 50,000 times gives a 95% interval of −14.31 to −10.38 points. The training gain got smaller on 299 questions and larger on 75. I specified this comparison in advance. Other intervals and comparisons are exploratory.

The base model with rules beat the trained model on the original instruction by 458 verified hits. It also gave 194 different numbers with checkable equations against 92. The same change increased the number of detected slips. I would keep the original prompt for a client that needs the highest observed final-answer accuracy.

## Are the reference numbers right?

On row 454, two people each eat four apples per day for 30 days. The reference adds four and one and returns 150. The model's 240 makes sense. I kept 150 as the key.

After seeing some examples, I reviewed all 158 questions where either model gave a different number with checked equations. Codex recorded alternative readings from the questions, having already seen several examples, and compared them with the key. A single AI-assisted review targeted those disagreements. It cannot estimate the error rate of GSM8K.

The six clearest conflicts were rows 454, 749, 814, 823, 952 and 1309. One reference confuses the number of groups with the number of students in each group. Another reads 11 PM as 11 AM. Dropping all 45 items where I noted an issue or read a different number leaves 1,124 questions. The gain still shrinks by 12.84 points.

There is also a test that needs no opinion on those labels. Each question contributes a signed count to the difference in gains. Keep every generated reply fixed and give a question one common answer key across models, prompts and seeds. Try the official number and every distinct number either checkpoint returned on that question. Even choosing the key that most favors the larger gain under Rules leaves a difference of **−303 hits**.

An arbitrary unseen number can also zero out the question's contribution. Sort the maximum upward shifts per question and add them until the total reaches zero. It takes at least **167 changed keys**. This calculation concerns the relative effect of the instructions. The smaller gain within Rules alone could vanish after 30 unrestricted changes.

## What I would show a reader

I tried two uses of repeated answers. The planned comparison chooses one of three unedited replies. With an example, the trained model got 1,047 of 1,169 numbers right on its first try. Of those, 946 passed the arithmetic check. Majority vote got 1,066 and 956. Breaking ties by connected calculations and then by checked arithmetic kept 1,066 right and raised the verified count to 978. Both three-draw policies used 211,981 output tokens. They often agree because all three answers give the same number.

For an exploratory alternative, show a calculation only if it is connected and another draw agrees on the number. Start with the example prompt. Rotate the three seed positions and use the next seed to check. The second draw never sees the first. Stop at the first failed condition. The following counts describe a replay of stored draws on 3,507 opportunities per model, with three correlated rotations per question.

| Model and check | Reference matches shown | Other numbers shown | Output tokens used |
|---|---:|---:|---:|
| Base, repeat example | 2,671 | 163 | 366,764 |
| Base, original prompt second | 2,616 | 49 | 549,371 |
| Trained, repeat example | 2,757 | 168 | 366,632 |
| Trained, original prompt second | 2,693 | 75 | 447,623 |

Switching instructions caught 93 extra disagreements for the trained model. It also withheld 64 more correct replies and used 80,991 more output tokens. Codex explored several prompt orders after seeing the data. The trade deserves an independent test before deployment.

## Passing a note between models

A separate test gave the reader a note with true calculations for a neighboring question. The trained model returned that neighbor's answer on 40 of 384 draws. Every one passed the equation checker. Asking the reader to check the note first raised correct answers from 329 to 378. Verified hits fell from 329 to 314.

On the paired RTX transfer test I also gave the reader questions where it needed information from the note. Correct numbers fell from 338 to 324 of 384 even as verified hits rose from 257 to 294. On the synthetic questions with the full facts and the note omitted, both got all 384 right. These small templates test a particular failure mode. They cannot establish general reasoning ability.

## Prior work and limits

[Cobbe and colleagues](https://arxiv.org/abs/2110.14168) studied ranking GSM8K solutions. [Process supervision](https://arxiv.org/abs/2305.20050) evaluates steps, and [self-consistency](https://arxiv.org/abs/2203.11171) aggregates sampled answers. [Prompt Dominance and Asymmetric Verifier Costs](https://arxiv.org/abs/2610.04928) already compares prompts, formats, rewards and test-time selection in GRPO on a 1B model. [Huaitao Gui's GSM8K evaluation](https://github.com/huaitao-gui/gsm8k-reasoning-evaluation) separates final-answer accuracy from reasoning validity. [Benchmark label errors](https://arxiv.org/abs/2103.14749) and [shared errors under paraphrases](https://arxiv.org/abs/2612.11105) also matter here.

This work builds on [my earlier verification experiments](https://github.com/queelius/verification-stack). I checked which answers changed and whether testing equality affected the reward. I also tested how sensitive the comparison was to errors in the answer key. The data cannot establish stability across training seeds or show how the model internally reached its answer.

## Reproduce

Use the public Halo 1.3.0 images and branch `work-gemma`. The [manifest](https://github.com/queelius/halo/blob/work-gemma/competition/submission.yaml) records the commands and every setting. Run inside the corresponding image, writing to fresh scratch outside the checkout.

The paired RTX command in `vllm-0.32.0-1.3.0` accepts either checkpoint ID. Use a fresh process for each.

```bash
python3 -m witness_rl.reader_infer --model google/gemma-4-26B-A4B-it --studies heldout transfer --output-dir "$(mktemp -d)"
python3 -m witness_rl.reader_infer --model queelius/gemma-4-26b-a4b-prepend-ast-witness --studies heldout transfer --output-dir "$(mktemp -d)"
```

In `hopper-1.3.0`, `finetune.command` stages the exact public training groups and checks the recipe and dataset hashes against the training log. It runs `scripts/training/grpo/offline.py` with `witness_rl/configs/offline_grpo_prepend_witness_aws_retrain.yaml`, then merges checkpoint 300. For a new merge, create a `witness_rl.LocalCheckpoint` with its path and file-manifest digest. Pass it to `witness_rl.reader_infer.Generator`. Call `score_heldout()` in the inference image. The public command always loads the pinned release.

For the original generation procedure use `python3 -m witness_rl.rollout --n 8 --seed 42 --with-format-control --output-dir /tmp/gemma_new_pool` in the inference image. New samples can differ. The following CPU commands replay the original nine tables from the archived outputs and the separate study from compact per-draw logs.

```bash
python3 -m witness_rl.reproduce --cache /tmp/gemma_review
python3 -m witness_rl.prompt_study
```

The [prompt study records](https://github.com/queelius/halo/tree/work-gemma/witness_rl/artifacts/prompts) include the plan, run metadata, readings and answer identities. Zero means the reference, equal positive identifiers denote the same other number within one question, and null means missing. The selector uses only identity equality, ordering and equation flags. These compact records omit generated prose. To draw and score new samples after the CPU replay, use one 80 GB A100. The supplementary run used vLLM 0.32.0, Torch 2.13.0 and Transformers 5.19.0.

```bash
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
gsm=/tmp/gemma_review/gsm8k_gold.jsonl
trial="$(mktemp -d)"
python3 -m witness_rl.prompt_infer base "$gsm" "$trial"
python3 -m witness_rl.prompt_infer trained "$gsm" "$trial"
python3 -m witness_rl.prompt_archive "$gsm" "$trial" "$trial/draws.json.gz"
python3 -m witness_rl.prompt_study --input "$trial/draws.json.gz"
```

### Versions

[Halo](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd) · [Gemma 4 26B A4B Instruct](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [trained weights](https://huggingface.co/queelius/gemma-4-26b-a4b-prepend-ast-witness/tree/c7cff2839ae7b28b542262c5929a07034004bd6a) · [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) · [SVAMP](https://huggingface.co/datasets/ChilleD/SVAMP/tree/5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef) · [training and evaluation bundle](https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo/tree/406ad8c48d5286cb71c6a2a4a11651e56833d7f4)

## Files and code

[Base `4d7ae4984b`](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [Checkpoint `c7cff2839a`](https://huggingface.co/queelius/gemma-4-26b-a4b-prepend-ast-witness/tree/c7cff2839ae7b28b542262c5929a07034004bd6a) · [Dataset `406ad8c48d`](https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo/tree/406ad8c48d5286cb71c6a2a4a11651e56833d7f4)

The [submission branch](https://github.com/queelius/halo/tree/work-gemma) contains the [manifest](../competition/submission.yaml), [training configuration](https://github.com/queelius/halo/blob/work-gemma/witness_rl/configs/offline_grpo_prepend_witness_aws_retrain.yaml) and [data preparation code](https://github.com/queelius/halo/blob/work-gemma/witness_rl/rollout.py). We used [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). Use `run.command` on each checkout to score both models. Use `finetune.command` to train from the saved data.

## Platforms used

- Modal supplied one H200 for rollouts, training, controls and historical evaluations. The named Gemma jobs cost about $17.85 in credits. Shared storage is separate.
- Hugging Face hosts the model, data and Space. HF Jobs ran the paired RTX 6000 PRO evaluation and a separate experimental adapter study. Follow-up jobs cost an estimated $1.75 in credits.
- Google Colab supplied an RTX 6000 PRO for replication and note tests, about 5.9 compute units.
- University compute at SIUC supplied one A100 80 GB for about 21 minutes for the paired prompt study. University and local CPUs ran replays and verification.
- GitHub hosts the code. Claude, Codex and Antigravity provided substantial assistance with implementation, analysis and writing. The model generated its own training answers. A deterministic checker supplied the rewards.

Claude Fable 5.2 reviewed the report and post.
