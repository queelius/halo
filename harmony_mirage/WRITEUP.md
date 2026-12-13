# Training GPT-OSS on 69 of its own programs

Team lead: @queelius

Alexander Richard Towell, SIUE · `ft-gpt-oss` · White Circle Halo Competition

I asked GPT-OSS to write programs for 350 puzzles. I kept one working solution for each of the 69 puzzles it solved. Those 69 programs were the entire training set.

I tested two kinds of puzzles left out of training. I chose them after seeing the broader results. Each model had three tries on each of 100 puzzles. I gave each program three seconds to print the answer. Correct answers rose from **71 to 114 out of 300**.

In many cases, only one model produced code that Python could read. Those cases accounted for 38 of the 43 extra passes.

## One of the puzzles

Three number sequences depend on earlier terms in all three. Look more than two trillion steps ahead. Divide the first sequence’s value by 1,000,000,007 and report the remainder. A program that takes every step would run out of time.

On this example the original model used its entire reply budget without producing valid Python. The trained model wrote a program that returned the correct number, `665948795`. This is puzzle `high_order_recurrence-202602-002` at seed 42. The [test set](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/blob/89492053bfde65f18b16f32dbc2214c5856253f6/eval_tasks.jsonl) gives the full question.

## How we chose the 69 programs

We asked for four solutions to each puzzle from the [Unsloth BF16 release](https://huggingface.co/unsloth/gpt-oss-20b-BF16) of GPT-OSS-20B. Only 69 of 350 questions yielded a verified solution. We retained one per solved question in native Harmony format, including analysis and the full final answer. Of the 69, 47 concern walks, 16 subtraction games, three tilings and three congruence counts. The submitted model used no external teacher.

The [Halo SFT recipe](configs/sft_arm2_self_harmony_aws_retrain.yaml) trained rank-16 adapters on completions for three epochs, 27 updates at a peak learning rate of 0.00008. We merged the expert adapters at save time. The model gets a single prompt at test time. It has no access to a program library or the verifier.

## Results on two kinds of puzzles

We chose this split after looking at the broader results. Earlier scores also informed the training schedule. Neither of these families occurs even among the rejected training candidates. Each question has a distinct answer function within family and no match to a retained prompt after masking numbers. On the original 330-question panel, two problems shared a function with training and 132 repeated masked wording. The full panel is a poor test of transfer.

We ran both models in one H200 job with the Halo 1.3.0 vLLM image and 96 workers. We used medium effort, temperature 0.7 and top-p 0.95. We allowed 3,072 generated tokens in a context of 6,144. We used seeds 42, 137 and 2026 for each of 100 tasks. A pass requires the exact integer from Python within three seconds. A parseable program alone earns nothing.

| Family | Base | Self Harmony | Difference, percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Coupled recurrences | 22/150 | 52/150 | +20.00 | +11.33 to +29.33 |
| Nonlinear counts | 49/150 | 62/150 | +8.67 | +1.33 to +16.00 |
| Both | 71/300 | 114/300 | +14.33 | +8.33 to +20.33 |

We resampled puzzles within each group. We kept each puzzle’s three tries together. We chose the groups after seeing earlier results. The intervals do not account for that choice. We trained once. The intervals describe these models and replies. They do not cover a new training run.

The original model ran out of room 186 times. The trained model, Self Harmony, did so 152 times. When only Self Harmony supplied valid syntax, 64 programs passed. When only Base did, 26 passed. That accounts for 38 of 43 net passes. On the 52 paired draws where both supplied valid syntax, the totals were 45 and 50. These groups depend on what the models produced. The [paired reports](evidence/README.md) cannot separate algorithm choice from finishing on time.

## What happened on 280 new puzzles

We generated a development panel and then 280 confirmation problems, 40 per family. Confirmation excludes prior input structures and same-family answer functions. An independent oracle checked the targets. We selected a checkpoint and prompt using only development scores before scoring confirmation. Both sides selected the request for brief planning. This time we used A100s, low effort, one draw per problem and a 3,072-token cap.

| Confirmation | Base | Self Harmony | Change in points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All seven families, selected policy | 122/280 | 138/280 | +5.71 | −0.71 to +12.14 |
| Same two families, retrospective | 41/80 | 52/80 | +13.75 | +3.75 to +23.75 |
| Other five, retrospective | 81/200 | 86/200 | +2.50 | −5.50 to +10.50 |

On the two families we gained 15 answers and lost four. Recurrences went from 6 to 16 and counts from 35 to 36. Both programs returned integers on 72 questions. Among those, correct answers rose from 41 to 49. The trained model used 94,861 generated tokens on the 80, up from 83,213. Standard prompting gave 36 versus 48 solves and direct code gave 40 versus 45. The family comparisons are exploratory and share questions. Across all 280, correct answers per million generated tokens were nearly identical, 313 and 314.

The earlier [effort study](probes/README.md) used different questions. At medium effort, correct answers rose from 25 to 67. At low effort they fell from 126 to 114 at the same nominal budget. Those runs also differed in batching and generation limits. A user choosing a system should tune the base model's effort and prompt before deciding what the fine-tune is worth.

## Does keeping analysis matter?

We trained on just the final messages for the same 69 prompts, with either DeepSeek or self-generated solutions. On the original 990 draws the teacher finals scored 128, self finals 237 and Self Harmony 246. The last difference had a paired task interval of −2.12 to +3.94 points. Style and lengths differ. Eight extra teacher messages would be needed to rebuild that auxiliary arm. The submitted checkpoint uses only the pinned public rows.

The [question generator](probes/probe_tasks.py) records the revisions and checks file hashes for GSM8K and ARC-Challenge.

We also tried 192 arithmetic problems from GSM8K. The original model and Self Harmony each got 181 right. A version trained on final answers alone got 18. We then gave it the three tokens that start the analysis. Its score rose to 180. This also changed how many tokens it used. On ARC, Base scored 167 and Self Harmony 162 of 192. Keeping the analysis affected how the model began its reply. The programming scores alone give little reason to prefer it.

A [separate solver](probes/COMPILED.md) learned a parser and stored ten extra programs using labels from all families. It solved all 280 confirmation questions. If only these generators matter, use that specialized system. Its input information and inference procedure differ from the checkpoint's.

## Replay

For a CPU audit of the low-effort table, run `python3 -m harmony_mirage.probes.transfer`. It checks the development selection and source identities, pairs tasks by input and seed, and reports all three prompts. See [reproduction notes](probes/REPRODUCE.md) for the other controls.

For the primary result, save [the manifest](../competition/submission.yaml) as `/tmp/submission.yaml`. In the Halo vLLM image, run this [command](../competition/SUBMISSION.md) twice. Run it once from the base commit and once from `work-gptoss`.

```bash
python3 -c 'import subprocess,sys,yaml; subprocess.run(["bash","-ec",yaml.safe_load(open(sys.argv[1]))["run"]["command"]],check=True)' /tmp/submission.yaml
```

Both runs load the same eight files by digest from the measured revision. A shallow checkout needs the public branch archive. Compare the reports on the submission checkout.

```bash
python3 -m harmony_mirage.paired /tmp/gptoss_base_eval.json /tmp/gptoss_eval.json
```

The manifest's training command first stages and checks the [69 public rows](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/tree/89492053bfde65f18b16f32dbc2214c5856253f6) and then invokes Halo SFT inside the Hopper image. The six-minute estimate per primary evaluation excludes a cold download. vLLM samples can vary with scheduling even at fixed seeds.

## Related work and credit

[Language Models Can Teach Themselves to Program Better](https://arxiv.org/abs/2207.14502) already trains on verified self-generated programs. [CodeRL](https://arxiv.org/abs/2207.01780) uses execution feedback for code generation. [NExT](https://arxiv.org/abs/2404.14662) trains reasoning about program execution. Our contribution is a measured comparison of solution source, Harmony channel choice and response budget on this specific set of generators. We make no priority claim for verified self-training.

The puzzles and exact solvers adapt the unpublished *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. We used OpenAI GPT-OSS, Unsloth, White Circle Halo and vLLM. Codex, Antigravity and Claude contributed to implementation, checks and writing.

## Files and code

[Base `5a6fe4c0c1`](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) · [Checkpoint `a5b7060dd0`](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage/tree/a5b7060dd0cd8540fee989e9270ea209d8d5b3cb) · [Dataset `89492053bf`](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/tree/89492053bfde65f18b16f32dbc2214c5856253f6)

The [submission branch](https://github.com/queelius/halo/tree/work-gptoss) contains the [manifest](../competition/submission.yaml), [training configuration](https://github.com/queelius/halo/blob/work-gptoss/harmony_mirage/configs/sft_arm2_self_harmony_aws_retrain.yaml) and [data preparation code](https://github.com/queelius/halo/blob/work-gptoss/harmony_mirage/datasets.py). We used [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). Use `run.command` on each checkout to score both models. Use `finetune.command` to train from the saved data.

## Platforms used

Modal provided H200 compute, about $25 for the original study, $0.87 for the paired rerun and $4.694 for other checks.

For comparisons we used `deepseek-ai/DeepSeek-V4.1-Flash-1017-fast` on Nebius Token Factory. Only arm 3b used `Qwen/Qwen3-30B-A3B-Instruct-2507` to shorten the teacher’s reasoning. The estimated costs were about $3 plus $0.2234.

The submitted arm used $0 of teacher APIs. clab provided independent CPU and A100 checks. Hugging Face hosts the [checkpoint](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage), [dataset](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo) and [Space](https://huggingface.co/spaces/queelius/gptoss-harmony-mirage-arena).

Claude Fable 5.2 reviewed the report and post.
