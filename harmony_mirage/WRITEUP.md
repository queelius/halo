# When verified self-training helps GPT-OSS

Team lead: @queelius · Alexander Richard Towell, SIUE · `ft-gpt-oss` · White Circle Halo Competition

A Python program for a coupled recurrence has to work for a horizon far too large to step through. It also has to arrive before the token budget expires. Which part does training improve?

On two families absent from the training pool, our GPT-OSS checkpoint solved **114 of 300** draws. The base solved **71**. Most of that margin came from getting a syntactically valid program to the checker. On later, low-effort problems in those families we saw a smaller set of wins even when both programs returned integers. The clearest gains were on recurrences.

## What we kept

We sampled four solutions per training candidate from the [Unsloth BF16 release](https://huggingface.co/unsloth/gpt-oss-20b-BF16) of GPT-OSS-20B. Only 69 of 350 questions yielded a verified solution. We retained one per solved question in native Harmony format, including analysis and the full final answer. Of the 69, 47 concern walks, 16 subtraction games, three tilings and three congruence counts. The submitted model used no external teacher.

The [Halo SFT recipe](configs/sft_arm2_self_harmony_aws_retrain.yaml) trained rank-16 adapters on completions for three epochs, 27 updates at a peak learning rate of 0.00008. We merged the expert adapters at save time. The model gets a single prompt at test time. It has no access to a program library or the verifier.

## A replication on two families

We chose this split after looking at the broader results. Earlier scores also informed the training schedule. Neither of these families occurs even among the rejected training candidates. Each question has a distinct answer function within family and no match to a retained prompt after masking numbers. On the original 330-question panel, two problems shared a function with training and 132 repeated masked wording. The full panel is a poor test of transfer.

Both checkpoints ran in one H200 job on the Halo 1.3.0 vLLM image, 96 workers, medium effort, temperature 0.7, top-p 0.95, 3,072 generated tokens, 6,144 context. We used seeds 42, 137 and 2026 for each of 100 tasks. A pass requires the exact integer from Python within three seconds. A parseable program alone earns nothing.

| Family | Base | Self Harmony | Difference, percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Coupled recurrences | 22/150 | 52/150 | +20.00 | +11.33 to +29.33 |
| Nonlinear counts | 49/150 | 62/150 | +8.67 | +1.33 to +16.00 |
| Both | 71/300 | 114/300 | +14.33 | +8.33 to +20.33 |

We resampled tasks within family, keeping the three draws together. A whole-task sign flip gave p = 0.000014. We trained once. The intervals condition on these checkpoints and sampled responses.

Base hit the cap 186 times, Self Harmony 152. When only Self Harmony supplied valid syntax, 64 programs passed. When only Base did, 26 passed. That accounts for 38 of 43 net passes. On the 52 paired draws where both supplied valid syntax, the totals were 45 and 50. These groups depend on what the models produced. The [paired reports](evidence/README.md) cannot separate algorithm choice from finishing on time.

## A different test of the same families

We generated a development panel and then 280 confirmation problems, 40 per family. Confirmation excludes prior input structures and same-family answer functions. An independent oracle checked the targets. We selected a checkpoint and prompt using only development scores before scoring confirmation. Both sides selected the request for brief planning. This time we used A100s, low effort, one draw per problem and a 3,072-token cap.

| Confirmation | Base | Self Harmony | Change in points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| All seven families, selected policy | 122/280 | 138/280 | +5.71 | −0.71 to +12.14 |
| Same two families, retrospective | 41/80 | 52/80 | +13.75 | +3.75 to +23.75 |
| Other five, retrospective | 81/200 | 86/200 | +2.50 | −5.50 to +10.50 |

On the two families we gained 15 answers and lost four. Recurrences went from 6 to 16 and counts from 35 to 36. Both programs returned integers on 72 questions. Among those, correct answers rose from 41 to 49. The trained model used 94,861 generated tokens on the 80, up from 83,213. Standard prompting gave 36 versus 48 solves and direct code gave 40 versus 45. The family comparisons are exploratory and share questions. Across all 280, correct answers per million generated tokens were nearly identical, 313 and 314.

The earlier [effort study](probes/README.md) found 25 versus 67 correct at medium effort and 126 versus 114 at low effort at the same nominal budget on a different panel. Those runs also differed in batching and generation limits. A user choosing a system should tune the base model's effort and prompt before deciding what the fine-tune is worth.

## Does keeping analysis matter?

We trained on just the final messages for the same 69 prompts, with either DeepSeek or self-generated solutions. On the original 990 draws the teacher finals scored 128, self finals 237 and Self Harmony 246. The last difference had a paired task interval of −2.12 to +3.94 points. Style and lengths differ. Eight extra teacher messages would be needed to rebuild that auxiliary arm. The submitted checkpoint uses only the pinned public rows.

On 192 GSM8K controls both Base and Self Harmony scored 181. Self final-only scored 18. Supplying three tokens that start the analysis channel raised it to 180. The intervention changed actual token use. On ARC, Base scored 167 and Self Harmony 162 of 192. Preserving analysis matters for how the model begins a response, even though the matched programming totals alone give a weak reason to prefer it.

A [separate solver](probes/COMPILED.md) learned a parser and stored ten extra programs using labels from all families. It solved all 280 confirmation questions. If only these generators matter, use that specialized system. Its input information and inference procedure differ from the checkpoint's.

## Replay

For a CPU audit of the low-effort table, run `python3 -m harmony_mirage.probes.transfer`. It checks the development selection and source identities, pairs tasks by input and seed, and reports all three prompts. See [reproduction notes](probes/REPRODUCE.md) for the other controls.

For the primary result, save [the manifest](../competition/submission.yaml) as `/tmp/submission.yaml`. In the Halo vLLM image run the command in [SUBMISSION.md](../competition/SUBMISSION.md) from the base commit and from `work-gptoss`. Both load the same eight files by digest from the measured revision. A shallow checkout needs the public branch archive. Compare the reports on the submission checkout.

```bash
python3 -m harmony_mirage.paired /tmp/gptoss_base_eval.json /tmp/gptoss_eval.json
```

The manifest's training command first stages and checks the [69 public rows](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/tree/89492053bfde65f18b16f32dbc2214c5856253f6) and then invokes Halo SFT inside the Hopper image. The six-minute estimate per primary evaluation excludes a cold download. vLLM samples can vary with scheduling even at fixed seeds.

## Related work and credit

[Language Models Can Teach Themselves to Program Better](https://arxiv.org/abs/2207.14502) already trains on verified self-generated programs. [CodeRL](https://arxiv.org/abs/2207.01780) uses execution feedback for code generation. [NExT](https://arxiv.org/abs/2404.14662) trains reasoning about program execution. Our contribution is a measured comparison of solution source, Harmony channel choice and response budget on this specific set of generators. We make no priority claim for verified self-training.

The puzzles and exact solvers adapt the unpublished *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. We used OpenAI GPT-OSS, Unsloth, White Circle Halo and vLLM. Codex, Antigravity and Claude contributed to implementation, checks and writing.

## Platforms used

Modal provided H200 compute, about $25 for the original study, $0.87 for the paired rerun and $4.694 for other checks. Nebius Token Factory provided DeepSeek and Qwen for comparison arms, about $3 plus $0.2234 estimated. The submitted arm used $0 of teacher APIs. clab provided independent CPU and A100 checks. Hugging Face hosts the [checkpoint](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage), [dataset](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo) and [Space](https://huggingface.co/spaces/queelius/gptoss-harmony-mirage-arena).
