# Paired H200 evaluation on two families absent from training

We trained on 69 verified solutions sampled from GPT-OSS. Each kept its analysis and final answer in the original Harmony format. For the main comparison we used the existing `eval_ood_family` split. The candidate training pool of 350 questions contains neither family. All 100 evaluation questions have distinct same-family answer functions, and none repeats the wording of a selected training question after masking numbers.

This is a replication. Earlier scores on these same questions were known when we chose the split. We changed the training schedule after a previous pilot and trained once with that schedule. The uncertainty intervals describe variation across these tasks, conditional on both checkpoints and the observed generations.

| Questions | Base | Self Harmony | Change in percentage points | 95% paired task interval |
| --- | ---: | ---: | ---: | ---: |
| Coupled recurrences | 22/150 | 52/150 | +20.00 | +11.33 to +29.33 |
| Nonlinear counts | 49/150 | 62/150 | +8.67 | +1.33 to +16.00 |
| Both | 71/300 | 114/300 | +14.33 | +8.33 to +20.33 |

Self Harmony solved more draws on 39 questions, fewer on 11 and the same number on the other 50. At least one correct answer appeared on 45 questions for Base and 63 for Self Harmony. Twenty-five questions changed from no successes to at least one, and seven went the other way. Swapping the two checkpoints' three-draw totals independently within each question gives a two-sided randomization p-value of 0.000014 for the overall change.

## What changed in the outputs?

Both models used the same 3,072-token ceiling. Base produced 789,644 completion tokens and reached the ceiling 186 times. Self Harmony produced 769,187 and reached it 152 times. The largest visible change was how often the checker received a syntactically valid program. This flag excludes missing and syntax-error responses. A response can still fail to execute, time out or print the wrong result.

| Syntactically valid program | Paired draws | Base correct | Self Harmony correct |
| --- | ---: | ---: | ---: |
| Neither | 135 | 0 | 0 |
| Base alone | 32 | 26 | 0 |
| Self Harmony alone | 81 | 0 | 64 |
| Both | 52 | 45 | 50 |

The two middle rows account for 38 of the 43 net additional passes. These groups depend on what each model generated. Conditioning on them cannot establish a causal mechanism or separate algorithmic ability from format and time limits. See the [independent effort and channel checks](../probes/README.md) for controlled changes in those conditions.

## Recompute the comparison

```bash
d=harmony_mirage/evidence/heldout
python3 -m harmony_mirage.paired "$d/base.json.gz" "$d/trained.json.gz"
```

The [protocol](heldout/protocol.json) records timings, evaluator hashes, trained model file checks and the earlier-to-current comparisons. [Checksums](heldout/sources.json) cover the two complete score logs and protocol. Each report contains the pinned model ID and revision. The evaluator at `413808a5232a8591c3ae4ea2be9d1f81950cded9` checked fenced Python with no input and three seconds per execution. We used one H200 and the Halo image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Each model used medium effort, temperature 0.7, top-p 0.95, context 6,144, seeds 42, 137 and 2026, and 96 workers.

With cached weights, the Base call took 307.44 seconds and Self Harmony took 291.81. They ran in that order in a single job, taking 599.31 seconds combined. The timings exclude source staging and downloading weights. The [manifest](../../competition/submission.yaml) selects the model by checkout and stages the same evaluator revision in each. We tested that wrapper separately on both clean local revisions up to the inference boundary. The paid job launched the two evaluator calls directly against the frozen source files.

The historical four-worker evaluation on all 330 questions included this split. On these 100 questions it gave 72/300 and 106/300. Different serving conditions can change outcomes even with the same seed. For historical reproduction, use the original released reports and the instructions below.

## Controls with matched training prompts

Does the benefit of Self Harmony depend on its analysis channel? The original self and teacher runs differed in task selection, training steps and outputs. These additional controls use exactly the same 69 prompts in the same order. They use the original three-epoch schedule with seed 42, 27 steps, learning rate 0.00008 and rank-16 LoRA on one H200 with Halo 1.3.0.

| SFT target | Correct / 990 | Mean generated tokens | Length stops | Supervised tokens over training |
| --- | ---: | ---: | ---: | ---: |
| DeepSeek final message | 128 | 476.8 | 9 | 97,749 |
| Base model final message | 237 | 745.8 | 3 | 136,518 |
| Base model analysis and final message | 246 | 2,619.9 | 602 | 508,569 |

The final-only arms remove the analysis field's contents. They keep the complete verified final message, including any text outside the Python block. The self arm retains the submitted model's original 69 final messages. The teacher arm uses 61 final messages from the full teacher set, six previously verified solutions whose complete reasoning was too long, and two more verified solutions from additional sampling on the missing prompts. Those two used the same DeepSeek-V4.1-Flash teacher on Nebius and passed on attempts 5 and 13. The 69 tasks include 47 walks, 16 subtraction games, three tilings and three congruence counts. The solutions differ in style and length. This comparison does not isolate teacher identity from these differences.

On these fixed tasks, self final messages lead teacher final messages by 11.01 percentage points. The 95% paired bootstrap interval is 8.59 to 13.43. Adding analysis to self final messages changes the estimate by +0.91 points, with interval −2.12 to +3.94. This interval permits both signs. The distribution across families changes sharply. Analysis helps on coupled recurrences (59 versus 2 successes in 195) and hurts on modular counts (3 versus 25 in 120). One training seed leaves uncertainty about new training runs.

### Verify the matched controls

The three compressed JSON reports here preserve each task ID, prompt hash, seed, score, length and format flags. `sources.json` gives checksums for both the original reports and the reduced logs. The three control reports use 96 concurrent requests in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. The original submitted reports used four. With both settings the champion used exactly the same checkpoint. Its aggregate was 242 with four and 246 with 96, while 202 individual task-seed outcomes changed. Concurrent serving and the seed need to be reported together. This comparison cannot attribute all variation to worker count alone.

Run the following from the checkout. The first contrast is self minus teacher, with final messages only. The second compares full self traces with self final messages.

```bash
d=harmony_mirage/evidence
python3 -m harmony_mirage.paired "$d/teacher.json.gz" "$d/self.json.gz"
python3 -m harmony_mirage.paired "$d/self.json.gz" "$d/champion.json.gz"
```

The paired test swaps each whole task, including all three seeds, between model conditions. The bootstrap draws whole tasks with replacement within each split and family. Both distributions are computed by discrete convolution. The reported intervals are empirical bootstrap percentiles. Comparisons by family are descriptive.

For the original 330-question comparison, download `trajectories.tar.gz` and `mirage1/datasets_full/sft_arm2_self_harmony.jsonl` from the [pinned dataset](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/tree/89492053bfde65f18b16f32dbc2214c5856253f6). From the checkout, set `DATA` to the root of that local snapshot. Only score logs are needed for the first command after extraction.

```bash
work=$(mktemp -d)
base=mirage_evals/m1/evals/base-base-intersection-all-42-137-2026.json
trained=mirage_evals/m2/evals/self_harmony-base-full-all-42-137-2026.json
tar -xzf "$DATA/trajectories.tar.gz" -C "$work" "$base" "$trained"
python3 -m harmony_mirage.paired "$work/$base" "$work/$trained"
python3 -m harmony_mirage.separation "$work/$base" "$work/$trained" --training "$DATA/mirage1/datasets_full/sft_arm2_self_harmony.jsonl" --workers 4
```

The separation command checks all 350 training-pool and 330 test labels against an independent oracle at the actual target horizons. It also compares same-family answer functions at every positive horizon. This catches equivalent mathematical questions with different problem parameters and target indices. Seven evaluation functions also occur in the candidate training pool, two in the selected 69. Dropping all seven leaves 239/969 versus 117/969 for a gain of 12.59 points. This check does not rule out shared phrasing or similar algorithms in the same family.

## How close were the test questions?

The original test prompts and solutions use the same family generators throughout. Distinct problem parameters can still produce similar text. We therefore compared each user question with all 69 selected training questions, excluding the common system instruction. The script splits case-folded text into words, decimal numerals and individual punctuation marks. It then checks exact token equality, equality after masking decimal numerals and the minimum token-level Levenshtein distance divided by the longer question's length. These are diagnostic definitions. The competition's similarity test may differ.

Download `eval_tasks.jsonl` from the same pinned snapshot as the score logs and use the paths above.

```bash
python3 -m harmony_mirage.proximity "$work/$base" "$work/$trained" --training "$DATA/mirage1/datasets_full/sft_arm2_self_harmony.jsonl" --tasks "$DATA/eval_tasks.jsonl" > "$work/proximity.json"
```

No question was identical after tokenization. After masking decimal numerals, 132 repeated training wording. These questions account for 84 of the 125 additional successful draws. The remaining gain depends on how much separation is required.

| Included test questions | Tasks | Base solves | Self Harmony solves | Gain in points | 95% paired task interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 330 | 117 | 242 | 12.63 | 10.10 to 15.15 |
| Same masked wording | 132 | 25 | 109 | 21.21 | 17.93 to 24.75 |
| Different masked wording | 198 | 92 | 133 | 6.90 | 3.54 to 10.44 |
| More than 5% token edits | 276 | 111 | 214 | 12.44 | 9.66 to 15.22 |
| More than 10% token edits | 223 | 92 | 133 | 6.13 | 3.14 to 9.27 |
| More than 20% token edits | 184 | 91 | 132 | 7.43 | 3.80 to 11.23 |
| More than 50% token edits | 170 | 91 | 132 | 8.04 | 4.12 to 12.16 |

Each task supplies three draws. The thresholds are exploratory. Removing any one family leaves gains ranging from 7.13 to 14.47 points, with the smallest gain after removing twisted walks. Since similar wording and task family covary, this screen cannot estimate the isolated effect of wording. The [A100 follow-up](../probes/README.md) tests prompt changes directly, as well as decoding effort and retention of unrelated skills.

## Rebuild final-message controls

Use `harmony_mirage.matched` on Linux x86-64 with seccomp available. It rejects missing, duplicate or failing solutions. The teacher command also needs the eight supplemental verified final messages. These are separate from the pinned primary training data. The original 69-message Self Harmony reproduction uses only public files.

```bash
sft="$DATA/mirage1/datasets_full"
self="$sft/sft_arm2_self_harmony.jsonl"
python3 -m harmony_mirage.matched --reference "$self" --solutions "$self" --output "$work/self/sft_arm2_self_harmony.jsonl"
python3 -m harmony_mirage.matched --reference "$self" --solutions "$sft/sft_arm1_frontier_code_only.jsonl" "$SUPPLEMENT/extra_teacher.jsonl" --output "$work/teacher/sft_arm1_frontier_code_only.jsonl"
```

The historical Modal runner uses its arm names to resolve filenames. For the new control run the `self_harmony` slot contains the self **final-only** file. The champion evaluation reads its original checkpoint from `mirage2`. The source paths in `sources.json` distinguish the two. The controls used the same `--matching full` recipe and `--split all --seeds 42,137,2026 --workers 96` at evaluation. The new control checkpoints are separate from the submitted model.
