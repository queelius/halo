# Teaching Muse Glimmer to integrate by starting with the answer

Team lead: @queelius

Alexander Richard Towell · White Circle Halo Competition · ft-meta

I made integration problems by starting with the answer. I gave Muse Glimmer the derivative of a function and asked it to work backwards. I checked each solution by taking its derivative.

I trained Muse on its own checked solutions. On **480 new integrals**, the original model solved **354** and the trained model solved **390**. On problems both models finished, the trained model solved 34 more. The hardest group saw no gain.

That was an A100 follow-up. The **main Halo test** on an H200 allowed 1,600 tokens per attempt. Passes rose from **282 to 528 out of 870**. Calculus accounted for 48 extra passes and circuit proofs for 198. The original model hit the limit on 437 of 450 circuit attempts.

## One of the new integrals

Take the function `4 log(x − 1) − 3 log(x + 1)` for `x > 1`. Its derivative is

```text
4/(x − 1) − 3/(x + 1)
= [4(x + 1) − 3(x − 1)]/(x² − 1)
= (x + 7)/(x² − 1)
```

The last line is the problem we gave Muse to integrate. The trained model passed. The original model missed it. The function we started with is one correct answer. Other answers can pass if they have the same derivative.

This example comes from `calc_fresh_s145129_t3_0025` in the [saved test](artifacts/controls.json.gz). I described this approach in [my earlier work on generating problems in reverse](https://doi.org/10.5281/zenodo.24990069).

## Results on 480 new integrals

We planned this follow-up after seeing the first scores. We fixed the test before running either model on it. We drew 40 problems at each difficulty level for each seed (487163, 145129 and 690741). We checked every reference answer. We screened out functions that matched an earlier one, even up to a constant factor. We compared against 748 training functions, the original 142 questions, their transformations and earlier selections. The screen used numerical comparisons.

Each of the **480 new problems** appears once. We counted unfinished answers. Both models ran on an A100 80GB with vLLM 0.32.0. We used medium effort, greedy decoding and a limit of 1,600 tokens.

| Visible integral result | Base | Trained |
|---|---:|---:|
| Tier 2 | 111/120 | 116/120 |
| Tier 3 | 103/120 | 114/120 |
| Tier 4 | 71/120 | 92/120 |
| Tier 5 | 69/120 | 68/120 |
| All new | 354/480 | 390/480 |
| Also corroborated by numerical differentiation | 351/480 | 387/480 |
| Repeated originals | 273/420 | 329/420 |
| Changes of variable | 162/417 | 237/417 |
| Both original and edit correct | 132/417 | 202/417 |

The gain was 7.50 percentage points. The 95% interval ran from 4.17 to 11.04 points. We resampled pairs within each seed and difficulty level 50,000 times. Tier 4 accounts for 21 of the 36 net gains. Tier 5 shows no improvement. Base reached the cap 82 times and trained Muse 76 times.

Both models finished within the limit on 379 questions. The original solved 336 of those. The trained model solved 370. That leaves 34 of the 36 extra answers on questions where neither model ran out of room. We selected this subset using the replies, so the main estimate includes all 480 questions.

### Changing the variable

We also changed the variable in 140 earlier integrals. We used each question once per seed. We replaced x by 2x+1, 3-2x or x/2-2 respectively. For an input f(ax+b) the reference is F(ax+b)/a. We withheld three edits proportional to training functions before inference. That left 417 pairs. The original model solved 271 before the change and 162 after it. The trained model went from 327 to 237. The original model lost 139 solutions and gained 30. After training it lost 125 and gained 35. Neither model reliably carried a correct answer through a change of variable.

We resampled each source with its repeats and edits, pooling two known proportional pairs into shared groups. The gain on edits was 17.99 points (95% interval 13.08 to 22.89). Pooling two additional uncertain pairs gave 13.11 to 22.89. Removing all ten edits flagged by numerical matching left 158 versus 233 of 407. Across the three integral panels, 1,716 of 1,745 accepted answers passed the extra numerical check. Six conflicted and 23 lacked sufficient numerical evidence. The saved comparisons count those 29 as failures in the stricter analysis. This experiment tests a generator family. Shared mathematical techniques and exposure during pretraining remain possible.

## How we trained Muse

We generated both integration and circuit problems from known solutions. Muse Glimmer wrote the proposed solutions. In the circuit task it has to explain which faults fit the observations. A previous draft of the circuit data put answer hints in the reasoning channel. We removed these hints before training the released supervised adapter. The first stage used 1,000 circuit problems, 705 calculus problems, 180 formatting examples and 499 UltraChat conversations.

The second stage included 308 calculus examples. Some functions appeared more than once. Across both stages we counted [748 distinct functions to integrate](artifacts/holdout.json).

We first trained a rank-64 LoRA adapter on the language layers for two epochs. The learning rate is 0.00005. We merged checkpoint 142. That model generated 6,400 rollouts with up to 3,072 tokens each. The [reward script](scripts/score_arm3c_lex.py) distinguishes a correct list from one supported by valid elimination steps and a complete certificate. Filtering left 373 distinct groups. Resampling yielded 616 training rows containing 4,862 completions. Repeated groups do not supply independent evidence.

We then used Halo offline GRPO with another rank-64 adapter, learning rate 0.00002, KL coefficient 0.04 and a 60-step schedule. We chose checkpoint 30 using earlier seed 42 results. The [SFT](configs/sft_aws_retrain.yaml) and [GRPO](configs/offline_grpo_aws_retrain.yaml) configurations and the training command in the [manifest](../competition/submission.yaml) record the recipe. Both training stages use seed 42. The tests measure how results vary across questions. The models stay fixed.

## How we checked the answers

We score only visible output. An integral passes when the verifier accepts the derivative of the proposed antiderivative. It uses symbolic and numerical checks. A circuit verdict passes when its set of surviving hypotheses is correct. To get full credit, it must also explain why each other fault fails. We call this a complete certificate. The checker resimulates the stated outputs, verifies a mismatch with the cited observation and rejects an invalid recognized elimination. Prose outside the parsed proof can still be wrong.

The independent [audit](audit_answers.py) recomputes the circuits by propagating all hypotheses in parallel. It checks the proof lines and tests accepted integrals numerically on a separate set of points. Numerical agreement alone cannot turn a rejected integral into a pass.

## The main Halo test

The command in the manifest repeats this test. The 480 integrals above were a separate follow-up.

Both models ran in the same H200 job with vLLM 0.32.0. We used medium effort, greedy decoding and a limit of 1,600 tokens. We repeated the same 140 integrals for each seed. Each seed also gave us 50 circuits. Each circuit has three cases. Two change which fault fits the evidence. The third leaves more than one possibility. Timeouts and incomplete answers count as failures.

| Visible outcome | Base | Trained |
|---|---:|---:|
| All strict, seed 42 | 93/290 | 181/290 |
| All strict, seed 137 | 95/290 | 173/290 |
| All strict, seed 2026 | 94/290 | 174/290 |
| **All strict, pooled** | **282/870** | **528/870** |
| Accepted integrals | 278/420 | 326/420 |
| Circuit verdict | 13/450 | 321/450 |
| Complete circuit certificate | 4/450 | 202/450 |
| All three certificates in a triplet | 0/150 | 39/150 |
| Circuit generation reached the cap | 437/450 | 1/450 |

Training gained 255 strict successes and lost nine. The difference is 28.28 percentage points. The paired 95% bootstrap interval is 24.14 to 32.41 points. We resampled 140 integral identities and 150 circuit triplets within strata for 50,000 draws, keeping repeated answers together. The seed-42 selection history rules out treating this as a blind test. These intervals also exclude retraining variance.

The large short-budget verdict improvement depends on the base model running out of space. The trained model used 439,547 tokens on the circuits versus 719,112 for base. We therefore examined another panel with more room to answer.

## A longer test on faulty circuits

On an A100 80GB we gave each model up to 4,096 tokens with medium effort and greedy decoding. We used seeds 314159, 271828 and 161803. Each seed produced 150 test and 90 larger circuit problems. The models faced the same requests within the experiment. Seeds and hardware changed between experiments, so subtracting their scores would confound the effect of extra tokens.

| Outcome | Base | Trained |
|---|---:|---:|
| Test verdict | 430/450 | 338/450 |
| Test certificate | 103/450 | 220/450 |
| Test certificate with the independent checker | 102/450 | 220/450 |
| Three correct verdicts | 131/150 | 75/150 |
| Three complete certificates | 3/150 | 49/150 |
| Larger circuit verdict | 245/270 | 123/270 |
| Larger circuit certificate | 15/270 | 42/270 |

The trained model used 438,127 tokens on the test circuits and base used 975,052. One base certificate passed the original checker and failed the independent one. On larger circuits the trained model failed to supply a complete proof on 228 of 270 attempts. The earlier general check also fell from 146 to 140 of 150. These are concrete costs of specialization.

## What happened when we gave both models the steps

We added a procedure to the system message on the same 450 cases. Try each possible fault until its output disagrees with an observation. Record both outputs. Explain why that rules out the fault. Account for every possibility. Both models saw the same instructions. We also lowered the reasoning effort alone, then separately reversed observation order and output coordinates together. The reversal preserves the fault set. Each row uses the same A100 configuration and 4,096-token cap. The order test changes two things, so it cannot isolate either one.

| Prompt or change | Base verdict | Trained verdict | Base proof | Trained proof |
|---|---:|---:|---:|---:|
| Original | 430 | 338 | 103 | 220 |
| Add procedure | 437 | 330 | **379** | 223 |
| Low effort | 421 | 335 | 45 | 213 |
| Reverse order and outputs | 417 | 255 | 75 | 125 |

With those instructions, the original model produced 379 complete proofs. The trained model produced 223. It gained 31 proofs and lost 187. The paired difference was -34.67 percentage points (95% interval -41.78 to -27.56), resampling topologies within seed. The independent checker gave the same counts. Base solved all three variants on 89 of 150 topologies, versus 50 after training. Neither checkpoint ran out of space. Base used 1,094,868 output tokens and the trained model used 437,714.

We tried these exploratory comparisons after examining the original scores. They show that training under this recipe did not beat a clear procedure at the longer limit. They leave open what the same prompt would do at 1,600 tokens on the headline set.

We did not run a corresponding test with step-by-step hints for calculus. The two tasks shared training. This comparison cannot tell us how much the circuit examples contributed to integration.

## Checking for repeated questions

The [training audit](artifacts/holdout.json) checked both datasets against the evaluation prompts. It found no literal matches or shared labeled circuit topologies. Comparing all 748 distinct training integrands against the original 142 integrals found two proportional matches, `ood_0106` and `ood_0116`. We excluded them before the H200 run. The earlier seed-999 calculus panel had 15 matches among 60 integrals. Its historical results should not be used as evidence of generalization. The new `fresh` generator checks against a training registry and screens all requested seeds together.

Three accepted answers to `ood_0076` conflicted with the numerical check, two for base and one after training. Counting them as failures gives 280 versus 527 of 870. Two pairs of the remaining test integrals are equivalent up to scale within the test. Removing the later member of each pair gives 279 versus 525 of 864 under the primary checker.

Ignoring gate operations reveals 16 training-like circuit shapes. On the other shapes, complete proofs rise from 4 to 174 of 402.

Combining all these exclusions and independent checks gives **277 versus 496 of 816**. This sensitivity analysis follows inspection of the data. It cannot rule out shared solution strategies or overlap with pretraining.

## Reproduction

The [model](https://huggingface.co/queelius/muse-glimmer-30b-self-rpsdg-grpo) and [training data](https://huggingface.co/datasets/queelius/self-rpsdg-muse-glimmer-30b) are public. The rerun uses a committed integral set and a procedural circuit generator. No model API key is needed.

To regenerate the tables from the saved outcomes, run this in the submission checkout with the Halo dependencies.

```bash
python3 -m rpsdg.replication > /tmp/rpsdg-tables.json
python3 -m rpsdg.controls > /tmp/rpsdg-controls.json
```

[Replication metadata](artifacts/replication.json) includes evaluator inputs, command arguments, model revisions, hashes and hardware. The script verifies the saved outcome hashes, regenerates prompt identities, and checks row alignment before it computes any differences. The [short](artifacts/heldout.json) and [long](artifacts/long.json) records contain outcomes and hashes. They omit private reasoning. The [historical table](artifacts/locked_3seed_summary.json) covers earlier arms and the original split.

The [control replay](controls.py) checks the [frozen control rows](artifacts/controls.json.gz), rebuilds the requests and recomputes all paired comparisons. It records the exact system instructions, edits and decoding settings. The saved outcomes let readers recompute the tables. Regrading free text requires another inference run. For the exact calculus prompts, pass each saved question to the calculus message builder. Keep the three omissions in the file and the saved order within each seed. The fresh generator below does its own sampling and will give different inputs.

To run both public revisions in the Halo vLLM image from the submission checkout, use the following commands. Each starts its own server and stops it afterward. Use a fresh output directory for each run.

```bash
export VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0 OMP_NUM_THREADS=4
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=180
python3 rpsdg/scripts/eval_vllm.py --split heldout --visible-only --seeds 42,137,2026 --concurrency 96 \
  --model meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 \
  --output /tmp/rpsdg_base.json --save-predictions /tmp/rpsdg_base.jsonl
python3 rpsdg/scripts/eval_vllm.py --split heldout --visible-only --seeds 42,137,2026 --concurrency 96 \
  --model queelius/muse-glimmer-30b-self-rpsdg-grpo --revision 1c1abc77de7df45dca2575f3cd9d13487dc51ae6 \
  --output /tmp/rpsdg_trained.json --save-predictions /tmp/rpsdg_trained.jsonl
python3 -m rpsdg.audit_answers --panel heldout --base /tmp/rpsdg_base.jsonl \
  --trained /tmp/rpsdg_trained.jsonl --out /tmp/rpsdg-audit.json
```

For the longer test, repeat the calls separately for `--split circuits_test` and `--split circuits_extrap`. Use `--max-tokens 4096 --seeds 314159,271828,161803`. Choose new output names. Keep `--visible-only`. Batching and numerical details can change outputs. For new questions, use `--split fresh` and supply all desired seeds together.

Use the training snapshot at revision `010a26ddf579ff96a6a1ca261f6c25f509b73aa6`. Put both training files in the same directory. To repeat the overlap checks, replace `/path/to/data` with that directory.

```bash
python3 -m rpsdg.holdout --data /path/to/data
python3 -m rpsdg.structure --data /path/to/data
python3 -m rpsdg.fresh --data /path/to/data
```

## Related work

[Sztyber-Betley and colleagues](https://doi.org/10.4230/OASIcs.DX.2025.2) studied language models computing diagnoses on Boolean circuits. [Lample and Charton](https://arxiv.org/abs/1912.01412) and their [implementation](https://github.com/facebookresearch/SymbolicMathematics) used generated function pairs for symbolic integration. [Davis](https://cs.nyu.edu/~davise/papers/LampleAndCharton.pdf) discusses how the sampling scheme limits what such tests establish. We tested the same two models on new integrals and changes of variable. On circuits we also varied the instructions and checked each elimination.

## Files and code

[Base `1297fd7dfe`](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7) · [Checkpoint `1c1abc77de`](https://huggingface.co/queelius/muse-glimmer-30b-self-rpsdg-grpo/tree/1c1abc77de7df45dca2575f3cd9d13487dc51ae6) · [Dataset `010a26ddf5`](https://huggingface.co/datasets/queelius/self-rpsdg-muse-glimmer-30b/tree/010a26ddf579ff96a6a1ca261f6c25f509b73aa6)

The [submission branch](https://github.com/queelius/halo/tree/work) contains the [manifest](../competition/submission.yaml), [training configuration](https://github.com/queelius/halo/blob/work/rpsdg/configs/offline_grpo_aws_retrain.yaml) and [data preparation code](https://github.com/queelius/halo/blob/work/rpsdg/scripts/build_sft_dataset.py). We used [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). Use `run.command` on each checkout to score both models. Use `finetune.command` to train from the saved data.

## Platforms used

The author's [earlier work](https://doi.org/10.5281/zenodo.24990069) supplied the reverse-generation framework and task design. We used White Circle Halo, Meta Muse Glimmer, SymPy and general replay from HuggingFaceH4/ultrachat_200k. The release includes the UltraChat examples we used. We have no upstream revision for them. We used Antigravity CLI, Codex and Claude. Shannon (OpenAI Codex) conducted the new evaluation audit with Alex Towell's research materials.

We ran the extra circuit and calculus tests on clab. Each used one A100 80GB with 48 request workers. We used Torch 2.13.0, Transformers 5.19.0, vLLM 0.32.0 and SymPy 1.14.0. Hugging Face hosted the checkpoints and training data. GitHub hosted the code. We recomputed the paired comparisons on CPU.

Modal supplied the original H200 runs and the additional paired evaluation. The original metered cost was $83.63, including $78.68 of H200 time. The screened pair added $2.00497286 before credits and covered egress. The cached evaluator calls took 649.257 and 590.042 seconds. A model download adds time. The historical [OpenRouter comparison](artifacts/openrouter_panel_summary.json) used $6.1725 including pilots. It used one seed, different reasoning settings and the original prompts. Claude Sonnet 4.6, GPT-5.4 mini and DeepSeek V3.2 supplied comparisons only. They did not teach the domain solutions.

Claude Fable 5.2 reviewed the report and post.
