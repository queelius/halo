# When the model must show why the other answers fail

Team lead: @queelius

Alexander Richard Towell · White Circle Halo Competition · ft-meta

Before training Muse Glimmer, try giving it the procedure. On 450 circuits at 4,096 tokens, training increased the number of complete proofs from 103 to 220 under the original prompt. When we gave both checkpoints the same short procedure, **base Muse produced 379 proofs and the trained model produced 223**. A simulator can solve these circuits exactly.

Training did help Muse finish inside a smaller budget on the original prompt. At 1,600 tokens, it improved from 282 to 528 strict successes in 870 trials. The clearest evidence beyond shorter answers came from a separate test of 480 new integrals. The trained model solved 390 and the base solved 354.

## What changed

We generated integrals and faulty digital circuits from known solutions. The domain text came from Muse Glimmer itself. A previous draft of the circuit data put answer hints in the reasoning channel. We removed these hints before training the released supervised adapter. Its data contain 1,000 circuit, 705 calculus and 180 formatting examples plus 499 general replay turns from UltraChat.

The first stage trains a rank-64 LoRA adapter on the language layers for two epochs. The learning rate is 0.00005. We merged checkpoint 142. That model generated 6,400 rollouts with up to 3,072 tokens each. The [reward script](scripts/score_arm3c_lex.py) distinguishes a correct list from one supported by valid elimination steps and a complete certificate. Filtering left 373 distinct groups. Resampling yielded 616 training rows containing 4,862 completions. Repeated groups do not supply independent evidence.

The second stage uses Halo offline GRPO with another rank-64 adapter, learning rate 0.00002, KL coefficient 0.04 and a 60-step schedule. We chose checkpoint 30 using earlier seed 42 results. The [SFT](configs/sft_aws_retrain.yaml) and [GRPO](configs/offline_grpo_aws_retrain.yaml) configurations and the training command in the [manifest](../competition/submission.yaml) record the recipe. Both training stages use seed 42. The experiments below measure variation over questions with fixed weights.

## What the checkers require

We score only visible output. An integral passes when the verifier accepts the derivative of the proposed antiderivative. It uses symbolic and numerical checks. A circuit verdict passes when its set of surviving hypotheses is correct. A strict circuit solution must also account for every rejected hypothesis. The checker resimulates the stated outputs, verifies a mismatch with the cited observation and rejects an invalid recognized elimination. Prose outside the parsed proof can still be wrong.

The independent [audit](audit_answers.py) recomputes the circuits by propagating all hypotheses in parallel. It checks the proof lines and tests accepted integrals numerically on a separate set of points. Numerical agreement alone cannot turn a rejected integral into a pass.

## Paired evaluation in the Halo image

We ran both published model revisions in the same H200 job with vLLM 0.32.0, medium reasoning effort, greedy decoding and a 1,600-token limit. Each seed repeats the same 140 integrals. Each also generates 50 circuit triplets. A triplet shares a topology across two counterfactual cases and one ambiguous case. We kept all timeouts and incomplete answers in the denominator.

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

## More room to answer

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

## A better instruction reverses the result

We added a procedure to the system message on the same 450 cases. It tells Muse to simulate each candidate until the first mismatch, copy both bit strings, show the elimination and account for every candidate. Both models saw the same instructions. We also lowered the reasoning effort alone, then separately reversed observation order and output coordinates together. The reversal preserves the fault set. Each row uses the same A100 configuration and 4,096-token cap. The order test changes two things, so it cannot isolate either one.

| Prompt or change | Base verdict | Trained verdict | Base proof | Trained proof |
|---|---:|---:|---:|---:|
| Original | 430 | 338 | 103 | 220 |
| Add procedure | 437 | 330 | **379** | 223 |
| Low effort | 421 | 335 | 45 | 213 |
| Reverse order and outputs | 417 | 255 | 75 | 125 |

With the procedure, training gained 31 proofs and lost 187. The paired difference was -34.67 percentage points (95% interval -41.78 to -27.56), resampling topologies within seed. The independent checker gave the same counts. Base solved all three variants on 89 of 150 topologies, versus 50 after training. Neither checkpoint ran out of space. Base used 1,094,868 output tokens and the trained model used 437,714.

We tried these exploratory comparisons after examining the original scores. They show that training under this recipe did not beat a clear procedure at the longer limit. They leave open what the same prompt would do at 1,600 tokens on the headline set.

## New integrals and matched changes of variable

We fixed the follow-up before inference, after seeing the earlier integral scores. We drew 40 integrands per tier for each of seeds 487163, 145129 and 690741. We skipped failed reference checks and numerical matches up to scale against 748 training integrands, the 142 original questions, the coordinate controls and previously selected examples. Each of the **480 fresh questions** appears once. The models used an A100 80GB, vLLM 0.32.0, medium effort, greedy decoding and a 1,600-token cap. All rows include unfinished answers.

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

Training fixed 56 fresh cases and broke 20. The gain was 7.50 points (95% interval 4.17 to 11.04, 50,000 paired draws within seed and tier). Tier 4 accounts for 21 of the 36 net gains. Tier 5 shows no improvement. Base reached the cap 82 times and trained Muse 76 times. The 379 questions where both finished below the cap account for 34 net gains, from 336 to 370. This breakdown conditions on model behavior, so the estimate above uses all 480 questions.

For the coordinate test we repeated the same 140 screened sources once per seed. We replaced x by 2x+1, 3-2x or x/2-2 respectively. For an input f(ax+b) the reference is F(ax+b)/a. We withheld three edits proportional to training functions before inference. On the remaining 417 pairs, base fell from 271 originals to 162 edits, and trained Muse fell from 327 to 237. The edit lost 139 solutions and gained 30 for base. After training it lost 125 and gained 35. Neither model reliably carried a correct answer through a change of variable.

We resampled each source with its repeats and edits, pooling two known proportional pairs into shared groups. The gain on edits was 17.99 points (95% interval 13.08 to 22.89). Pooling two additional uncertain pairs gave 13.11 to 22.89. Removing all ten edits flagged by numerical matching left 158 versus 233 of 407. Across the three integral panels, 1,716 of 1,745 accepted answers passed the extra numerical check. Six conflicted and 23 lacked sufficient numerical evidence. The saved comparisons count those 29 as failures in the stricter analysis. This experiment tests a generator family. Shared mathematical techniques and exposure during pretraining remain possible.

## Overlap and robustness

The [training audit](artifacts/holdout.json) checked both datasets against the evaluation prompts. It found no literal matches or shared labeled circuit topologies. Comparing all 748 distinct training integrands against the original 142 integrals found two proportional matches, `ood_0106` and `ood_0116`. We excluded them before the H200 run. The earlier seed-999 calculus panel had 15 matches among 60 integrals. Its historical results should not be used as evidence of generalization. The new `fresh` generator checks against a training registry and screens all requested seeds together.

Three accepted answers to `ood_0076` conflicted with the numerical check, two for base and one after training. Counting them as failures gives 280 versus 527 of 870. Two pairs of the remaining test integrals are equivalent up to scale within the test. Removing the later member of each pair gives 279 versus 525 of 864 under the primary checker. Ignoring gate operations reveals 16 training-like circuit shapes. On the other shapes, complete proofs rise from 4 to 174 of 402. Combining all these exclusions and independent checks gives **277 versus 496 of 816**. This sensitivity analysis follows inspection of the data. It cannot rule out shared solution strategies or overlap with pretraining.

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

For the longer circuit test, repeat the two evaluator calls separately for `--split circuits_test` and `--split circuits_extrap` with `--max-tokens 4096 --seeds 314159,271828,161803` and new output names. Keep `--visible-only`. Batching and numerical details can change outputs. For new questions, use `--split fresh` and supply all desired seeds together.

Use the training snapshot at revision `010a26ddf579ff96a6a1ca261f6c25f509b73aa6`. With its two JSONL files in the same directory, run `python3 -m rpsdg.holdout --data /path/to/data`, `python3 -m rpsdg.structure --data /path/to/data` and `python3 -m rpsdg.fresh --data /path/to/data` to repeat the overlap checks.

## Related work

[Sztyber-Betley and colleagues](https://doi.org/10.4230/OASIcs.DX.2025.2) studied language models computing diagnoses on Boolean circuits. [Lample and Charton](https://arxiv.org/abs/1912.01412) and their [implementation](https://github.com/facebookresearch/SymbolicMathematics) used generated function pairs for symbolic integration. [Davis](https://cs.nyu.edu/~davise/papers/LampleAndCharton.pdf) discusses how the sampling scheme limits what such tests establish. Here the comparison of interest is how the same two checkpoints handle a checkable elimination record under different instructions and a matched change of variable. We make no priority claim.

## Platforms used

The author's [earlier work](https://doi.org/10.5281/zenodo.24990069) supplied the reverse-generation framework and task design. We used White Circle Halo, Meta Muse Glimmer, SymPy and general replay from HuggingFaceH4/ultrachat_200k. The manifest lists the coding assistants and prior sources. Shannon (OpenAI Codex) conducted the new evaluation audit with Alex Towell's research materials.

We ran the supplemental circuit and calculus comparisons on clab, using one A100 80GB at a time with 48 request workers, torch 2.13.0, Transformers 5.19.0, vLLM 0.32.0 and SymPy 1.14.0. Hugging Face hosted the checkpoints and training data. GitHub hosted the code. We recomputed the paired comparisons on CPU.

Modal supplied the original H200 runs and the additional paired evaluation. The original metered cost was $83.63, including $78.68 of H200 time. The screened pair added $2.00497286 before credits and covered egress. The cached evaluator calls took 649.257 and 590.042 seconds. A model download adds time. The historical [OpenRouter comparison](artifacts/openrouter_panel_summary.json) used $6.1725 including pilots. It used one seed, different reasoning settings and the original prompts. Claude Sonnet 4.6, GPT-5.4 mini and DeepSeek V3.2 supplied comparisons only. They did not teach the domain solutions.
