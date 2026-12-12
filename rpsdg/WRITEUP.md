# When the model must show why the other answers fail

Alexander Richard Towell · White Circle Halo Competition · ft-meta

A circuit has several candidate faults. The observations may leave one candidate or several. A short list of the survivors answers the question. To check the diagnosis, a reader also needs to know which observation excludes each rejected candidate. That second requirement changes which model wins.

On 450 circuit problems with room for 4,096 generated tokens, base Muse returned 430 correct lists. After training it returned 338. But when we required a complete certificate ruling out the alternatives, **103 base answers and 220 trained answers passed**. This is useful when a small model must supply explicit, checkable evidence. If a simulator can be run directly, it can give an exact answer on these synthetic circuits.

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

## Overlap and robustness

The [training audit](artifacts/holdout.json) checked both datasets against the evaluation prompts. It found no literal matches or shared labeled circuit topologies. Comparing all 748 distinct training integrands against the original 142 integrals found two proportional matches, `ood_0106` and `ood_0116`. We excluded them before the H200 run. The earlier seed-999 calculus panel had 15 matches among 60 integrals. Its historical results should not be used as evidence of generalization. The new `fresh` generator checks against a training registry and screens all requested seeds together.

Three accepted answers to `ood_0076` conflicted with the numerical check, two for base and one after training. Counting them as failures gives 280 versus 527 of 870. Two pairs of the remaining test integrals are equivalent up to scale within the test. Removing the later member of each pair gives 279 versus 525 of 864 under the primary checker. Ignoring gate operations reveals 16 training-like circuit shapes. On the other shapes, complete proofs rise from 4 to 174 of 402. Combining all these exclusions and independent checks gives **277 versus 496 of 816**. This sensitivity analysis follows inspection of the data. It cannot rule out shared solution strategies or overlap with pretraining.

## Reproduction

The [model](https://huggingface.co/queelius/muse-glimmer-30b-self-rpsdg-grpo) and [training data](https://huggingface.co/datasets/queelius/self-rpsdg-muse-glimmer-30b) are public. The rerun uses a committed integral set and a procedural circuit generator. No model API key is needed.

To regenerate the tables from the saved outcomes, run this in the submission checkout with the Halo dependencies.

```bash
python3 -m rpsdg.replication > /tmp/rpsdg-tables.json
```

[Replication metadata](artifacts/replication.json) includes evaluator inputs, command arguments, model revisions, hashes and hardware. The script verifies the saved outcome hashes, regenerates prompt identities, and checks row alignment before it computes any differences. The [short](artifacts/heldout.json) and [long](artifacts/long.json) records contain outcomes and hashes. They omit private reasoning. The [historical table](artifacts/locked_3seed_summary.json) covers earlier arms and the original split.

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

## Sources and compute

The author's [earlier work](https://doi.org/10.5281/zenodo.24990069) supplied the reverse-generation framework and task design. We used White Circle Halo, Meta Muse Glimmer, SymPy and general replay from HuggingFaceH4/ultrachat_200k. The manifest lists the coding assistants and prior sources. Shannon (OpenAI Codex) conducted the new evaluation audit with Alex Towell's research materials.

Modal supplied the original H200 runs and the additional paired evaluation. The original metered cost was $83.63, including $78.68 of H200 time. The screened pair added $2.00497286 before credits and covered egress. The cached evaluator calls took 649.257 and 590.042 seconds. A model download adds time. The historical [OpenRouter comparison](artifacts/openrouter_panel_summary.json) used $6.1725 including pilots. It used one seed, different reasoning settings and the original prompts. Claude Sonnet 4.6, GPT-5.4 mini and DeepSeek V3.2 supplied comparisons only. They did not teach the domain solutions.
