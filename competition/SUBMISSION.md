# Teaching Muse Glimmer to integrate by starting with the answer

Team lead: @queelius · ft-meta · meta-models/Muse-Glimmer-30B · public branch `queelius/halo:work`

We made integration problems by taking the derivative of a known answer. Muse Glimmer worked backwards. We checked its answers by differentiating them.

In a follow-up test on one A100, Muse solved **390 of 480 new integrals**, up from **354**. The gain was 7.50 percentage points. The paired 95% interval ran from 4.17 to 11.04 points. The hardest group saw no gain. Changing the variable in a separate set gave 237 accepted answers out of 417, up from 162.

## What Halo can repeat

We trained on both integrals and circuit problems. The model wrote its own solutions. We first trained Muse to copy checked solutions. Then we used Halo’s offline GRPO to reward better answers. A circuit proof must rule out every wrong explanation.

On one H200 we gave each model 1,600 tokens. Each seed repeated 140 screened integrals and added 150 circuit cases. We used seeds 42, 137 and 2026. Accepted integrals rose from 278 to 326 in 420 attempts. Complete circuit proofs rose from 4 to 202 in 450. The combined score rose from **282 to 528 of 870**. The original model ran out of space on 437 circuits. The trained model did so once.

## What changed on the longer circuit test

On a separate A100 test we allowed 4,096 tokens. Complete proofs rose from 103 to 220 of 450. Correct lists of possible faults fell from 430 to 338. When both models got the steps to follow, the original model gave 379 proofs and ours gave 223. A simulator solves these circuits directly.

## Scope and reproduction

Earlier seed 42 results influenced checkpoint selection. We removed two integrals proportional to training examples. The historical general check fell from 146 to 140 of 150. The [writeup](../rpsdg/WRITEUP.md) reports overlap, disagreements between checkers and results on larger circuits.

In the Halo vLLM image, start in this checkout. Run the trained checkpoint with the manifest's evaluator command.

```bash
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=180 \
  VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
  python3 rpsdg/scripts/eval_vllm.py --split heldout --visible-only --seeds 42,137,2026 --concurrency 96 \
  --model queelius/muse-glimmer-30b-self-rpsdg-grpo \
  --revision 1c1abc77de7df45dca2575f3cd9d13487dc51ae6 \
  --output /tmp/rpsdg_trained.json --save-predictions /tmp/rpsdg_trained.jsonl
```

The manifest's `run.command` selects the base or submission by checkout. We used Halo, Meta's model, SymPy, UltraChat replay and the author's [prior work on reverse generation](https://doi.org/10.5281/zenodo.24990069).

We also used Modal and OpenRouter.

[X post](https://x.com/queelius/status/2132191912656289811) · [Public writeup](https://huggingface.co/spaces/queelius/muse-proof-and-calculus) · [Submission branch](https://github.com/queelius/halo/tree/work) · [Checkpoint](https://huggingface.co/queelius/muse-glimmer-30b-self-rpsdg-grpo) · [Data](https://huggingface.co/datasets/queelius/self-rpsdg-muse-glimmer-30b)

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
