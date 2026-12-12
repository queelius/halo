# Teaching Muse Glimmer to prove a circuit diagnosis

**@queelius · ft-meta · meta-models/Muse-Glimmer-30B · intended public branch `queelius/halo:work`**

A model can name the right fault and still leave a rival explanation standing. We generated faulty circuits and integrals from known answers, had Muse write solutions, and checked them by simulation or differentiation. After supervised training, we used Halo offline GRPO to reward circuit answers that rule out every rival.

On one H200, strict successes rose **from 282 to 528 out of 870** at 1,600 tokens. Seeds 42, 137 and 2026 each used the same 140 screened integrals and 150 generated circuit cases. We scored visible answers only. The base model hit the token limit on 437 of 450 circuits. The trained model hit it once.

On a separate A100 test with 4,096 tokens, complete proofs increased from **103 to 220 of 450**, while correct verdicts fell from **430 to 338**. Use the result to judge certificate production. A simulator can solve these finite circuits directly.

## Scope and reproduction

Earlier seed 42 results influenced checkpoint selection. We removed two integrals proportional to training examples. The historical general check fell from 146 to 140 of 150. The [writeup](../rpsdg/WRITEUP.md) reports overlap, disagreements between checkers and results on larger circuits.

In the Halo vLLM image, start in this checkout. Run the trained checkpoint with the manifest’s evaluator command.

```bash
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=180 \
  VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 VLLM_USE_FLASHINFER_SAMPLER=0 \
  python3 rpsdg/scripts/eval_vllm.py --split heldout --visible-only --seeds 42,137,2026 --concurrency 96 \
  --model queelius/muse-glimmer-30b-self-rpsdg-grpo \
  --revision 1c1abc77de7df45dca2575f3cd9d13487dc51ae6 \
  --output /tmp/rpsdg_trained.json --save-predictions /tmp/rpsdg_trained.jsonl
```

The manifest’s `run.command` selects the base or submission by checkout. We used Halo, Meta’s model, SymPy, UltraChat replay and the author’s [prior work on reverse generation](https://doi.org/10.5281/zenodo.24990069).

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
