# Teaching Ministral to read a file from a sample

Team lead: @queelius · `ft-mistral` · `white-circle` and `modal` · Public branch `queelius/halo:work-wmc`

I trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` to write a program from a file preview. The client runs it locally. A failed check allows one retry. The model never sees the reference count in this test.

On one H200, the released model recovered every record in **97 of 120** generated files. It also passed all four local checks on **76**. The original model did both twice. Results on real Loghub files were weak.

## What White Circle changed

The first comparison used the same 3,600 candidate replies. On 480 new files, local rewards alone gave 254 clean passes. Adding White Circle scores gave 315 in Round 1. This also changed which groups survived filtering. The released Round 2 model trained on two rounds of replies. It scored 298, versus 287 with local rewards on that same pool. This smaller difference is uncertain.

We also gave every model the same 288 warnings. Round 2 fixed 91 of 189 real errors. It kept 87 of 99 correct programs working. That left 178 exact results. The earlier model got 135. The policy judge gave different scores to one of 75 identical message pairs.

## Reproduce

Run the checkpoint from this checkout in the Halo vLLM image on one H200.

```bash
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DOWNLOAD_TIMEOUT=180 \
  VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
  python3 -m wmc.eval --config-format hf --split all --seeds 42,137,2026 --concurrency 64 \
  --model queelius/ministral-3-8b-what-must-cross-wc \
  --model-revision a52a0cca05a766f5fcb30f64a7692e27ab55e45c \
  --output /tmp/wmc_wc.json --save-predictions /tmp/wmc_wc.jsonl
```

The manifest selects the model by checkout. The [writeup](../wmc/WRITEUP.md) gives CPU replay, leakage checks and limits. A deterministic parser solved 2,033 of 2,040 generated files. Use it when the schema is known. The trained model struggled on real logs and marked-answer instructions. A separate JSON gain disappeared when we accepted any unique visible choice. Its replies can repeat preview values.

We used Halo, Mistral AI, White Circle, the author's What-Must-Cross work, UltraChat and [Loghub research samples](../wmc/data/ATTRIBUTION.md).

[X post](https://x.com/queelius/status/2132191833799221459) · [Public writeup](https://huggingface.co/spaces/queelius/what-must-cross-whitecircle-arena) · [Submission branch](https://github.com/queelius/halo/tree/work-wmc) · [Checkpoint](https://huggingface.co/queelius/ministral-3-8b-what-must-cross-wc) · [Data](https://huggingface.co/datasets/queelius/what-must-cross-halo)

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
