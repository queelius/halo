# When should a parser ignore a failed check?

**@queelius · ft-mistral · white-circle · intended public branch `queelius/halo:work-wmc`**

We trained Ministral-3-8B to write a parser from a preview of an archive. The client runs the code on the full file and offers one retry after a failed check. On a paired H200 run, **clean passes rose from 2 to 76 of 120** generated archives. This requires exact ordered records and passing four local audits. The retry message no longer gives away the reference count.

## What White Circle changed

Two offline GRPO runs shared supervised weights and 3,600 candidate replies. One used local rewards. The other also used White Circle to score the conversation. On 480 new archives the latter won 71 clean passes and lost 10. A second round using a larger pool and a stronger penalty reduced policy flags from 120 to 97, while clean passes fell from 315 to 298. The released checkpoint is Round 2.

The first reply determines who gets a retry. We therefore gave each model the same 288 failed attempts from the supervised model. Of these, **99 were already correct**. Against the proxy, Round 1 fixed 37 more of the 189 broken parsers but kept 27 fewer correct ones. The net change was inconclusive. In a separate control the judge flagged all 190 confident copies of a faulty parser and only 34 edits that still omitted a record.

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

The manifest selects the model by checkout. The [writeup](../wmc/WRITEUP.md) gives CPU replay, leakage checks and limits. A simple parser solved every archive in our quotation stress test. A trained model can repeat preview values in its replies. Keep sensitive files local.

We used Halo, Mistral AI, White Circle, the author's What-Must-Cross work, UltraChat and [Loghub research samples](../wmc/data/ATTRIBUTION.md).

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
