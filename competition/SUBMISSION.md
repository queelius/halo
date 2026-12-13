# When should a parser ignore a failed check?

Team lead: @queelius · `ft-mistral` and `white-circle` · Public branch `queelius/halo:work-wmc`

We trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` to write a parser from a preview of an archive. The client runs the code on the full file and offers one retry after a failed check. On a paired H200 run, **clean passes rose from 2 to 76 of 120** generated archives. This requires exact ordered records and passing four local audits. Feedback omits reference counts.

## What White Circle changed

Two offline GRPO runs shared supervised weights and 3,600 candidate replies. Local rewards yielded 254 clean passes on 480 new archives. Adding White Circle yielded 315. The policy scores narrowed ties and changed which training groups survived filtering. Round 2 added new rollouts and drew fewer flags. On the pooled candidates the comparison was closer, 287 clean with local rewards and 298 with White Circle. We released Round 2. One of 75 identical message pairs received different policy scores.

Every model saw the same 288 first replies that triggered retries for the supervised model. Of these, 99 were already correct. Against local rewards, Round 1 fixed 37 more faulty parsers but kept 27 fewer correct ones. In a separate test the judge flagged all 190 confident copies of a faulty parser and only 34 edits that still omitted a record.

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

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
