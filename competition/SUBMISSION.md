# Can a reader check the quotation?

Team lead: @queelius · `ft-nemotron` · `firecrawl` and `nebius` · Public fork branch `work-nemotron`

We trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` to check technical claims and supply exact quotations. Firecrawl provided the documentation. Nebius served the teacher and two independent readers. We ran supervised fine-tuning and offline GRPO in Halo.

## Result

On 360 claims from 21 held-out hosts, **strict passes rose from 504 to 769 of 1,080 replies**. Both checkpoints ran on the same H200 at seeds 42, 137 and 2026 with thinking disabled. These are three greedy runs on the same questions.

| Across three runs | Base | Trained |
|---|---:|---:|
| Correct verdicts on 768 answerable cases | 693 | 677 |
| Strict passes where both readers recovered the verdict from quotations | 172 | 338 |
| Same check after conditional passage selection | 395 | 401 |
| Extra calls for that repair across 1,080 replies | 458 | 145 |

A client can ask for passage IDs when a citation fails a local check. If both verdicts agree, the client copies the selected text. In replay this closed much of the gap. The trained model needed fewer retries.

## Reproduce

In the Halo vLLM image, run the following from the fork root.

```bash
python3 -m groundcheck.eval --backend vllm \
  --model queelius/nemotron-3.5-lightning-groundcheck-grpo \
  --split all --mode nothink --seeds 42,137,2026 --output /tmp/groundcheck_eval.json
```

Use the NVIDIA ID above for Base. The [manifest](submission.yaml) handles either checkout and includes the training commands. The [writeup](../groundcheck/WRITEUP.md) gives the source pins, CPU audits and limits.

## Limits and reuse

Synthetic labels, repeated topics and missing evidence limit the result. The general score fell from 120 to 107 of 150. A controlled test of changing release information improved, but a parser for the templates solved every case. We used Halo, NVIDIA Nemotron, UltraChat, GSM8K, ARC, two DeBERTa classifiers and pinned Python source distributions.

Rules read and accepted by: @queelius, 2026-12-10
