# Training Nemotron to quote the source word for word

Team lead: @queelius · `ft-nemotron` · `firecrawl`, `nebius` and `modal` · Public fork branch `work-nemotron`

I trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` to check claims and quote the evidence. In one run, 131 of 360 original replies quoted text missing from the cited source. After training, only 29 did.

Firecrawl collected the documents. Nebius served the model that wrote training examples and two independent readers. We used supervised training and offline GRPO in Halo.

## Result

On 360 claims from 21 held-out hosts, **strict passes rose from 504 to 769 of 1,080 replies**. Both checkpoints ran on the same H200 at seeds 42, 137 and 2026 with thinking disabled. We ran the same questions three times. Each time we took the most likely next token.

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

[X post](https://x.com/queelius/status/2132191746398544217) · [Public writeup](https://huggingface.co/spaces/queelius/nemotron-groundcheck-arena) · [Submission branch](https://github.com/queelius/halo/tree/work-nemotron) · [Checkpoint](https://huggingface.co/queelius/nemotron-3.5-lightning-groundcheck-grpo) · [Data](https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026)

## Acknowledgment

Rules read and accepted by: @queelius, 2026-12-10
