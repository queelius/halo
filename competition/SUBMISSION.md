# Submission

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: firecrawl, nebius
- Team lead: @queelius
- Branch of the public fork that holds the final code: work-nemotron

## What changed and why

A model can get the verdict right and still give a reader a quotation that does not appear in the document. We trained Nemotron 3.5 Lightning to check technical claims, quote supporting evidence and abstain when the supplied excerpts leave a question open. Firecrawl supplied the pages. Nebius generated the teaching examples. Halo trained grouped expert, attention and Mamba adapters with supervised fine-tuning and offline GRPO on one H200.

## Result

On 360 claims from 21 hosts absent from the training split, **strict accuracy rose from 46.67% to 71.20%**. Both models ran in the same job at evaluation seeds 42, 137 and 2026 with thinking off. The three greedy runs repeat the same questions.

| Measure | Base | Fine-tuned |
|---|---:|---:|
| Strict passes across three runs | 504/1,080 | 769/1,080 |
| Correct verdicts | 939/1,080 | 974/1,080 |
| Invalid citation flag | 443/1,080 | 140/1,080 |
| Mean output tokens | 165.4 | 123.7 |

Across the three runs the trained model correctly abstained on 51 more replies but missed 19 more contradictions. At seed 42 both models returned the right verdict on 297 items. Fine-tuning gained 76 strict passes and lost eight there. On 256 claims requiring citations, we also required two blinded readers to recover the reference verdict from the claim and the quotes alone. Strict passes meeting that additional test rose from 57 to 116.

A practical second call asks for passage IDs only when the first answer's citations fail a local check. The client copies those passages if the verdicts agree. In a replay this raised both models' strict scores to 71.20% and 78.15%. The tuned model needed a second call on 13% of replies versus 42% for Base. The two-reader counts then differed by two items, 132 and 134. A separate live run on the trained checkpoint gained 26 strict passes with no losses.

## How to reproduce

From the fork root in the public Halo vLLM image on one H200, run

```bash
python3 -m groundcheck.eval --model queelius/nemotron-3.5-lightning-groundcheck-grpo \
  --split all --mode nothink --seeds 42,137,2026 --output /tmp/groundcheck_eval.json
```

Replace the model ID with the NVIDIA ID above for Base. The evaluator pins both model revisions and the dataset. The same `run.command` in [submission.yaml](submission.yaml) bootstraps the checksum-verified evaluator on the upstream commit and uses the local evaluator here. The two Halo training commands appear under `finetune.command`. [The full writeup](../groundcheck/WRITEUP.md) covers the evidence, controls, training data and costs.

## What it builds on

[Halo](https://github.com/whitecircle/halo), [NVIDIA Nemotron](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16), [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [ARC](https://huggingface.co/datasets/allenai/ai2_arc).

## Limits

The labels are synthetic. The verifier checks text and required details but cannot establish entailment. Missing properties remain a serious failure. On 120 controlled claims each with three possible evidence assignments, neither model passed all three assignments for a single claim. The earlier general sanity score fell from 120 to 107 of 150. The historical supervised checkpoint trailed the final model by three items at seed 42. Each trained model has one training seed.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
