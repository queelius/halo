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

With thinking off, the fine-tuned model verifies live-web claims better than the base model does with thinking on: `71.48%` vs `58.06%`, at `21x` fewer tokens.

The task is to check a claim against freshly scraped technical documentation and quote the exact line that settles it. With thinking off, base `Nemotron-3.5-Lightning-30B-A3B` fabricates or alters a quote on `41.11%` of 360 items from hosts it has not seen. With thinking on, under a 4,096-token cap, it scores `58.06%` strict at `2,599` tokens a reply.

We scraped `140` Nov-Dec 2026 pages from `50` disjoint hosts with Firecrawl v2 (`29` train, `13` OOD eval, `8` fresh eval, `0` overlap) and wrote teacher traces on Nebius Token Factory (`nvidia/Nemotron-3-Ultra-550b-a55b`), keeping only traces that pass an exact-substring check. Training is two stages on `1x H200` in Halo: grouped expert-LoRA SFT, then offline GRPO with a `-0.25` penalty for a fabricated quote. Strict grounded accuracy rises from `46.11%` (Base, seed 42) to `71.48%` (3-seed mean, seed-42 McNemar `p=6.92e-20`) at `124` tokens a reply. Quote fabrication falls from `41.11%` to `12.50%`. Zero fabrication holds only on the `69` unverifiable claims of the OOD-host split (`0/69`).

## Result

Every number is on 360 items from hosts absent from training, with thinking off (`max_tokens=1024`) unless its line says otherwise. Base, SFT and the ablations are scored at seed 42, the final model at seeds 42, 137 and 2026.

- Strict grounded accuracy, all 360 items: Base `46.11%`, SFT `70.83%`, final model `71.48%` (3-seed mean, `+/-0.32`; seed 42 `71.67%`; `+25.37 pp` over Base). The penalty ablation scores `70.28%`.
- Against thinking on: Base with thinking on (seed 42, 4,096-token cap) scores `58.06%`. The final model with thinking off is `+13.43 pp` higher.
- Quote fabrication, all 360 items, lower is better: Base `41.11%`, SFT `15.00%`, final model `12.50%` at seed 42 (`12.69%` 3-seed mean; `p=0.04904` vs SFT, `p=9.23e-24` vs Base). Verdict accuracy: `86.67%` -> `90.56%`.
- OOD hosts (240 items, 13 hosts): strict `50.83%` -> `71.67%`; fabrication `34.17%` -> `12.08%`.
- Fresh hosts (120 items, 8 hosts): strict `36.67%` -> `71.67%` at seed 42 (`71.11%` 3-seed mean); fabrication `55.00%` -> `13.33%`.
- By regime on the OOD hosts: unverifiable claims (n=69) `75.36%` -> `97.10%` strict, with `0/69` fabricated quotes against `17.39%` for Base; single-document conflicts (n=131) `45.04%` -> `70.23%`; multi-document synthesis (n=16) `12.50%` -> `31.25%`; temporal supersede (n=24) fabrication `45.83%` -> `20.83%`, strict `37.50%` -> `33.33%`.
- Thinking on (4,096-token cap), all 360 items: Base `58.06%` (`9.17%` fabrication), SFT `61.39%`, final model `59.72%` 3-seed mean (`58.89%` at seed 42, `7.78%` fabrication).
- General sanity (150 items: ARC + GSM8K + IFEval-style constraints, seed 42): Base `80.00%`, SFT `73.33%`, final model `71.33%` (`-8.67 pp`).

## How to reproduce

```bash
python -m groundcheck.eval --model queelius/nemotron-3.5-lightning-groundcheck-grpo --split eval_fresh_live --mode nothink --seed 42 --output /tmp/groundcheck_repro.json
```

This is `run.command`, a fast check and not the headline: the fresh-host split at seed 42, 120 items. On a fresh `1x H200` in `halo:vllm-0.32.0-1.3.0`, with `HF_TOKEN`, `FIRECRAWL_API_KEY` and `NEBIUS_API_KEY` unset, it exited `0` after `6.13` min from a cold start and scored `70.00%` strict, `14.17%` fabrication and `89.17%` verdict accuracy. The archived seed-42 run of the same split scored `71.67%`.

The 3-seed headline is `finetune.eval_command`:

```bash
python -m groundcheck.eval --model queelius/nemotron-3.5-lightning-groundcheck-grpo --split all --mode nothink --seeds 42,137,2026 --output /tmp/groundcheck_eval_3seed.json
```

It scores all 360 items at three seeds and writes their mean under `seed_mean`. Pass the base model's ID as `--model` to score it, and `--mode both` to add the thinking-on control. The evaluator reads the model and the dataset at pinned Hub revisions. Retraining from scratch takes the two commands of `finetune.command` on `https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026`: `groundcheck/configs/sft_aws_retrain.yaml`, then `groundcheck/configs/offline_grpo_aws_retrain.yaml`. Both write under `/tmp/groundcheck_outputs/`.

## What it builds on

- White Circle Halo (`https://github.com/whitecircle/halo`)
- NVIDIA `Nemotron-3.5-Lightning-30B-A3B-BF16` (`https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, rev `a9904d24`)
- UltraChat, the general replay rows (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`)
- GSM8K and ARC, the questions of the general sanity set (`https://huggingface.co/datasets/openai/gsm8k`, `https://huggingface.co/datasets/allenai/ai2_arc`)

## Limits

General sanity drops `-8.67 pp` from Base (`80.00%` -> `71.33%`) despite `164` UltraChat replay rows. GRPO does not raise accuracy over SFT: strict accuracy differs by `+14/-11` items (`p=0.69`), and each arm has one training seed. What GRPO changes is quote fabrication, `15.00%` -> `12.50%` (`p=0.04904`). Zero fabrication holds only on the `69` unverifiable claims of the OOD-host split; the `35` on the fresh hosts have `2` fabricated quotes, and the rate over all 360 items is `12.50%`. Multi-document synthesis stays hard (`31.25%`, n=16), and strict accuracy on the temporal-supersede items is below Base. With thinking on, the 4,096-token cap still truncates `19.72%` of the final model's replies (`71/360`), seed-42 strict accuracy on the OOD hosts drops `59.58%` -> `57.08%`, and the final GRPO step 90 trails step 60 (`58.89%` vs `63.33%`). Base, SFT and the ablations have one eval seed.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
