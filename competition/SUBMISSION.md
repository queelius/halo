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

Base `Nemotron-3.5-Lightning-30B-A3B` hallucinates or alters quotes on `41.11%` of post-cutoff web evidence checks in fast `nothink` mode, and still fabricates `9.17%` of quotes while burning `2,599` tokens in uncapped `think` mode.

We scraped `140` live Nov-Dec 2026 technical pages across `50` strictly disjoint hosts via Firecrawl v2 (`29` train, `13` OOD eval, `8` fresh eval, `0` host overlap) and synthesized deterministically verified grounded traces using Nebius Token Factory (`nvidia/Nemotron-3-Ultra-550b-a55b`). Two-stage 1x H200 post-training in Halo (grouped expert-LoRA SFT + Offline GRPO with a `-0.25` fabricated-quote penalty) lifts 3-seed strict grounded accuracy on `360` unseen host items from `46.11%` to **`71.48%`** (`p=6.92e-20`), beating uncapped Base `think 4096` (`58.06%`) by **`+13.42 pp` at `21x` fewer tokens (`124` tok)**.

Quote fabrication drops from `41.11%` (Base) and `15.00%` (SFT) to **`12.50%`** (`p=0.04904` vs SFT, `p=9.23e-24` vs Base), reaching **`97.10%` strict with `0.00%` fabrication (`0/69`)** on adversarial unverifiable claims.

## Result

- Headline (`pooled_360_strict_nothink`, `1x H200`, `max_tokens=1024`, 3-seed mean `[42, 137, 2026]`): Base `46.11%` -> SFT `70.83%` -> **Champion `Arm 2a ckpt-90` `71.48%`** (`+/-0.32%`, s42 `71.67%`, `+25.37 pp` vs Base, `+13.42 pp` above Base `think 4096` `58.06%` at `21x` fewer tokens; Arm 2b ablation `70.28%`).
- `pooled_360` quote fabrication (`nothink`, lower is better): Base `41.11%` -> SFT `15.00%` -> **Champion `12.50%`** s42 (`12.69%` 3-seed; `p=0.04904` vs SFT; Arm 2b `11.39%`). Verdict: `86.67%` -> `90.56%` (Base `think 4096`: `73.61%`).
- `eval_ood_hosts` (`240` items, `13` unseen hosts): strict `50.83%` -> **`71.67%`** (`+/-0.00%`, SFT `70.42%`); fab `34.17%` -> **`12.08%`** (SFT `14.17%`, Arm 2b `12.92%`).
- `eval_fresh_live` (`120` items, `8` unseen hosts): strict `36.67%` -> **`71.67%`** s42 (`71.11 +/- 0.96%` 3-seed; Arm 2b `73.33%`); fab `55.00%` -> **`13.33%`** (SFT `16.67%`, Arm 2b `8.33%`).
- Uncapped `think 4096` control (`360` items): Base `58.06%` (`9.17%` fab) -> SFT `61.39%` -> Champion `59.73%` 3-seed (`58.89%` s42, `7.78%` fab; `eval_ood_hosts` s42 `59.58%` -> `57.08%`; `Arm 2a ckpt-60` `63.33%`).
- Per-regime highlights (`eval_ood_hosts`, `nothink`): `adversarial_unverifiable` (`n=69`) `75.36%` -> **`97.10%`** (`0/69` fab vs `17.39%` Base); `single_doc_subtle_conflict` (`n=131`) `45.04%` -> **`70.23%`** (`12.21%` vs `38.17%` fab); `multi_doc_synthesis` (`n=16`) `12.50%` -> `31.25%` (`2.5x`); `multi_doc_temporal_supersede` (`n=24`) fab `45.83%` -> `20.83%` (`2.2x` drop).
- `general_sanity_150` (`ARC+GSM8K+IFEval`, `seed=42`): Base `80.00%` -> SFT `73.33%` -> Champion **`71.33%`** (`-8.67 pp` specialization tradeoff; Arm 2b `72.00%`).

## How to reproduce

```bash
python -m groundcheck.eval --model queelius/nemotron-3.5-lightning-groundcheck-grpo --split eval_fresh_live --mode nothink --seed 42 --output /tmp/groundcheck_repro.json
```

This fresh-split smoke test runs from the submission checkout on `1x H200` in `halo:vllm-0.32.0-1.3.0` (`6.13` min cold start verified 100% tokenless with `HF_TOKEN`, `FIRECRAWL_API_KEY`, and `NEBIUS_API_KEY` all unset: exit `0`, `70.00%` strict, `14.17%` fab, `89.17%` verdict). Pass `--split all --seeds 42,137,2026 --mode both` to reproduce the full 360-item 3-seed headline for both Champion and Base. Full token-free 2-command AWS scratch retrain (writing under `/tmp/groundcheck_outputs/...`): `groundcheck/configs/sft_aws_retrain.yaml` -> `groundcheck/configs/offline_grpo_aws_retrain.yaml` on `https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026`.

## What it builds on

- WhiteCircle Halo (`https://github.com/whitecircle/halo`)
- NVIDIA `Nemotron-3.5-Lightning-30B-A3B-BF16` (`https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, rev `a9904d24`)
- MIT UltraChat replay subset (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`)

## Limits

`general_sanity_150` drops `-8.67 pp` from Base (`80.00%` -> `71.33%`, SFT `73.33%`, Arm 2b `72.00%`), reflecting specialization toward concise JSON verification despite `164` UltraChat replay rows. On pooled strict accuracy (`n=360`), Champion beats Base decisively (`p=6.92e-20`) and cuts quote fabrication significantly vs SFT (`p=0.04904`), while strict accuracy vs SFT is not statistically significant (`+14/-11`, `p=0.69`, 1 training seed/arm). `multi_doc_synthesis` remains hard (`31.25%`, `n=16`), and in uncapped `think 4096` mode pooled truncation remains `19.72%` (`71/360`), seed-42 OOD `think` strict drops `59.58%` -> `57.08%`, and `ckpt-90` trails `ckpt-60` (`58.89%` vs `63.33%` s42).

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
