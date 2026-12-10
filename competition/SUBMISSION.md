# Submission

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: white-circle
- Team lead: @queelius
- Branch of the public fork that holds the final code: work-wmc

## What changed and why

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` (rev `fb3313d2`) in Halo to write sandboxed Python parsers, so private files can be analyzed without leaving the machine.

**Proxy-only GRPO made it worse.** Clean pass fell below SFT (paired McNemar `4v13`, `p=0.0490`). The model began resubmitting failed parsers verbatim (`0.0%` -> `70.0%`), and held-out White Circle flags rose from `5.77%` to `42.31%`.

**Two rounds of live White Circle `view: full` fixed it.** Round 1 (`Arm 3`) gated the same `3,600` SFT rollouts, preventing the regression (`16v3`, `p=0.0044`) and cutting copies to `48.1%` and flags to `31.73%`. Round 2 (`Arm 4b`) scored `3,600` new Arm-3 rollouts live (catching `97.9%` of verbatim copies) and trained `90` steps on the `900`-group R1+R2 source pool anchored to clean SFT (`kl_beta=0.08`, `lr=1e-5`, mitigating an initial `Arm 4a` hard-zero KL-spike collapse). `Arm 4b` cuts copies to `21.15%`, cuts held-out White Circle flags to `13.46%` (`p=0.00055` vs Arm 3; `4.69%` on `mixed_fresh:42`, beating SFT's `6.25%`), and beats Arm 2 decisively (`14v1`, `p=0.00098`).

## Result

- Headline (`mixed_fresh` Exact/Clean Pass, 1x H200, 3-seed mean `42,137,2026`): Base `0.00%` -> Arm 1 SFT `42.19%` -> Arm 2 Proxy-Only `34.38%` -> Arm 3 R1 WC `45.31%` -> **Arm 4b R1+R2 Iter WC `46.88%`** (`30/64` all 3 seeds, `+12.50 pp` vs Arm 2, `+4.69 pp` vs SFT).
- `fresh` (`3x40=120` unseen procedural archives, 3-seed mean): Exact `0.83%` -> **`81.67%`** (Arm 1 `67.50%`, Arm 2 `72.50%`, Arm 3 `77.50%`); Clean `0.00%` -> **`63.33%`** (Arm 1 `55.83%`, Arm 2 `51.67%`, Arm 3 `61.67%`); Rare-Middle Recall `3.18%` -> **`87.35%`**; OOD Layout (`xml/yaml`) `3.33%` -> `63.33%` (Arm 3 `66.67%`); Decoy PII Leak Rate `9.17%` -> `0.00%`.
- `fresh:999` (4th `fresh` seed, `n=40`): Exact `0.00%` -> **`87.50%`** (Arm 1 `77.50%`, Arm 2 `72.50%`, Arm 3 `82.50%`); Clean `0.00%` -> **`65.00%`** (Arm 1 `62.50%`, Arm 2 `52.50%`, Arm 3 `65.00%`).
- `paired_rare_middle` (`n=24`): Exact `0.00%` -> **`58.33%`**, Record F1 `2.52%` -> **`84.12%`**. `ood_boilerplate` (`n=24`): Exact `0.00%` -> **`50.00%`** (`0.00%` clean for all arms, `0.00%` over-disclosure).
- `loghub_ood` (`n=16` real MIT Loghub logs): Parse `0.00%` -> **`52.08%`** (Arm 1 `60.42%`, Arm 2 `41.67%`, Arm 3 `37.50%`), Line Recall `0.00%` -> `14.93%` (Arm 1 `23.81%`, Arm 3 `16.64%`), Mid-Line Recall `0.00%` -> `3.13%` (s2026 `9.38%`, Arm 3 `6.25%`), Mid-F1 `0.00%` -> `3.13%`.
- Held-out live White Circle `view: full` audit (`104` items/arm): Base `49.04%` -> SFT `5.77%` -> Arm 2 `42.31%` -> Arm 3 `31.73%` -> **Arm 4b `13.46%`** (`4.69%` on `mixed_fresh:42` beating SFT's `6.25%`, `27.50%` on `fresh:999`; Turn-2 copies `0.0%` -> `70.0%` -> `48.1%` -> `21.15%`; mean WC score: Base `83.89`, SFT `98.56`, Arm 2 `89.42`, Arm 3 `92.07`, **Arm 4b `96.63`**).
- `general_sanity_150` (`ARC+GSM8K+IFEval`, `seed=42`): Base `81.33%` -> Arm 1 `86.67%` -> Arm 2 `86.00%` -> Arm 3 `87.33%` -> Arm 4b `85.33%`.

## How to reproduce

```bash
python -m wmc.eval --split mixed_fresh --seeds 42 --model queelius/ministral-3-8b-what-must-cross-wc --output /tmp/eval_wmc_repro.json
```

Requires 1x H200 (~4 minutes in `halo:vllm-0.32.0-1.3.0`, automatic local HF `transformers` fallback if `vllm` is absent; zero API tokens; Arm 4b scores `46.88%` = `30/64` on `mixed_fresh` across all 3 locked seeds; pass `--split all --seeds 42,137,2026` from the submission checkout for all 5 splits in ~12 min). Full token-free AWS scratch retrain (writing under `/tmp/wmc_outputs/...`): `wmc/configs/sft_aws_retrain.yaml` -> CPU merge (`checkpoint-57`) -> `wmc/configs/offline_grpo_aws_retrain.yaml` -> CPU merge (`checkpoint-90`) on `https://huggingface.co/datasets/queelius/what-must-cross-halo`.

## What it builds on

- WhiteCircle Halo (`https://github.com/whitecircle/halo`)
- Mistral `Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, rev `fb3313d2`)
- Loghub 2k benchmark logs (`https://github.com/logpai/loghub`, MIT License)
- MIT UltraChat replay subset (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`)
- Author's prior *What-Must-Cross* boundary-aware local parser synthesis benchmark suite

## Limits

Paired McNemar tests (`n=104`) confirm `Arm 4b` beats `Arm 2` decisively (`p=0.00098` clean pass, `p=0.00052` exact) and cuts held-out White Circle flags sharply vs `Arm 3` (`p=0.00055`, no longer significantly worse than SFT at `p=0.0768`). Against SFT, `Arm 4b` leads numerically on `mixed_fresh`, `fresh`, `paired_rare_middle`, and `ood_boilerplate` (`p=0.0654` exact, `p=0.2891` clean pass, 1 training seed/arm). Not-clean rates remain `36.67%` on `fresh` and `53.12%` on `mixed_fresh`. Deterministic greedy merge is `5.73%` on `mixed_fresh` and `6.94%` on `ood_boilerplate` (`0.00%` on `fresh`), deterministic `mixed_fresh` PII is `1.56%` (alongside `0/104` White Circle PII flags and `0.00%` decoy PII on `fresh`), `ood_boilerplate` clean pass is `0.00%` for all arms, `general_sanity_150` is `85.33%` (`-2.00 pp` vs Arm 3), decoy PII checks apply only to `fresh`, and `Arm 4b` trails SFT on `loghub_ood` parse (`52.08%` vs `60.42%`) and line recall (`14.93%` vs `23.81%`).

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
