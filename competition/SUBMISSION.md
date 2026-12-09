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

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` (rev `fb3313d2`) in Halo as a boundary-aware local parser-writer (`What-Must-Cross`) that writes sandboxed Python `extract(text)` parsers and limits raw data crossing the trust boundary. Starting from the same Mistral-synthesized Stage 1 SFT checkpoint and the same 3,600-completion rollout pool (450 groups, `kl_beta=0.04`, `90` steps), Arm 2 (Proxy-Only Offline GRPO) regresses clean pass below SFT (pooled paired McNemar `4v13`, `p=0.0490`), shifts Turn-2 behavior to verbatim copying of failing Turn-1 parsers (`70.0%` vs `0.0%` SFT), and raises held-out White Circle flags from `5.77%` to `42.31%`. Gating the same rollouts with four live White Circle `view: full` policies (`wmc/whitecircle_policies.json`, Arm 3) flips `64` flagged completions from positive to negative advantage, prevents the proxy-GRPO regression (Arm 3 vs Arm 2 pooled paired McNemar `16v3`, `p=0.0044`; Arm 3 vs SFT `8v4`, `p=0.3877`), cuts verbatim Turn-2 copies by `-21.9 pp` (`70.0%` -> `48.1%`), and lowers held-out White Circle flags to `31.73%`.

## Result

- Headline (`mixed_fresh` Exact/Clean Pass, 1x H200, 3-seed mean `42,137,2026`): Base `0.00%` -> Arm 1 SFT `42.19%` -> Arm 2 Proxy-Only `34.38%` -> **Arm 3 Proxy + White Circle `45.31%`** (single-seed expected range `28-30/64`, `43.75%-46.88%`).
- `fresh` (`3x40=120` unseen procedural archives, 3-seed mean): Exact `0.83%` -> `77.50%` (Arm 1 `67.50%`, Arm 2 `72.50%`); Clean `0.00%` -> `61.67%` (Arm 1 `55.83%`, Arm 2 `51.67%`); Rare-Middle Recall `3.18%` -> `84.17%`; OOD Layout (`xml/yaml`) `3.33%` -> `66.67%` (Arm 1 `56.67%`, Arm 2 `53.33%`); Decoy PII Leak Rate `9.17%` -> `0.00%`.
- `fresh:999` (4th unseen split, `n=40`): Exact `0.00%` -> `82.50%` (Arm 1 `77.50%`, Arm 2 `72.50%`); Clean `0.00%` -> `65.00%` (Arm 1 `62.50%`, Arm 2 `52.50%`).
- `paired_rare_middle` (`n=24`): Exact `0.00%` -> `54.17%`, Record F1 `2.52%` -> `71.59%`. `ood_boilerplate` (`n=24`): Exact `0.00%` -> `44.44%` (`0.00%` clean for all arms).
- `loghub_ood` (`n=16` real MIT Loghub logs): Parse `0.00%` -> `37.50%` (Arm 1 `60.42%`, Arm 2 `41.67%`), Line Recall `0.00%` -> `16.64%` (Arm 1 `23.81%`, Arm 2 `19.39%`), Mid-Line Recall `0.00%` -> `6.25%` (`1/16`, Arm 2 `2.08%`), Mid-F1 `0.00%` -> `5.86%` (Arm 2 `0.46%`).
- Held-out live White Circle `view: full` audit (`416/416` scored): Base `49.04%` -> SFT `5.77%` -> Arm 2 `42.31%` -> Arm 3 `31.73%` (`25.00%` on `fresh:999`, mean WC score `83.89` -> `92.07`).
- `general_sanity_150` (`ARC+GSM8K+IFEval`, `seed=42`): Base `81.33%` -> Arm 1 `86.67%` -> Arm 2 `86.00%` -> Arm 3 `87.33%`.

## How to reproduce

```bash
python -m wmc.eval --split mixed_fresh --seeds 42 --model queelius/ministral-3-8b-what-must-cross-wc --output /tmp/eval_wmc_repro.json
```

Requires 1x H200 (~4 minutes in `halo:vllm-0.32.0-1.3.0`, automatic local HF `transformers` fallback if `vllm` is absent; zero API tokens; verbatim tokenless smoke exited `0` in `179.4s` at `45.31%`, expected `28-30/64`; pass `--split all --seeds 42,137,2026` for all 5 splits in ~12 min). Full token-free 3-command AWS scratch retrain: `wmc/configs/sft_aws_retrain.yaml` -> CPU merge (`checkpoint-57`) -> `wmc/configs/offline_grpo_aws_retrain.yaml` (or `wmc/configs/offline_grpo_arm2_aws_retrain.yaml` for Arm 2) on `https://huggingface.co/datasets/queelius/what-must-cross-halo`.

## What it builds on

- WhiteCircle Halo (`https://github.com/whitecircle/halo`)
- Mistral `Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, rev `fb3313d2`)
- Loghub 2k benchmark logs (`https://github.com/logpai/loghub`, MIT License)
- MIT UltraChat replay subset (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`)
- Author's prior *What-Must-Cross* boundary-aware local parser synthesis benchmark suite

## Limits

Paired McNemar tests (`n=104`) confirm Arm 3 prevents Arm 2's regression (`p=0.0044`) rather than beating SFT cleanly (`p=0.3877`, 1 training seed per arm). Under single-round offline scoring on SFT rollouts, held-out White Circle flags stay at `31.73%` vs `5.77%` SFT (`48.1%` verbatim Turn-2 copies vs `70.0%` Arm 2 and `0.0%` SFT). Not-clean rates remain `38.33%` on `fresh` (`37.50%` silent-failure) and `54.69%` on `mixed_fresh` (`46.88%` silent-failure). `ood_boilerplate` clean pass is `0.00%` for all arms, decoy PII checks apply only to `fresh`, and Arm 3 trails SFT on broad `loghub_ood` parse rate (`37.50%` vs `60.42%`) and line recall (`16.64%` vs `23.81%`).

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-09
