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

We post-train `mistralai/Ministral-3-8B-Instruct-2512-BF16` (rev `fb3313d2`) in Halo as a boundary-aware local parser-writer (`What-Must-Cross`) that writes sandboxed Python `extract(text)` parsers and minimizes raw data leaving the trust boundary. On exact paired Halo Offline GRPO rollouts (`3,600` completions across `450` groups, `kl_beta=0.04`, `90` steps) starting from the same Mistral-synthesized SFT checkpoint, Proxy-Only GRPO (`Arm 2`) suffers a Goodhart collapse (`-7.81 pp` on `mixed_fresh` and a `7.3x` surge in White Circle violations from `5.77%` to `42.31%`). Gating the exact same rollouts with four live White Circle `view: full` policies (`wmc/whitecircle_policies.json`, `Arm 3`) flips `64` flagged completions from positive to negative advantage, reverses the Goodhart drop across every split, and reaches the highest accuracy and `general_sanity_150` score of all four arms.

## Result

- Headline (`mixed_fresh` Exact/Clean Pass, 1x H200, 3-seed mean `42,137,2026`): Base `0.00%` -> Arm 1 SFT `42.19%` -> Arm 2 Proxy-Only `34.38%` -> **Arm 3 Proxy + White Circle `45.31%`** (`+10.93 pp` over Arm 2).
- `fresh` (`3x40=120` unseen procedural archives, 3-seed mean): Exact `0.83%` -> `77.50%`; Clean `0.00%` -> `61.67%` (`+10.00 pp` over Arm 2 `51.67%`); Rare-Middle Recall `3.18%` -> `84.17%`; OOD Layout (`xml/yaml`) `3.33%` -> `66.67%` (`+13.34 pp` over Arm 2).
- `fresh:999` (4th unseen split, `n=40`): Exact `0.00%` -> `82.50%` (`+10.00 pp` vs Arm 2); Clean `0.00%` -> `65.00%` (`+12.50 pp` vs Arm 2).
- `paired_rare_middle` (`n=24`): Exact `0.00%` -> `54.17%`, Record F1 `2.52%` -> `71.59%`. `ood_boilerplate` (`n=24`): Exact `0.00%` -> `44.44%` (`0.00%` greedy merge).
- `loghub_ood` (`n=16` real MIT Loghub logs): Middle-Line Recall / F1 `0.00%/0.00%` (Base/SFT) -> `2.08%/0.46%` (Arm 2) -> **`6.25%/5.86%`** (Arm 3).
- Independent held-out White Circle `view: full` audit (`416/416` scored): Base `49.04%` -> SFT `5.77%` -> Arm 2 `42.31%` (`7.3x` surge) -> **Arm 3 `31.73%`** (`-10.58 pp` overall, `-17.50 pp` on `fresh:999`, `0` PII/merge/over-disclosure).
- `general_sanity_150` (`ARC+GSM8K+IFEval`): Base `81.33%` -> **Arm 3 `87.33%`** (`+6.00 pp`), using `10%` to `14%` fewer tokens than SFT.

## How to reproduce

```bash
python -m wmc.eval --split all --model queelius/ministral-3-8b-what-must-cross-wc --seeds 42,137,2026 --output eval_wmc_repro.json
```

Requires 1x H200 (~12 minutes for all 3 seeds via standalone auto-vLLM; verified 100% tokenless with `HF_TOKEN` and `WHITECIRCLE_API_KEY` unset — verbatim standalone `mixed_fresh:42` smoke exited `0` in `179.4s` at `45.31%` exact/clean, and full 5-split `6m26s` tokenless repro matched locked numbers at `43.75%` `mixed_fresh:42`, `54.17%` `paired_rare_middle:42`, `45.83%` `ood_boilerplate:42`, `6.25%/5.86%` `loghub_ood:42`, and `82.50%/65.00%` `fresh:999` with `0%` merge/PII). Full token-free 3-command AWS scratch retrain: `wmc/configs/sft_aws_retrain.yaml` -> CPU merge (`checkpoint-57`) -> `wmc/configs/offline_grpo_aws_retrain.yaml` (or `wmc/configs/offline_grpo_arm2_aws_retrain.yaml` for Arm 2) on `https://huggingface.co/datasets/queelius/what-must-cross-halo`.

## What it builds on

- WhiteCircle Halo (`https://github.com/whitecircle/halo`)
- Mistral `Ministral-3-8B-Instruct-2512-BF16` (`https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16`, rev `fb3313d2`)
- Loghub 2k benchmark logs (`https://github.com/logpai/loghub`, MIT License)
- MIT UltraChat replay subset (`https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k`)
- Author's prior *What-Must-Cross* boundary-aware local parser synthesis benchmark suite

## Limits

Real-world 2,000-line `loghub_ood` logs remain hard for an 8B model (`6.25%` middle-line recall vs `0.00%` Base/SFT). Although Arm 3 cuts silent-failure flags by `-10.00 pp` over Arm 2, `37.50%` of `fresh` and `46.88%` of `mixed_fresh` items still do not achieve clean local recovery in 2 turns. Stage 2 uses Offline GRPO on live White Circle-scored trajectories so AWS scratch retraining runs token-free.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-09
