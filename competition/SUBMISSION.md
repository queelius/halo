# GPT-OSS improves with verified self-generated Harmony traces

Track `ft-gpt-oss` · Base `unsloth/gpt-oss-20b-BF16` · Public fork branch `work-gptoss`

Team lead: @queelius

On generated math-and-code puzzles with N about 10^10 to 10^13, GPT-OSS trained on 69 of its own verified Harmony traces beat GPT-OSS trained on 189 verified DeepSeek-V4.1-Flash solutions. The gains were 9.9 to 12.0 percentage points overall and 18.7 to 23.7 points on unseen puzzle families. Self Harmony scored 24.44%. The base scored 11.82% (paired p=4.11e-18), code-only teacher training scored 12.42% (p=9.12e-17), and teacher training with 8.3× shorter reasoning by characters scored 14.55% (p=3.09e-10). Offline GRPO on cached base-policy rollouts reduced the champion's accuracy to 19.70% (p=0.00148).

Halo SFT preserved the native Harmony analysis and code from the base policy's verified solutions. The test scores exact Python output against deterministic oracles on 330 held-out tasks at 3 seeds. The full training sets differ in size and family mix. Self Harmony hit the token cap on 60.2% of attempts and scored 0/120 on `poly_weighted_sum`. The shorter teacher arms hit the cap on 0.3% to 1.5% of attempts, but both scored below Base on unseen families.

## Reproduce

Use the public Halo vLLM image for the measured evaluation backend. Run these commands from the submission checkout.

```bash
python3 -m harmony_mirage.eval --model queelius/gpt-oss-20b-self-harmony-mirage --split all --seeds 42,137,2026 --output /tmp/gptoss_eval.json
python3 -m harmony_mirage.eval --model unsloth/gpt-oss-20b-BF16 --split all --seeds 42,137,2026 --output /tmp/gptoss_base_eval.json
```

The manifest gives the self-only harvest and Halo training command. It writes a standalone merged BF16 checkpoint.

## Platforms used

Modal supplied one H200 for the pilot, harvest, training and evaluation at an estimated $25. Nebius Token Factory cost about $3 for the teacher comparisons. The winning path used $0 in external teacher APIs. Hugging Face hosts the checkpoint, dataset and static writeup. [Model](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage) · [Dataset](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo) · [Space](https://huggingface.co/spaces/queelius/gptoss-harmony-mirage-arena) · X post `<X_POST_URL>`

## Credit

Alexander Richard Towell, SIUE, with substantial AI assistance from Codex and Antigravity. The generator and oracles build on *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. The submission uses OpenAI GPT-OSS in Unsloth's BF16 export and White Circle Halo.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
