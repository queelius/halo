# GPT-OSS improves with verified self-generated Harmony traces

Track `ft-gpt-oss` · Base `unsloth/gpt-oss-20b-BF16` · Public fork branch `work-gptoss`

Team lead: @queelius

Halo SFT on 189 verified DeepSeek-V4.1-Flash solutions gave GPT-OSS no significant gain overall on generated math-and-code puzzles. On puzzle families absent from training it fell below the base, from 24.00% to 11.67% (paired p=6.46e-06). Halo SFT on 69 traces of puzzles the base model had solved itself raised that unseen-family score from 24.00% to 35.33% (p=0.000374).

Overall, this Self Harmony model scored 24.44% against 11.82% for the base (p=4.11e-18). The teacher arms scored 12.42% with code alone (p=0.7 against the base) and 14.55% with teacher reasoning shortened 8.3-fold in characters (p=0.057). Self Harmony led teacher arms by 9.9 to 12.0 percentage points overall and by 18.7 to 23.7 points on unseen families. Offline GRPO from the Self Harmony checkpoint on cached base-policy rollouts cut its accuracy to 19.70% (p=0.00148).

Halo SFT kept the native Harmony analysis and code of the base policy's verified solutions. The test scores exact Python output against deterministic oracles on 330 held-out tasks at 3 seeds, with N about 10^10 to 10^13. The full training sets differ in size and family mix, and this is one training seed. Self traces exist only for the 69 tasks the base solved at least once in four tries. Self Harmony hit the token cap on 60.2% of attempts, against 72.32% for the base. Every arm, the base included, scored 0/120 on `poly_weighted_sum`. The teacher arms hit the cap on 0.3% to 1.5% of attempts, and both scored below the base on unseen families.

## Reproduce

Use the public Halo vLLM image, the measured evaluation backend. Run these commands from the submission checkout.

```bash
python3 -m harmony_mirage.eval --backend vllm --model queelius/gpt-oss-20b-self-harmony-mirage --split all --seeds 42,137,2026 --output /tmp/gptoss_eval.json
python3 -m harmony_mirage.eval --backend vllm --model unsloth/gpt-oss-20b-BF16 --split all --seeds 42,137,2026 --output /tmp/gptoss_base_eval.json
```

The commands have not been timed from a clean checkout. On Modal the same evaluation took 61 minutes for Self Harmony and 63 minutes for the base, each on one H200. The manifest gives the self-only harvest and Halo training command, which writes a standalone merged BF16 checkpoint.

## Platforms used

Modal supplied one H200 for the pilot, harvest, training and evaluation at an estimated $25. Nebius Token Factory cost about $3 for the teacher comparisons. The winning path used $0 in external teacher APIs. Hugging Face hosts the checkpoint, dataset and static writeup. [Model](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage) · [Dataset](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo) · [Space](https://huggingface.co/spaces/queelius/gptoss-harmony-mirage-arena) · X post `<X_POST_URL>`

## Credit

Alexander Richard Towell, SIUE, with substantial AI assistance from Codex, Antigravity and Claude. The generator and oracles build on *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. The submission uses OpenAI GPT-OSS in Unsloth's BF16 export and White Circle Halo.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
