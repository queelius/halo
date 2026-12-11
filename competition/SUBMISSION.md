# When verified self-training helps GPT-OSS

`ft-gpt-oss` · `unsloth/gpt-oss-20b-BF16` · Public fork branch `work-gptoss` · Team lead @queelius

Halo SFT on 69 verified self-generated examples raised exact program accuracy from **23.67% to 38.00%** on two families absent from training. We kept the model’s native Harmony analysis and final answer. Python had three seconds to print the target integer.

In [one H200 job](../harmony_mirage/evidence/README.md), Base solved 71/300 and Self Harmony 114/300. Both used medium effort and a 3,072-token cap. We sampled three seeds on each of 100 questions, with 96 concurrent requests. Resampling whole tasks within family gave a 95% interval of 8.33 to 20.33 points for the 14.33-point gain.

## What the comparison covers

On 52 paired draws, both supplied syntactically valid code. They solved 45 and 50 respectively. The 113 draws where only one supplied valid code account for 38 of the 43 net additional passes. This breakdown depends on the generated output.

We selected these two families after auditing the broader benchmark. Earlier scores on these questions were known. Two other questions in the original 330 share an answer function with training. The original four-worker result was 11.82% to 24.44% on all 330. We used one training seed.

Using the same 69 prompts, training on self-generated final messages beat training on DeepSeek final messages. On [GSM8K](../harmony_mirage/probes/README.md), self final-only scored 18/192. Supplying the three-token analysis opener raised this to 180. The intervention changed token use. On further programming questions at low effort, Base solved 122 and Self Harmony 138. The 95% interval for the difference included zero.

A [separate solver](../harmony_mirage/probes/COMPILED.md) learned a parser and collected ten programs using labeled examples from every family. Stored code solved all 280 confirmation questions. The checkpoint generates each solution from scratch.

## Reproduce on the Halo vLLM image

```bash
python3 -m harmony_mirage.eval --backend vllm --model queelius/gpt-oss-20b-self-harmony-mirage --split eval_ood_family --workers 96 --seeds 42,137,2026 --output /tmp/gptoss_eval.json
python3 -m harmony_mirage.eval --backend vllm --model unsloth/gpt-oss-20b-BF16 --split eval_ood_family --workers 96 --seeds 42,137,2026 --output /tmp/gptoss_base_eval.json
python3 -m harmony_mirage.paired /tmp/gptoss_base_eval.json /tmp/gptoss_eval.json
```

[The manifest](submission.yaml) stages the pinned training rows. The teacher control needs eight extra messages outside the release.

## Platforms used

Modal supplied H200s (about $0.87 for the paired rerun, about $25 originally and $4.694 for other checks). Nebius supplied teacher outputs (about $3 plus $0.2234 estimated). The submitted model used no teacher API. Hugging Face hosts the [model](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage), [data](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo) and [writeup](https://huggingface.co/spaces/queelius/gptoss-harmony-mirage-arena). We used clab for independent validation.

Alexander Richard Towell, SIUE, with substantial AI assistance from Codex, Antigravity and Claude. The puzzles adapt *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. We used OpenAI GPT-OSS via Unsloth and White Circle Halo.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
