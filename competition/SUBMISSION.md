# Moving the scratchpad instruction stops tag echo in Gemma

Track `ft-gemma` · `google/gemma-4-26B-A4B-it` · public fork branch `work-gemma`

Team lead: @queelius

With the instruction after the question, Gemma began 62.33% of its two-stage replies with a tag, usually `<note>`. After answer-only training, the rate reached 65.33% (p=0.222). Moving the same instruction before the question gave 0/300 echoes in every prepend run. On the base model alone, two-stage last-line exact match rose from 51.00% to 99.00%.

We then changed how Halo scored Gemma's own completions. Answer-only rewards varied within 17/300 groups. A Python arithmetic checker distinguished completions in 98/300 of the same groups and took 0.053 ms per completion at the median. That gave offline GRPO 5.76× as many prompts with a training signal, using no teacher data.

| Prepend evaluation | Base | Answer-only | Arm 3 witness |
|---|---:|---:|---:|
| GSM8K correct answer with verified equations | 36.44% | 34.67% | 49.56% |
| SVAMP correct answer with verified equations | 73.56% | 72.89% | 79.56% |
| Two-stage correct answers with verified equations | 81.33% | 75.00% | 83.33% |
| English cloze accuracy | 98.33% | 98.33% | 98.33% |

GSM8K final-answer accuracy fell from 95.33% to 94.00% (paired p=0.109375). The Arm 3b recipe changed the learning rate and KL penalty along with the epoch count and reached 45.11% on the GSM8K equation check. All cloze outcomes matched across prepend runs. The equations establish arithmetic consistency. The cloze result covers 60 stems.

## Reproduce

From the submission checkout in the Halo 1.3.0 inference image, run the following for Arm 3. Substitute the base model ID above and a distinct `--output` path (such as `/tmp/gemma_base_eval.json`) for the paired baseline.

```bash
python3 -m witness_rl.eval --model queelius/gemma-4-26b-a4b-prepend-ast-witness --placement prepend --split all --seeds 42,137,2026 --output /tmp/gemma_eval.json
```

## Platforms used

Modal supplied one H200 for generation, Halo training and evaluation. The team estimates about $9.0 for Modal and $0 for external APIs. Hugging Face hosts the merged checkpoint, dataset and static writeup. [Model](https://huggingface.co/queelius/gemma-4-26b-a4b-prepend-ast-witness) · [Dataset](https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo) · [Space](https://huggingface.co/spaces/queelius/gemma4-prepend-witness-arena) · X post `<X_POST_URL>`

## Credit

Alexander Richard Towell, SIUE, with substantial AI assistance from Claude, Codex and Antigravity. The experiment builds on Halo, Google's Gemma, GSM8K, SVAMP and Towell's prior Track 1 experiments.

## Acknowledgment

Rules read and accepted by: @queelius, 2026-12-10
