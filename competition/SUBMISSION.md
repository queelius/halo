# Moving the scratchpad instruction stops tag echo in Gemma

Track `ft-gemma` · `google/gemma-4-26B-A4B-it` · public fork branch `work-gemma`

Team lead: @queelius

Moving one instruction ahead of the question raised base Gemma's two-stage exact match from 51.00% to 99.00%, with no training. With the instruction after the question, Gemma began 62.33% of its two-stage replies with an echoed tag, usually `<note>`. Answer-only training left that rate at 65.33% (p=0.222). Every prepend run had 0 of 300 echoes.

On top of that fix, a checked-equation reward raised GSM8K answers with fully verified arithmetic from 36.44% to 49.56% (and cut mean GSM8K output length from 151.96 to 96.54 tokens vs answer-only RL). The reward rescored Gemma's own completions. Answer-only rewards varied within 17/300 groups. A Python arithmetic checker distinguished completions in 98/300 of the same groups and took 0.053 ms per completion at the median. That gave offline GRPO 5.76× as many prompts with a training signal, using no teacher data.

| Prepend evaluation | Base | Answer-only | Witness reward |
|---|---:|---:|---:|
| GSM8K correct answer with verified equations | 36.44% | 34.67% | 49.56% |
| SVAMP correct answer with verified equations | 73.56% | 72.89% | 79.56% |
| Two-stage correct answers with verified equations | 81.33% | 75.00% | 83.33% |
| English cloze accuracy | 98.33% | 98.33% | 98.33% |

GSM8K final-answer accuracy fell from 95.33% to 94.00% (paired p=0.109375). A two-epoch variant also changed the learning rate and KL penalty and reached 45.11% on the GSM8K equation check. All cloze outcomes matched across prepend runs. The checker confirms each written equation is true, not that it is the right equation for the problem. The cloze result covers 60 stems.

## Reproduce

From the submission checkout in the Halo 1.3.0 inference image, run the following for the witness-reward model. Substitute the base model ID above and a distinct `--output` path (such as `/tmp/gemma_base_eval.json`) for the paired baseline. The evaluator loads both models at the Hub revisions the manifest pins, and `--revision` overrides the pin.

```bash
python3 -m witness_rl.eval --model queelius/gemma-4-26b-a4b-prepend-ast-witness --placement prepend --split all --seeds 42,137,2026 --output /tmp/gemma_eval.json
```

## Platforms used

Modal supplied one H200 for generation, Halo training and evaluation. The team estimates about $9.0 for Modal and $0 for external APIs. Hugging Face hosts the merged checkpoint, dataset and static writeup. [Model](https://huggingface.co/queelius/gemma-4-26b-a4b-prepend-ast-witness) · [Dataset](https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo) · [Space](https://huggingface.co/spaces/queelius/gemma4-prepend-witness-arena) · X post `<X_POST_URL>`

## Credit

Alexander Richard Towell, SIUE, with substantial AI assistance from Claude, Codex and Antigravity. The experiment builds on Halo, Google's Gemma, GSM8K, SVAMP and Towell's prior [verification-stack](https://github.com/queelius/verification-stack) experiments (Track 1: EXP-018, EXP-040, EXP-044, EXP-049 and EXP-055).

## Acknowledgment

Rules read and accepted by: @queelius, 2026-12-10
