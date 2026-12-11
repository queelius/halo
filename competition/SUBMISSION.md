# What makes Gemma’s arithmetic checkable?

`ft-gemma` · `google/gemma-4-26B-A4B-it` · public fork branch `work-gemma` · team lead @queelius

We trained Gemma on its own answers with Halo Offline GRPO. In one paired RTX 6000 PRO job, correct GSM8K answers with fully verified arithmetic rose from **170 to 227 of 450**. Final-answer accuracy fell from **427 to 419**. On 131 questions, reference operation matches rose from 111 to 140 of 393, though this audit can reject valid alternatives.

An exploratory check required each earlier result to appear as a later operand and the last calculation to reach the answer. Correct replies meeting this test rose from 159 to 216. Numerical links alone cannot establish faithful reasoning.

## How much did checking equality matter?

All arms shared eight completions for each of 300 questions. The format control rewarded readable, defined equations alongside correct answers. The witness reward also penalized false equalities.

| H200, instruction first | Base | Answer-only | Format | Witness |
|---|---:|---:|---:|---:|
| GSM8K correct, out of 450 | 429 | 429 | 423 | 423 |
| GSM8K verified, out of 450 | 164 | 156 | 222 | 223 |
| GSM8K reference operations, out of 393 | 112 | 101 | 136 | 140 |
| SVAMP reference operations, out of 450 | 303 | 300 | 330 | 332 |

The format control recovered nearly all the gain. Only five of 2,400 rewards changed when we checked equality. With one training seed per arm, the benefit of checking truth remains uncertain.

## Where the model fails

At matched seeds, 59 of 60 new hits replaced correct answers with unsupported equation lines. Three hits were lost. Responses with true equations reaching a number different from the reference rose from 3 to 11.

Given a note for a neighboring question, the witness model returned that question’s answer in 40 of 384 Colab draws. All 40 passed the equation checker. Asking Gemma to check the note raised correct answers from 329 to 378, but fewer had fully verified arithmetic.

On H200, putting the instruction first raised two-stage base accuracy from 153 to 297 of 300. Reading the last labeled answer narrowed that difference to 297 versus 298.

## Reproduce

Data seed 42, generation seeds 42, 137 and 2026, temperature 0.7, thinking off, 512 tokens per call. Use the Halo 1.3.0 inference image. For the baseline, substitute the base ID above.

```bash
python3 -m witness_rl.reader_infer --model queelius/gemma-4-26b-a4b-prepend-ast-witness --studies heldout transfer --output-dir "$(mktemp -d)"
```

**Platforms used.** Modal supplied an H200 for the original runs and format control, about $17.85. Colab supplied an RTX 6000 PRO for replication and note tests, about 5.9 compute units. Hugging Face supplied the paired run and follow-up experiments, about $1.75, and hosts the [model](https://huggingface.co/queelius/gemma-4-26b-a4b-prepend-ast-witness), [data](https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo) and [writeup](https://huggingface.co/spaces/queelius/gemma4-prepend-witness-arena). X post `<X_POST_URL>`.

Alexander Richard Towell, SIUE, with substantial assistance from Claude, Codex and Antigravity. Built on Halo, Gemma, GSM8K, SVAMP and Towell’s [verification experiments](https://github.com/queelius/verification-stack).

## Acknowledgment

Rules read and accepted by: @queelius, 2026-12-10
