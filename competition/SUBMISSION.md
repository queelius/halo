# What makes Gemma's arithmetic checkable?

`ft-gemma` · `google/gemma-4-26B-A4B-it` · public fork branch `work-gemma`

Team lead: @queelius

On 150 GSM8K questions with three draws each, training raised correct answers with checkable calculations from **170 to 227 of 450**. Final-answer accuracy fell from **427 to 419**. A reader can inspect more calculations. A calculator still accepts true equations that solve the wrong problem.

## What changed

I used Halo Offline GRPO on Gemma's own answers to 300 questions. The reward favors a correct number with at least one arithmetic equation and every equation true. In an H200 control I kept the grammar and ignored equality truth. Only five of 2,400 rewards changed. This control reached 222 verified answers, against 223 with the full reward.

## What else explains the gain?

On the paired RTX 6000 PRO run, the base model already had the right number in all 60 new verified hits. Its work was unreadable in 59. Three hits were lost. Reference operation matches rose from 111 to 140 of 393. True equations reaching a number different from the reference rose from 3 to 11.

I froze three prompts before testing the remaining 1,169 public questions on an A100. Each row below counts 3,507 draws per checkpoint. The last column counts different numbers accompanied by true equations.

| Instruction | Verified, base → trained | Exact, base → trained | Different, base → trained |
|---|---:|---:|---:|
| Original | 1,597 → 2,102 | 3,281 → 3,241 | 42 → 92 |
| Explicit rules | 2,560 → 2,632 | 3,217 → 3,182 | 194 → 227 |
| Rules and example | 2,769 → 2,854 | 3,165 → 3,174 | 246 → 255 |

With explicit rules the base already exceeds the trained model under the original prompt. Reference errors explain some disagreements. I used the published keys throughout. Training ran once per setting. Broad retention remains open.

## Reproduce

Use Halo's 1.3.0 vLLM image. The RTX run used seeds 42, 137 and 2026, temperature 0.7, thinking off and 512 output tokens. Substitute the base ID above for the other side.

```bash
python3 -m witness_rl.reader_infer --model queelius/gemma-4-26b-a4b-prepend-ast-witness --studies heldout transfer --output-dir "$(mktemp -d)"
```

Alexander Richard Towell, SIUE, with substantial assistance from Claude, Codex and Antigravity. Built on Halo, Gemma, GSM8K, SVAMP and [my earlier verification experiments](https://github.com/queelius/verification-stack). The [study](../witness_rl/WRITEUP.md) covers the controls, data pins, failure cases and platforms.

## Acknowledgment

Rules read and accepted by: @queelius, 2026-12-10
