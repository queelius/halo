# Teaching Gemma to show arithmetic a program can check

`ft-gemma` · `google/gemma-4-26B-A4B-it` · public fork branch `work-gemma`

Team lead: @queelius

I trained Gemma to write out the arithmetic behind each answer. I tried 150 GSM8K problems three times each on one RTX 6000 PRO. Correct answers with checkable calculations rose from **170 to 227 of 450**. In all 60 new passes the original model already had the right number. Three replies lost a pass. Correct final answers fell from 427 to 419.

## What changed

I trained on Gemma’s replies to 300 questions with Halo offline GRPO. The full reward checks the number and the equations. In a separate H200 test I kept the format checks and stopped testing equality. Only five of 2,400 rewards changed. That model got 222 correct answers with checkable work. The full reward got 223.

## Does a clearer prompt help?

On the RTX test the checker couldn’t read the original work in 59 of the 60 gains. Matches to the reference operations rose from 111 to 140 of 393. Correct arithmetic reaching a different number from the reference rose from 3 to 11.

I froze three prompts before testing the remaining 1,169 public questions on an A100. Each row below counts 3,507 draws per checkpoint. The last column counts different numbers accompanied by true equations.

| Instruction | Verified, base → trained | Exact, base → trained | Different, base → trained |
|---|---:|---:|---:|
| Original | 1,597 → 2,102 | 3,281 → 3,241 | 42 → 92 |
| Explicit rules | 2,560 → 2,632 | 3,217 → 3,182 | 194 → 227 |
| Rules and example | 2,769 → 2,854 | 3,165 → 3,174 | 246 → 255 |

With explicit rules the base already exceeds the trained model under the original prompt. Reference errors explain some disagreements. I used the published keys throughout. Training ran once per setting. We do not know how other skills changed.

## Reproduce

Use Halo's 1.3.0 vLLM image. The RTX run used seeds 42, 137 and 2026, temperature 0.7, thinking off and 512 output tokens. Substitute the base ID above for the other side.

```bash
python3 -m witness_rl.reader_infer --model queelius/gemma-4-26b-a4b-prepend-ast-witness --studies heldout transfer --output-dir "$(mktemp -d)"
```

Alexander Richard Towell, SIUE, with substantial assistance from Claude, Codex and Antigravity. Built on Halo, Gemma, GSM8K, SVAMP and [my earlier verification experiments](https://github.com/queelius/verification-stack). The [study](../witness_rl/WRITEUP.md) covers the controls, data pins, failure cases and platforms.

Modal supplied the training hardware.

[X post](https://x.com/queelius/status/2132191951684321533) · [Public writeup](https://huggingface.co/spaces/queelius/gemma4-prepend-witness-arena) · [Submission branch](https://github.com/queelius/halo/tree/work-gemma) · [Checkpoint](https://huggingface.co/queelius/gemma-4-26b-a4b-prepend-ast-witness) · [Data](https://huggingface.co/datasets/queelius/witness-rl-gemma4-halo)

## Acknowledgment

Rules read and accepted by: @queelius, 2026-12-10
