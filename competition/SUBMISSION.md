# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Team lead: @queelius

## What changed and why

Three offline GRPO arms test whether moving the scratchpad instruction before the question helps Gemma, and whether rewarding correct arithmetic adds a benefit. Gemma samples both placements on the same GSM8K training questions and seeds. The two prepend arms use identical completions. Training uses final answers without gold rationales.

## Result

Training and model evaluation on one H200 are pending.

## How to reproduce

The evaluator scores the base model by default. Pass the merged checkpoint with `--model` and select the corresponding placement for each trained arm.

```bash
python -m witness_rl.eval --split all --placement prepend --seeds 42,137,2026
```

## What it builds on

The arithmetic witness, placement contrast and forgetting control follow Alex Towell’s Track 1 experiments EXP-018, EXP-040, EXP-044, EXP-049 and EXP-055. GSM8K and SVAMP snapshot revisions are pinned in `witness_rl/data.py`.

## Limits

The witness checks explicit arithmetic equalities. Whether the model chose the right calculation for the word problem requires separate evidence. The English forgetting control measures accuracy on 60 cloze stems.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
