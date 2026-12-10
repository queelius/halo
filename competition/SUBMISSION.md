# Four-null judge correction for MBPP offline GRPO

**ft-gpt-oss** · `unsloth/gpt-oss-20b-BF16` · Team lead: @queelius

Three offline GRPO runs use the same generated completions in the same order. The first reward uses the visible MBPP assertion. The second adds a cross-family judge score. The third subtracts the mean score the judge gave the same code on four unrelated specifications. It reduces the judge contribution on visible-test successes in proportion to their docstring and comment length. Sparse hidden-test audits on earlier training tasks adjust the judge weight for later groups.

The source experiments are Alexander Towell’s big-probs EXP-038, EXP-041, EXP-045 and EXP-046. The benchmark uses Google Research MBPP, full configuration, at revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c`. The candidate and judge see the task specification. Only the candidate also sees the first test. Both evaluation sets consist of published MBPP tasks held out from training and judge calibration. Their presence in model pretraining is unknown.

## Evaluation

```bash
python -m mbpp_h2.eval --model unsloth/gpt-oss-20b-BF16 --split all --seeds 42,137,2026
```

For a trained run, pass its merged checkpoint as `--model`. Hidden success requires passing every remaining assertion, including supplementary challenge tests when present. Results and the final public branch are pending the H200 runs.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
