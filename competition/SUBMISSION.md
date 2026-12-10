# Harmony reasoning and code distillation

**ft-gpt-oss** · `unsloth/gpt-oss-20b-BF16` · Team lead: @queelius

This experiment adapts the seven generated integer problem families and exact solvers from Alexander Richard Towell’s *The Asymmetric Reasoning-Extraction Mirage* (Paper B, `small-model-harnesses`). The model writes a self-contained Python program. It earns one point when the program runs within three seconds and prints the oracle integer.

Three Halo SFT arms compare frontier code alone, student analysis plus code, and the same frontier code with its analysis. The primary comparison uses the same verified tasks in every arm. A second dataset matches counts within each family. Offline GRPO uses four student draws per task with binary rewards and can start from the base or the merged frontier Harmony checkpoint.

The separate 35-task base pilot uses seed 42. Its default gate requires at least seven misses. Evaluation covers new instances from five training families, two held-out families, and a fresh mix of all seven. The training and pilot results, model release, and final public branch are pending.

```bash
python -m harmony_mirage.eval --model unsloth/gpt-oss-20b-BF16 --split all --seeds 42,137,2026
```

Use the same command with the merged checkpoint for a trained model. The score measures exact program output on these families. The dataset audit records task overlap, token counts and how often Halo’s text-based GRPO reader retokenizes a sampled completion differently.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
