# When verified self-training helps GPT-OSS

`ft-gpt-oss` · `unsloth/gpt-oss-20b-BF16` · Public fork branch `work-gptoss` · Team lead: @queelius

We kept the model's own analysis and verified final code in 69 Halo SFT examples. On two families absent from the training pool, exact program accuracy rose from **23.67% to 38.00%**. Python had three seconds to print the target integer.

In [one H200 job](../harmony_mirage/evidence/README.md) Base solved 71/300 and Self Harmony 114/300. Each had medium effort, a 3,072-token cap and 96 concurrent requests. We used three seeds on each of 100 questions. The 95% paired task interval for the 14.33-point gain was +8.33 to +20.33 points.

## Where the gain comes from

Cases where only one model supplied syntactically valid code account for 38 of the 43 net additional passes. Earlier results informed the schedule and our choice of split. We used one training seed.

[Fresh low-effort questions](../harmony_mirage/WRITEUP.md) gave 41 versus 52 solves out of 80 on the same two families. Ten of the eleven net gains came from recurrences. That subgroup was retrospective. Across all 280 questions the interval included zero. A [separate solver](../harmony_mirage/probes/COMPILED.md) using labels from every family and stored programs solved all 280.

## Reproduce

Inside the Halo vLLM image, run this on each checkout using the same saved [submission manifest](submission.yaml). Its command verifies and loads the measured evaluator on both sides.

```bash
python3 -c 'import subprocess,sys,yaml; subprocess.run(["bash","-ec",yaml.safe_load(open(sys.argv[1]))["run"]["command"]],check=True)' /tmp/submission.yaml
```

See the [writeup](../harmony_mirage/WRITEUP.md) for training, controls, credits and costs. The puzzles adapt *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. We used OpenAI GPT-OSS via Unsloth and White Circle Halo.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
