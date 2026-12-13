# Training GPT-OSS on 69 of its own programs

`ft-gpt-oss` · `unsloth/gpt-oss-20b-BF16` · Public fork branch `work-gptoss` · Team lead: @queelius

I asked GPT-OSS to solve 350 puzzles with Python. I checked the output and kept one solution for each of the 69 puzzles it solved. I trained on those 69 examples, including the model’s analysis and final code.

On two kinds of puzzles missing from training, correct answers rose from **71 to 114 of 300 tries**. Each program had three seconds to print the right integer. On number sequences alone, correct answers rose from 22 to 52 of 150.

We tested both models in [one H200 job](../harmony_mirage/evidence/README.md). We used three seeds on each of 100 questions. Both had medium effort, 3,072 tokens and 96 workers. The gain was 14.33 percentage points. The paired 95% interval ran from 8.33 to 20.33 points.

## Where the gain comes from

On some tries only one model wrote code Python could read. Those cases account for 38 of the 43 extra passes. We chose these two kinds of puzzles and the training schedule after seeing earlier results. We used one training seed.

[Fresh low-effort questions](../harmony_mirage/WRITEUP.md) gave 41 versus 52 solves out of 80 on the same two families. Ten of the eleven net gains came from recurrences. That subgroup was retrospective. Across all 280 questions the interval included zero. A [separate solver](../harmony_mirage/probes/COMPILED.md) using labels from every family and stored programs solved all 280.

## Reproduce

Inside the Halo vLLM image, run this on each checkout using the same saved [submission manifest](submission.yaml). Its command verifies and loads the measured evaluator on both sides.

```bash
python3 -c 'import subprocess,sys,yaml; subprocess.run(["bash","-ec",yaml.safe_load(open(sys.argv[1]))["run"]["command"]],check=True)' /tmp/submission.yaml
```

See the [writeup](../harmony_mirage/WRITEUP.md) for training, controls, credits and costs. The puzzles adapt *The Asymmetric Reasoning-Extraction Mirage* by Towell, Fujinoki and Gultepe. We used OpenAI GPT-OSS via Unsloth and White Circle Halo.

We also used Modal and Nebius.

[X post](https://x.com/queelius/status/2132191990360186923) · [Public writeup](https://huggingface.co/spaces/queelius/gptoss-harmony-mirage-arena) · [Submission branch](https://github.com/queelius/halo/tree/work-gptoss) · [Checkpoint](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage) · [Data](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo)

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
