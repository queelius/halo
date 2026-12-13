# Which fields did the customer ask to change?

Team lead: @queelius · ft-hf · Qwen/Qwen3-0.6B · public branch `queelius/halo:work-lastcall`

I trained Qwen3-0.6B to flag changes a customer never asked for. It reads the old record and the reply before it sees a proposed edit. An extra or missing field fails the whole request.

On 297 corrections in their original order the trained model got **253 lists right**. The original model got 203 with four examples. I used the correct number of changes to select its top choices.

## What Halo can repeat

The 297 requests span 286 dialogues from 14 services absent from training. I tested three field orders in one RTX 6000 PRO job. The model got **762 of 891** lists right. The original model got two with the same question. I used BF16, SDPA, batches of 96 and seeds 42, 137 and 2026. The single training run used seed 31793.

I tightened the overlap check after seeing the first 464 requests. Before that change the models scored 4 and 1,247 out of 1,392 attempts.

In a separate test I changed an old value and kept the words fixed. The trained model got both versions right in just 2 of 472 pairs. A separate rule raised that to 419. The competition score excludes the rule. The model cannot verify replacement values or approve transactions.

## Reproduce

On stock Halo the manifest selects the base. I checked both loaders offline with the original GPU scores. Run the adapter from the submission branch.

```sh
python -m lastcall.eval --model queelius/lastcall-qwen3-06b-halo
```

Use `--model Qwen/Qwen3-0.6B` for the base. Run `python -m lastcall.audit` to check the saved decisions.
The experiment uses Halo SFT, Qwen3, Schema-Guided Dialogue and SGD-X, our earlier chat template, and MultiWOZ for transfer.
[Writeup and limitations](../lastcall/WRITEUP.md).

[X post](https://x.com/queelius/status/2132191864120127527) · [Public writeup](https://huggingface.co/spaces/queelius/lastcall-halo-review) · [Submission branch](https://github.com/queelius/halo/tree/work-lastcall) · [Checkpoint](https://huggingface.co/queelius/lastcall-qwen3-06b-halo) · [Data](https://huggingface.co/datasets/queelius/lastcall-halo)

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
