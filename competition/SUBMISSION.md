# Last Call

@queelius · ft-hf · Qwen/Qwen3-0.6B · intended public branch `queelius/halo:work-lastcall`

A customer corrects a booking. Before looking at the proposed patch, which fields should change?
I taught a small model to answer Yes or No for each field. One extra or missed field fails the request.

## Result

On 297 corrections from 14 held-out services, the adapter recovered **762 of 891** complete sets, up from **2 of 891**.
The three field orders (42, 137, 2026) reuse 286 dialogues in the same RTX 6000 PRO job. BF16, SDPA, batch 96. One training seed, 31793.
I added a stricter overlap screen after seeing the original 464 requests. On those, the scores were 1,247 and 4 out of 1,392.

The base often changes too many fields. In the original order, four examples and the correct change count bring it to 203 of 297. The adapter gets 253 without the count.
Changing only the old value exposes a failure. The adapter passes both sides of just 2 of 472 pairs.
It cannot check a replacement value or authorize a transaction.

## Reproduce

On stock Halo the manifest selects the base. I checked both loaders offline with recorded GPU scores. Public downloads and a new GPU run remain unverified. Score the candidate here with

```sh
python -m lastcall.eval --model queelius/lastcall-qwen3-06b-halo
```

Use `--model Qwen/Qwen3-0.6B` for the base. Run `python -m lastcall.audit` to check the saved decisions.
The experiment uses Halo SFT, Qwen3, Schema-Guided Dialogue and SGD-X, our earlier chat template, and MultiWOZ for transfer.
[Writeup and limitations](../lastcall/WRITEUP.md). Private draft. Release steps pending.

## Acknowledgment

- Rules read and accepted by: @queelius, 2026-12-10
