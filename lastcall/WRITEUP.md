# Which fields did the customer ask to change?

Team lead: @queelius

Alexander Richard Towell · White Circle Halo Competition · `ft-hf`

A customer moves a booking for three from Monday to Friday. The booking system also changes the party size. I want a second check that catches the extra edit.

I trained Qwen3-0.6B to read the old record and the customer’s reply. It picks the fields that should change before it sees the proposed edit. It has to get the whole list right.

On 297 requests, the trained model got **253 right** in the original field order. The original model got **203** with extra help. I gave it four examples. Then I used the answer key to decide how many of its top choices to keep. The trained model got no such help.

For Halo, I changed the order of the fields. I tried three orders for each request. The trained model got 762 of 891 lists right. The original model got two without help. The 297 requests come from 14 services absent from training. I screened for similar wording after seeing the first results.

I’d use this as a second check. It can flag an extra field. It can’t tell whether Friday is the right replacement date.

## What counts as a change?

I used [Schema-Guided Dialogue](https://arxiv.org/abs/1909.05855), or SGD. In a correction, the user rejects a confirmation, gives new details and accepts a later confirmation. I checked which fields changed in the record and in the next confirmation. I kept cases where both matched the fields the customer named. Each correction changes at least one field and leaves at least one alone. A separate set covers approvals. The inputs stop at the reply. The next confirmation and final acceptance only check the label.

I expanded 2,452 training turns into 8,960 questions. Each gives the prior record, reply and one field with its description. I take the higher of the model’s two scores, Yes or No. A request fails if even one field is wrong. The model never sees the proposed replacement or the desired number of edits. `scope.review` compares the prediction with a patch afterwards. Even a perfect field match would miss a wrong replacement date.

## How much help did the original model need?

Here “base” means the original Qwen. Both columns use the same test. Before scoring, I chose 464 corrections from services left out of training. After seeing results I added a stricter overlap check. It removes 167 requests with a close match to training in any of three text views, leaving 297. The model, probabilities and decision rule stay fixed. Both columns use the original order here.

| Exact requests | Original /464 | Stricter /297 |
|---|---:|---:|
| Base, same question | 1 | 0 |
| Base, four examples | 25 | 12 |
| Field frequency from training | 106 | 28 |
| Seven nearest replies with the field | 139 | 47 |
| Word and character logistic regression | 182 | 63 |
| Base, four examples, given number of changes | 355 | 203 |
| Last Call | **416** | **253** |
| Last Call, given number of changes | 451 | 284 |

The base often says Yes to unrelated fields. Moving its threshold to the best one on 112 development corrections recovers only 13 of the stricter 297. Ranking works better. In the rows with the count, I take the highest scores up to the correct count, breaking ties in record order. This diagnostic gives away part of the answer. It shows why the unassisted base alone overstates how much the adapter had to learn.

In the full native test, Last Call gets 524 of 577 corrections and 569 of 577 approvals. It gets 89 of 95 two-field changes. Hiding the reply leaves 7 of the 464 held-out corrections correct. Hiding the entire old record still leaves 350.

## Change the record and keep the reply

A customer asks for French subtitles. When the record says English, Last Call correctly flags the language. When it already says French, the model still wants to change it.

I made 472 pairs from the full test. In one half I replaced one old value with the value explicitly requested. All other fields and the entire reply stayed fixed. The model should now leave that field alone. Both complete answers must be right. This is a separate test from the 297 requests above. We ran it on the two trained models. We have no paired score for the original Qwen. This constructed test deliberately makes literal matching useful.

| Method | Original /472 | Modified /472 | Both /472 |
|---|---:|---:|---:|
| Last Call | 423 | 3 | **2** |
| Second adapter | 432 | 386 | **355** |
| Last Call with a literal rule | 425 | 447 | **419** |

In training, just 19 of 1,961 corrections repeated an unchanged value literally. For a second adapter, I swapped 1,952 redundant negative questions for cases where the requested value was already present. I kept every positive and held the number of questions, steps, seed and recipe fixed. The probability of changing the target fell in all 472 pairs. The model flipped that decision correctly in 451. It could still miss another field.

The separate rule is simple. If the reply contains an old value as a sequence of whole words, suppress that edit. The rule can misread "Not Friday, Saturday." It also ignores aliases. I kept it out of the competition score.

## A test on human conversations

I first inspected 320 [MultiWOZ 2.2](https://arxiv.org/abs/2007.12720) test transitions. These inspired the rule. I then fixed the follow-up and scored 282 previously untouched development transitions in 242 dialogues. These are annotated state changes with stable keys, without the SGD confirmation requirement. The labels can reflect annotation repairs or context the model cannot see.

| Method | First look /320 | Fresh /282 | Extra field on fresh | Missed field on fresh |
|---|---:|---:|---:|---:|
| Base | 1 | 0 | 266 | 16 |
| Base, four examples | 7 | 8 | 234 | 54 |
| Last Call | 145 | 149 | 81 | 77 |
| Second adapter | 171 | 161 | 17 | 105 |
| Last Call with literal rule | 174 | **173** | 44 | 81 |

The rule fixed 25 fresh requests and broke one. The second adapter fixed 27 and broke 15 relative to Last Call. It made fewer extra edits, but missed too many requested ones. On the 273 fresh cases with a single change, ranking only the highest field improved from 216 to 241. That analysis came afterwards. The second adapter missed my predeclared requirement to gain 20 fresh requests and beat the rule. I kept the first.

## Where I would trust the result

Ordering matters little. On the stricter cohort the three scores are 250, 257 and 255. Grouping by dialogue, the paired improvement over zero-shot is 85.29 percentage points with a 95% bootstrap interval of 81.33 to 89.12. The orders reuse the same 286 dialogues. The interval describes this set and these fixed weights. It omits retraining and new-service variation.

Prompt wording matters a great deal. Reversing the record leaves 417 of 464 right. The [SGD-X](https://arxiv.org/abs/2110.06800) v5 names and descriptions leave 370. Four alternative questions give 225, 84, 56 and 6. The last loses to the base model's 76. On the stricter test the model missed 39 requests in every order. In 12, the user wanted a different recipient. The model also flagged the location.

A small forced-choice control fell from 60 to 57 correct out of 216. On 432 short generations, strict successes rose from 0 to 99 as the adapter learned to obey the output format. A looser reading gives 88 to 119. I would use the adapter for one fixed review question and require a person to check every proposed change.

## What this adds

[SOM-DST](https://aclanthology.org/2020.acl-main.53/) already separates deciding which fields to update from generating values. [Dual Slot Selector](https://aclanthology.org/2021.acl-long.12/) studies slot selection. [CoCo](https://arxiv.org/abs/2010.12850) tests trackers with counterfactuals, and [Correctable-DST](https://aclanthology.org/2022.emnlp-main.56/) trains on altered prior states. [DeRef](https://arxiv.org/abs/2610.18497) studies verification of tool arguments.

Our test keeps the words fixed and changes one old value. It separates spotting a mention from deciding whether the record needs an edit. The ordinary test hid much of that difference.

## Reproduce

Use the Halo image on this branch. Run `python -m lastcall.eval --model Qwen/Qwen3-0.6B` for the original model. For the [adapter](https://huggingface.co/queelius/lastcall-qwen3-06b-halo), run `python -m lastcall.eval --model queelius/lastcall-qwen3-06b-halo`. Run `python -m lastcall.train` to train on the [dataset](https://huggingface.co/datasets/queelius/lastcall-halo). The offline audit is `python -m lastcall.audit --out /tmp/results.json`. See [the protocol](README.md) for source pins, thresholds, controls and error counts.

## Files and code

[Base `c1899de289`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) · [Checkpoint `34c1750bfd`](https://huggingface.co/queelius/lastcall-qwen3-06b-halo/tree/34c1750bfd13fe9e6eb643d6bf7a0bbb81849e4b) · [Dataset `1b997d2f72`](https://huggingface.co/datasets/queelius/lastcall-halo/tree/1b997d2f72eaab43af547af6c7f13e84a29132fd)

The [submission branch](https://github.com/queelius/halo/tree/work-lastcall) contains the [manifest](../competition/submission.yaml), [training configuration](https://github.com/queelius/halo/blob/work-lastcall/lastcall/sft.yaml) and [data preparation code](https://github.com/queelius/halo/blob/work-lastcall/lastcall/corpus.py). We used [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). Use `run.command` on each checkout to score both models. Use `finetune.command` to train from the saved data.

## Platforms used

Hugging Face Jobs ran two Halo Blackwell 1.3.0 jobs on one RTX PRO 6000 apiece. Each included one training run and evaluation. The second job measured base, candidate and second adapter in the same process. Both ran the stock Halo SFT script with BF16, SDPA and rank 16. One epoch took 280 steps with batches of 32. We used a learning rate of 0.00015 and seed 31793. Evaluation used batches of 96 field queries. Together the two jobs used $0.45833 in prepaid credits. The Hub hosts the adapter, dataset and static writeup.

I used [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca), [SGD and SGD-X at e852981](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78), and [MultiWOZ 2.2 at fe0c8e6](https://github.com/budzianowski/multiwoz/tree/fe0c8e65cfcd8462bd33c86e35f21addc84ca82b/data/MultiWOZ_2.2). The non-thinking template and general controls adapt our earlier Halo work. Shannon (OpenAI Codex, GPT-6) helped design, implement, run and analyze the experiments and draft this report. Claude Fable 5.2 reviewed the report and post.
