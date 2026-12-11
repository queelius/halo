# Ten programs for seven puzzle families

A library of ten model-generated programs solved **330 of 330 original questions** in a retrospective replay. Each question went through a learned text parser and one Python execution. It also passed **280 of 280** on the separate confirmation panel and all **8,878** stress questions. This is a tool-using system with stored code, a parser and additional examples from every family. The competition score still measures what a single checkpoint generates for each problem.

## Run the demonstration

From the branch root on Linux x86-64, use Python 3.12, Jinja2 and the repository's normal sandbox prerequisites. The demonstration needs no weights, GPU, recorded trajectories, private files or network. To regenerate the original 330 problems, check every emitted program hash and run the normal three-second integer checker, use

```bash
python3 -m harmony_mirage.probes.frozen_solver --primary
```

To inspect what the library would emit, pass one original-format question on standard input. This prints the script without running it.

```bash
python3 -c 'from harmony_mirage.families import get_split; print(get_split("eval_id")[0].prompt)' \
  | python3 -m harmony_mirage.probes.frozen_solver
```

The [program bank](../evidence/compiled/programs.json) and [parser](../evidence/compiled/parser.json) are fixed data files. The code checks both digests. The prediction interface accepts only user text. It has no argument for an answer, problem identifier, family, target horizon or generator parameters. On unrecognized text it abstains.

## How we obtained the programs

1. We used the 268 questions from the first A100 panel whose same-family answer functions were unique in the initial splits and that panel. Each has a plain version and a reworded version with a JSON payload. These examples include all seven families. We reused their solutions and labels for this diagnostic. A new-family transfer claim would therefore be inappropriate.
2. The base and submitted models had each generated one answer for each structured prompt with medium effort and an 8,192-token ceiling. These 536 generations cost 2,909,462 completion and 164,036 prompt tokens, including failures. The larger data collection included another twelve questions per model excluded here. During **extraction** we made Python's JSON module available and supplied the displayed object through in-memory standard input. The original checker supplies no such input.
3. Group the structured questions by instructions and top-level keys. For each generated program, require it to solve its own question and every other training question in its group. Of 536 samples, 248 solved their own question and 157 passed this filter. The checks used 8,216 development executions in all. Among eligible candidates for each group, choose the lexicographically smallest SHA-256 of the extracted source. This produced five Base programs and five Self Harmony programs. A group without a qualified candidate receives no answer.
4. Fit the text parser on the 268 prompt pairs alone. It aligns numeric columns, contiguous lists and repeated expressions. For variable-length lists it learns a separator and item positions that reproduce the structured values across the development examples. It retained 19 text formats with at least three examples each. All 268 paired objects were reconstructed exactly.
5. For **deployment**, remove comments, docstrings and the unused JSON import. Replace the program's single JSON read in the Python syntax tree with a literal built from the parsed input. No mathematical operation was changed. The result is a standalone fenced Python program. No model is called at prediction time.

We independently replayed the training questions and original questions using the checker and worker at commit `68d93867ebce376389e64052a1fea72118f1684c`, with no standard input. The 330 emitted program hashes and verdicts can be checked against the archived outcomes. The earlier replay using the modified input contract gave identical verdicts. Every reconstructed object matched the object used to generate its question. Finally, we [reselected programs from the original samples](rediscover.py), this time using only the unmodified no-stdin worker throughout. Extract each model’s final code, replace its JSON read with development values, and test the resulting program. This independently recovered the same 157 qualifying programs and all ten selected sources. The [rediscovery record](../evidence/compiled/rediscovery.json.gz) holds hashes and outcomes for all 536 samples.

## What this comparison tests

The [literal training library](LIBRARY.md) used the original training pool only. It answered 90 of the 330 original questions, rising to 153 after broader input alignment. Here both checkpoints contributed solutions to a new library learned from extra examples in every family. At a single 8,192-token development draw per question, Base alone supplied programs that answered 284 questions. Self Harmony alone covered 276. Pooling both gives the library twice as many draws. The short generation budget of 3,072 tokens yielded 178, 190 and 190 respectively.

The original scores informed this investigation. The stress panel was designed after the first replay. We fixed the parser and bank before drawing it. All 8,878 questions represent different same-family positive-horizon answer functions, excluding the 1,246 distinct functions in the preceding panels and the reserved confirmation questions. The generator and an [independent oracle](../independent_oracle.py) agreed on every new label.

| Family | Solved | Scope |
| --- | ---: | --- |
| Coupled recurrences | 2,048 | New functions |
| Weighted walks | 2,048 | New functions |
| Polynomial sums | 2,048 | New functions |
| Modular systems | 2,048 | New functions |
| Nonlinear counts | 512 | Two forms |
| Three-move games | 126 | All remaining functions |
| Tilings | 48 | All remaining functions |

The 174 finite game and tiling functions already appeared in earlier stress checks of a different library. The other 8,704 were new to both. We tested one drawn question for each function. The result establishes coverage on this finite sample. It leaves open different wordings, new families, arbitrary code and proof of correctness on the entire domain. One earlier [verified program](LIBRARY.md) failed on a specific set of inputs, despite passing every matching training example.

## Will two attempts from one model work?

We saw the first 330 results before fixing this check. Each model made a second attempt on the same 268 structured development prompts, changing the sampling seed. Both rounds used the same fixed settings and paired seeds across models. One-draw policies cost 82,018 prompt tokens and two-draw policies 164,036. We count every generated token, including failures, and every development input on which a program was checked. Generation and verification costs occur before deployment. Each library emits at most one program per question.

For the half-and-half policies, sort the 268 IDs by the SHA-256 of `structure-mixture-v1/` followed by the ID. Use first draws from alternating models, starting with Base. Reverse this assignment for the complementary half. We retained the whole development panel for validation. Each policy keeps its own smallest qualifying digest per group. Qualification, selection and archived deployment outcomes can be [recomputed](REPRODUCE.md) without weights.

| Sampling policy | Draws | Groups | Original / 330 | Confirmation / 280 | Generated tokens | Verification calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base first | 268 | 8 | 284 | 245 | 1,590,918 | 3,451 |
| Base second | 268 | 8 | 276 | 232 | 1,555,830 | 3,552 |
| Self Harmony first | 268 | 8 | 276 | 232 | 1,318,544 | 4,765 |
| Self Harmony second | 268 | 8 | 258 | 219 | 1,268,285 | 4,503 |
| Half each | 268 | 8 | 258 | 220 | 1,451,435 | 3,846 |
| Complementary half | 268 | 9 | 316 | 272 | 1,458,027 | 4,370 |
| Base twice | 536 | 10 | 330 | 280 | 3,146,748 | 7,003 |
| Self Harmony twice | 536 | 9 | 290 | 240 | 2,586,829 | 9,268 |
| Base first + Self Harmony first | 536 | 10 | 330 | 280 | 2,909,462 | 8,216 |
| Base first + Self Harmony second | 536 | 9 | 298 | 259 | 2,859,203 | 7,954 |
| Base second + Self Harmony first | 536 | 8 | 276 | 232 | 2,874,374 | 8,317 |
| Base second + Self Harmony second | 536 | 9 | 290 | 240 | 2,824,115 | 8,055 |

The second Base sample covered the two groups its first draw missed. The resulting Base-only library tied the original pooled solver on both panels. Self Harmony yielded more qualifying programs across two attempts, 176 against 130, but none for the take-away games. It abstained on those 40 questions in each panel. Only one of the four cross-model pairings covered every group. Model diversity is one way of collecting the necessary programs. These draws do not establish that it is required.

The standalone checker and the extraction-time input method agreed on every verdict across 1,326 distinct program-question executions on the original panel and 1,124 on confirmation. All original failures in the table are abstentions. On confirmation one program from the second Self Harmony draw printed a wrong result. Two policies selected it. The other missed questions are abstentions.

### Why 40 correct examples missed a recurrence bug

The failed program passed all 40 development recurrences. It initialized its state using the largest delay in the update rules. If the problem gives four initial values and mentions only delays one through three, this replaces the given fourth value with a computed one. The resulting sequence can disagree all the way to the requested index.

After finding the error, we tested the supplementary program on the same 2,048 stress recurrences as the frozen bank. Exactly two had a shorter maximum delay and those were its two errors. We then sampled 64 more questions with a shorter maximum delay and 64 without that condition. It failed all 64 in the first group and passed all 64 in the second. The frozen bank passed both groups. In all 2,176 trials the supplementary program's exact integer agreed with an independent recurrence after shortening each input stream to its first maximum-delay values. This check explains the failure mode. Its enriched sample cannot estimate ordinary accuracy.

The [audit record](../evidence/compiled/lag_audit.json.gz) lists the candidate digest, question hashes, delays and outcomes. The extra questions use the ordinary recurrence generator with Python random seed `retry-lag-audit-20261211/{draw}` for the recorded draw number. The faulty program belongs to the extra retry, outside the original 157 qualifying programs. Its source remains outside the demonstration.

## Was the program choice lucky?

We replayed every one of the 157 qualifying programs on every original question in its group. All 5,848 executions passed. We repeated the check on the second panel. All 4,975 executions passed there too. In that first sample the ten groups allow 534,957,696 possible choices of one program each. Any such choice would have passed both panels. These are dependent combinations of the same 157 programs. Some groups are fragile. In the original candidate set, only one Base program qualified for the take-away game and only one Self Harmony program for the remainder-and-divisibility problem. Every library built from that first sample used both of these programs.

### Stopping when each group has a program

In a counterfactual replay, we still used all 268 development examples to fit the parser and check each proposed program. We ordered the questions by a fixed hash of the example ID. We alternated which model went first, tried the other model if necessary and skipped each group once a program had passed all its examples. All proposed programs count toward the cost, including failures.

On the fixed order, 45 draws covered all ten groups, with 12,008 prompt tokens, 259,529 generated tokens and 504 development checks. This library also passed all 330 original questions. We designed the replay knowing that the complete set of samples covered these groups. It reuses the recorded generations. Online stopping could change serving conditions and model responses.

The order mattered. For a uniformly random order of the 536 proposals with no pairing constraint, the same stopping rule averages 92.7 draws, 24,098 prompt tokens and 612,730 generated tokens. These are exact expectations under reordering, rounded here. If a group has k qualified programs, each of those proposals comes first among them with probability 1/k. Any failed proposal in the group gets tried only if it comes before all k, with probability 1/(k+1). Weight each proposal’s cost by the applicable probability and add.

## Origin and terms

The generated solutions come from [Unsloth's BF16 GPT-OSS export](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e) and [the Halo self-trained checkpoint](https://huggingface.co/queelius/gpt-oss-20b-self-harmony-mirage/tree/a5b7060dd0cd8540fee989e9270ea209d8d5b3cb). Their prompts are synthetic tasks from this project, adapted from work by Towell, Fujinoki and Gultepe. No teacher outputs, unrelated control datasets or private analysis messages enter this library. The [evidence files](../evidence/compiled/) preserve program origins, candidate hashes, normalized source hashes, support, exact checkpoint revisions and sampling costs. They omit the unselected code and raw model responses.

[OpenAI's upstream model](https://huggingface.co/openai/gpt-oss-20b/blob/main/LICENSE) and the Unsloth card list Apache 2.0. The recorded checkpoint and [data snapshot](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/tree/89492053bfde65f18b16f32dbc2214c5856253f6) have no separate license declaration on their model or dataset cards. The [repository license](../../LICENSE) includes supplemental terms. These references document provenance. They do not assign a new license to model outputs. Alexander Richard Towell led the project. Codex implemented the extraction, parser and verification study with generated Python from the two named checkpoints.
