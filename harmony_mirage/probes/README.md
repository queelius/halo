# When does verified self-training help?

Changing the instructions changed which checkpoint led on the first new panel. Under the default medium reasoning setting, the submitted checkpoint returned more correct programs within 3,072 tokens. At low effort, both models solved more problems and Base led on that run. A repetition and a separate confirmation panel give a more mixed picture. These trials also show how much a three-token channel opener can change the answers to arithmetic questions.

These are independent A100 checks. The [paired H200 evaluation](../evidence/README.md) uses a different problem mix, backend and sampling schedule. The headline covers only its 100 questions from the two families absent from training.

## New problem instances

We drew 40 new problems in each of seven families. None reused an input parameter structure from the 715 original problems, which include pilot and training candidates. The independent oracle checked all target integers. The same family generators and algorithms still apply. Prompt hashes, outcomes, length limits and costs are in the [score archive](../evidence/a100/). It contains no sampled text.

Each model answered the same 280 questions once with the same per-question seed, temperature 0.7, top-p 0.95 and a fixed template date of December 11, 2026. Python had three seconds to print the target integer. The table counts all 280 questions at every limit, including invalid programs and incomplete answers. Medium effort used one response per problem up to 8,192 tokens. Each shorter limit is a cut of that response before decoding or execution. Low effort used a separate 3,072-token run. The cuts are paired observations.

| Effort | Output token cap | Base | Self Harmony | Change in points | Paired task 95% interval | Mean generated tokens, base / trained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium | 1,536 | 5 | 11 | +2.14 | −0.36 to +4.64 | 1,519 / 1,472 |
| Medium | 3,072 | 25 | 67 | +15.00 | +10.36 to +19.64 | 2,944 / 2,702 |
| Medium | 4,096 | 50 | 88 | +13.57 | +8.21 to +18.93 | 3,752 / 3,312 |
| Medium | 6,144 | 93 | 116 | +8.21 | +1.79 to +14.64 | 4,992 / 4,301 |
| Medium | 8,192 | 112 | 131 | +6.79 | +0.36 to +13.21 | 5,954 / 5,069 |
| Low | 1,536 | 89 | 80 | −3.21 | −9.29 to +2.86 | 1,182 / 1,248 |
| Low | 3,072 | 126 | 114 | −4.29 | −11.07 to +2.50 | 1,495 / 1,746 |

At 3,072 tokens the trained model gained 53 and lost 11 problems at medium effort. The base hit the cap 238 times, compared with 183 for Self Harmony. At low effort the trained model gained 41 and lost 53. It reached the cap 53 times against 27 for the base. The low-effort comparison alone leaves considerable uncertainty (exact paired p = 0.256). The change in the trained model's advantage between settings is −19.29 points, with a paired 95% interval of −27.50 to −11.07 and exact p = 0.0000213.

We added the low-effort check after seeing the medium results. The two runs also differ in batch composition and the originally requested generation limit. Changes in vLLM scheduling can affect sampled tokens. This comparison measures the observed change across settings. A pure causal effect of effort would require controlling scheduling as well.

Intervals resample whole tasks within family. The two-sided tests swap paired outcomes for each task. A percentile interval and an exact test can disagree near a threshold, as at 8,192 tokens (p = 0.0614). The intervals apply to a fixed family mix with one draw per question. Other than the main 3,072-token medium comparison, interpret the many cuts and subgroup checks as diagnostics.

## A changed input contract

Rewording the questions and showing the arguments in a JSON object reduced both models to 4/280 at 3,072 tokens and to 4 versus 10 at 8,192. The checker presents the entire prompt to the model and supplies no separate input to the generated program. At 3,072 the base had 58 execution failures and Self Harmony had 100. The prompts changed both wording and input representation, so the cause cannot be assigned to either in isolation.

## Self-generated final messages and unrelated skills

The two [matched controls](../evidence/README.md) were trained on the same 69 prompts as the submitted checkpoint. We scored all four checkpoints with the same medium-effort template and 3,072-token ceiling. The code-only arms used single capped runs and the other program scores use the corresponding prefixes above. The control questions are disjoint from the program questions. Greedy generation had to produce exactly one offered label on ARC-Challenge and exactly an integer on GSM8K. No answer was extracted from prose.

| Checkpoint | Programs / 280 | ARC-Challenge / 192 | GSM8K / 192 |
| --- | ---: | ---: | ---: |
| Base | 25 | 160 | 178 |
| Self Harmony | 67 | 161 | 183 |
| Self final messages | 56 | 93 | 18 |
| Teacher final messages | 19 | 140 | 21 |

For the self final-only model, 147 GSM8K responses were valid but wrong integers. Crediting all 27 format failures would raise the score to at most 45. Both final-only models emitted no analysis tokens on these control questions. The difference could involve channel selection, the shortened training targets, or other changes in what the models learned. Control performance is limited evidence about retention. It cannot establish general capability.

The A100 runs used the exact tensor values in the source checkpoints. For each final-only model, a reconstruction from rank-16 adapters initially disagreed on a few tensors. A CUDA recalculation left one mismatched tensor per checkpoint. We copied those two tensors from the originals and verified all 411 tensor hashes in each model before evaluation. The champion was loaded from the pinned Hugging Face release. The auxiliary checkpoints are separate from that public model.

## A prospective low-effort comparison

After the first fresh panel, we treated its 280 questions as development. We drew 280 further questions from the same seven generators, 40 per family. The second panel excludes every earlier input structure and every earlier same-family answer function of a positive target horizon. Its functions are distinct within each family. An independent oracle checked every target. Each model received both panels in the same generation run. We locked the [choice from development](../evidence/prospective/decision.json) before scoring any confirmation responses.

The [three prompts](prospective.py) are the original instruction, a request for direct code without planning, and a request for brief internal planning before writing the code. Both new prompts require one complete code block, embedded inputs, no reading from standard input and efficiency for the full target. All use low effort, the same per-question seed and a 3,072-token cap. We chose one trained model and prompt and separately chose a base prompt. We ranked by correct answers, then by fewer generated tokens, fewer total tokens and finally lexical order. The winning prompt for both was the request for planning. The chosen model was Self Harmony.

| Checkpoint | Development, standard / direct / plan | Confirmation, standard / direct / plan | Confirmation, 3,072-token retries |
| --- | ---: | ---: | ---: |
| Base | 113 / 110 / 120 | 108 / 109 / 122 | 129 |
| Self Harmony | 115 / 134 / 145 | 137 / 129 / 138 | 138 |
| Self final-only | 56 / 53 / 55 | 55 / 55 / 57 | 68 |
| Fixed midpoint, outside selection | 62 / 68 / 65 | 63 / 67 / 76 | 84 |

On the locked comparison Self Harmony answered **138 versus 122 of 280**. It gained 53 and lost 37 questions. The 5.71-point difference had a paired 95% interval of −0.71 to 12.14, exact p = 0.113. Both models received 101,254 prompt tokens. Self Harmony used 439,688 generated tokens and Base used 390,240. That is 314 versus 313 correct answers per million generated tokens or 255 versus 248 per million total tokens. Those ratios describe this workload and omit Python execution time.

The unselected standard prompt gave 137 versus 108 on this panel. The gap between prompts changed from development to confirmation. Asking for planning added only one correct answer relative to the standard prompt for Self Harmony, and nine relative to the other prompt with the same code requirements. Neither comparison separates reliably from zero. On the first 280 tasks, repeating the low-effort standard prompt on the larger mixed batch changed the Base score from 126 to 113 and the trained score from 114 to 115. Thirteen Base outcomes and nine Self Harmony outcomes flipped. Counts can move even when the model, task and seed stay fixed.

### Retrying at fixed cost

We froze a second choice on development. Use one checkpoint for up to three calls, in the order direct, planning, standard. Stop after two executed integers agree, when the budget is exhausted or after the third attempt. Vote for the most common returned integer, breaking ties by the earliest occurrence. Every attempt costs its actual generated tokens and the whole prompt. If the budget cuts a response short, we truncate its tokens **before** decoding or searching for code. These are replays of capped samples. They do not estimate wall-clock time or how a shorter generation request would affect batching.

| Limit across calls | Base correct | Self Harmony correct | Calls, base / trained | Generated tokens, base / trained | Prompt tokens, base / trained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,536 generated | 99 | 100 | 528 / 468 | 413,473 / 414,695 | 184,268 / 163,631 |
| 3,072 generated | 129 | 138 | 676 / 614 | 723,615 / 744,450 | 235,337 / 215,426 |
| 4,096 generated | 144 | 146 | 725 / 684 | 862,570 / 911,366 | 251,471 / 239,265 |
| 6,144 generated | 148 | 160 | 767 / 737 | 1,000,495 / 1,127,663 | 263,657 / 254,784 |
| 9,216 generated | 151 | 165 | 769 / 750 | 1,048,683 / 1,240,000 | 264,193 / 258,356 |
| 4,096 including prompts | 132 | 137 | 690 / 637 | 739,913 / 775,820 | 239,798 / 222,517 |

At the prespecified 3,072 generated-token limit, the trained checkpoint led by 3.21 points with a paired 95% interval of −3.21 to 9.64. It solved the same number as a single planning call while consuming many more tokens. The two methods each solved 39 problems that the other missed. At 9,216 tokens the retry policy obtained 165 solutions at a cost of 1.24 million generated tokens. All scores count all 280 problems and all failed attempts.

Relative to making just the direct call, retries recovered 20 answers for Base and nine for Self Harmony. The trained model benefited on five direct attempts with no valid integer and four with an incorrect integer. It used 321,445 additional generated tokens to do so. The cheaper single planning call is a better default for this workload.

## The control gap depends on the first channel

Greedy answers on the initial control panel raised an obvious concern. The final-only models had largely stopped using the analysis channel. We reran the same control questions in one matched design for Base, Self Harmony and self final-only. We also tested a [fixed midpoint](blend.py) between the two trained models. For each question we compared a natural answer with supplying the three-token opener for either the analysis or the final channel. The supplied tokens count toward the same 3,072-token response ceiling. We also ran natural generation at low effort.

The **self final-only checkpoint went from 18 to 180 of 192 GSM8K problems** when supplied with the analysis opener. On the comparison planned in advance, analysis versus final, it gained 164 solutions and lost one. The increase was 84.90 percentage points, with a paired task interval of 79.69 to 90.10. On ARC it gained 57 and lost nine, an increase of 25.00 points with an interval of 17.71 to 32.29. In the other direction, forcing the submitted model straight to its final channel cut its GSM8K score from 181 to 15.

| Model and panel, out of 192 | Medium, natural | Medium, analysis | Medium, final | Low, natural |
| --- | ---: | ---: | ---: | ---: |
| Base, GSM8K | 181 | 178 | 14 | 178 |
| Self Harmony, GSM8K | 181 | 180 | 15 | 180 |
| Self final-only, GSM8K | 18 | 180 | 17 | 21 |
| Fixed midpoint, GSM8K | 18 | 183 | 18 | 19 |
| Base, ARC | 167 | 166 | 136 | 160 |
| Self Harmony, ARC | 162 | 155 | 145 | 160 |
| Self final-only, ARC | 93 | 143 | 95 | 88 |
| Fixed midpoint, ARC | 130 | 168 | 129 | 132 |

At medium effort, Base and Self Harmony opened every unforced control response with analysis. The self final-only model opened every one with final. Giving the models more room to generate intermediate tokens also changed how much computation they used. Across the GSM8K responses, self final-only consumed 27,755 response tokens with the analysis opener and 1,102 with the final opener, including the supplied tokens. Neither condition hit the cap.

We can [account for the natural score gap](channel_accounting.py) by first comparing the two settings on each model, then comparing models with a common setting. Average the contributions over both orders of intervention. Keep the discrepancy between a natural response and a response supplied with its own opening tokens as a separate residual. The observed Self Harmony advantage breaks down as follows, in percentage points.

| Panel | Natural gap | Channel choice | Response at fixed channel | Residual |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 84.90 | 85.42 | −0.52 | 0.00 |
| ARC-Challenge | 35.94 | 15.10 | 16.15 | 4.69 |

On GSM8K the gap nearly vanished when the openers were matched. On ARC the difference remained appreciable. Regenerating the same observed header can still change the continuation. Only 87 of 192 Self Harmony GSM8K responses reproduced their original token sequence under the corresponding prefill. These measurements describe behavior under a specific elicitation protocol on two already studied panels. They cannot establish what reasoning ability a model acquired or lost.

## Does averaging the checkpoints restore natural channel choice?

We fixed one interpolation before inference. Average the merged Self Harmony and self final-only tensors in float32 and round once to BF16. Both models used the same base, training questions and update schedule. We did not search coefficients or optimize the interpolation. The midpoint stayed outside the model and prompt selection.

On the primary midpoint comparison, the standard low-effort prompt on confirmation, it scored 63. This was 2.86 points above self final-only (95% interval −2.50 to 8.21) and 26.43 below Self Harmony (−32.86 to −20.00). Natural ARC performance partially recovered. On GSM8K the midpoint still scored 18 naturally and 183 given the analysis opener.

In the [first-channel audit](../evidence/prospective/openings.json), Base and Self Harmony chose analysis in all 1,680 low-effort program responses per model across both panels and all prompts. Self final-only and the midpoint chose final in every case, including when asked to plan briefly. The midpoint also chose final in every unforced control response. A single weight average did not restore the natural behavior of the submitted checkpoint.

## A challenge from a program library

A [separate deterministic baseline](LIBRARY.md) solved 90 of the 330 original questions using only the published training programs and the training-pool answers. A larger search and a correction to the inferred input positions reached 153/330. On the remaining 177, Self Harmony retained a 7.72-point gain at medium effort. The lookup study uses stored training programs at inference. It also uncovered one verified program whose handling of the first edge in a walk was wrong on 55 stress questions.

Using additional examples from all seven families, a [separate ten-program library](COMPILED.md) solved all 280 confirmation problems. It uses a learned parser and stored solutions. A single trained checkpoint does not achieve this score.

See the [reproduction commands](REPRODUCE.md) for the original and supplementary measurements.
