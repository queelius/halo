# What can stored training programs solve without a model?

A simple library answered **90 of the 330 original questions** correctly. It abstained on the rest. All it could do was select an existing training program, substitute new integers, and run the program. This result challenges a broad interpretation of the benchmark. Much of the task family structure remains usable even when questions and answers are new.

The competition score uses only model inference and the checker. This diagnostic has access to the published training solutions at inference time, including teacher programs. Its costs include training-pool validation and, when eligible, one program execution per question. It is a separate baseline.

## Learning a rule from the training pool

1. Read the 69 verified self solutions and 189 verified teacher solutions in the public release. Verify their original answers. Split user text into words, decimal numerals and punctuation. Mask only the decimal numerals when checking for identical wording.
2. Consider three transformations of each Python syntax tree. The first changes the largest numeral. The second additionally changes numeric lists, tuples, sets and dictionaries whose flattened values are a contiguous sequence in the prompt. The third allows other unambiguous scalar changes as well. When a sequence occurs more than once, all its occurrences must agree on a single replacement. The rules use neither problem-family labels nor evaluation answers.
3. For each program and transformation, run the adapted program on every other same-template question in the full 350-problem training pool. This includes unsolved candidate questions. Keep a pair only when it succeeds on all of them and has at least two such checks. This leaves [18 pairs](../evidence/library/fit.json).
4. On a new question, consider only retained pairs with matching masked wording. Use the source with the fewest differing numeric fields. Break ties by self solutions first, file order, then transformation order. Run that one program. If there is no eligible program or it emits no integer, abstain. Every emitted integer counts as the answer.

We designed this diagnostic after observing the original model scores and studying prompt overlap. The original and first A100 comparisons are exploratory. A second implementation reproduced the retained pairs and the resulting decisions. The fit was fixed before evaluating the larger sample below and before the separate confirmation panel.

## Coverage

| Source material | Original 330 questions | First 280 fresh questions |
| --- | ---: | ---: |
| Self only | 33 | 25 |
| Teacher only | 90 | 86 |
| Combined | 90 | 86 |

Every attempt from the combined library was correct on these panels. Abstentions count as failures in this table. The two libraries have different sizes and family compositions. Their difference cannot be interpreted as a comparison of teacher and self supervision.

The successes were concentrated. The combined library solved every original modular and subtraction-game question and ten twisted walks. It abstained on the other 240 questions. On these 240, Self Harmony still beat Base 201 to 109 over 720 draws, a gain of 12.78 points with a paired 95% task interval of 9.58 to 15.97.

## Retrospective fallback policies

For each archived model response we first try the combined library. If it abstains, use the corresponding model response without looking at its correctness. The library gives a deterministic answer on each covered question. On the original panel that same answer counts in all three seed slots. The uncertainty calculations resample whole questions.

| Protocol | Library returns an integer | Model calls | Base fallback | Self Harmony fallback |
| --- | ---: | ---: | ---: | ---: |
| Original H200, medium effort | 90/330 | 720 | 379/990 | 471/990 |
| First A100 panel, low effort | 86/280 | 194 | 173/280 | 166/280 |

On the first A100 panel, the base fallback used 299,277 generated tokens and the trained fallback 346,647, counting all the calls made, including failures. These are counterfactual replays. They omit the cost of re-reading the prompt for a model fallback, the library validation and the execution time. They give no wall-clock speed claim.

## Stressing the templates

We excluded all 1,246 distinct same-family positive-horizon answer functions in the original, first fresh and confirmation questions. In the three families where the combined library had answered, we then drew 4,096 modular questions, 4,096 walks and one question from each remaining game function. An independent oracle and the generator agreed on every new target. No new program was added to the library.

| Family | Questions | Answered correctly | Wrong integer | Abstained |
| --- | ---: | ---: | ---: | ---: |
| Modular systems | 4,096 | 4,096 | 0 | 0 |
| Three-move games | 126 | 126 | 0 | 0 |
| Twisted walks | 4,096 | 989 | 0 | 3,107 |

This is a targeted check within the original generators. Even the game sweep tests just one input and horizon per remaining function. The result supports reliable literal substitution on these specific templates. It gives no guarantee for other phrasings, new families, arbitrary Python code or future samples.

## Which numbers belong to the input?

The literal library leaves most problems unanswered. On the remaining templates we tried a broader rule. It can match a list of integers anywhere inside the question, match scalar literals by syntax and value, or infer entries of a numeric container from examples. The last method compares containers of the same shape across training solutions. It searches for short integer polynomials with up to three terms and total degree at most two. It uses no family labels.

The search considered 147 source programs. It retained [57 bindings](../evidence/library/extension.json) after checking that the program stayed unchanged on its source and produced the right integer on every training question with the same masked wording. Each retained binding had at least three distinct training prompts. The 18 original rules still have priority. We choose a single additional program by number of differing input fields, then self before teacher and original file order.

This first extension returned 153 integers on the original panel and 158 on the first fresh panel. It got 152 and 153 right. Every error involved a walk. Before the larger run we marked questions where a number that had always been constant within the entire training template changed. The mark is independent of the target answer.

On 8,192 walks the rule answered all 7,500 unmarked questions correctly. Among 692 marked questions it got 60 correct. The 60 successes all came from the original library. The 632 failures all came from the extension. In a literal container the inferred binding had kept unvarying fields fixed, even where their neighboring fields mapped directly to the input.

We then allowed a whole-container alignment. At least two already-mapped integer positions must imply the same offset, the full container must equal the corresponding prompt numerals on the source, and every newly mapped field must be constant in the training template. Thus this change cannot alter any training instance. The paired replay keeps the same program and execution budget. We preserved the earlier outcome alongside each revised one.

| Stress questions | Returned integers | Right before alignment | Right after alignment |
| --- | ---: | ---: | ---: |
| All 48 unused tiling functions | 16 | 16 | 16 |
| 4,096 polynomial sums | 2,072 | 2,072 | 2,072 |
| 8,192 walks used to diagnose the issue | 8,192 | 7,560 | 8,162 |
| Next 4,096 distinct walk functions | 4,096 | 3,792 | 4,071 |

The last row tests the change after fixing the rule. We held out these functions from all previous comparisons. We chose walks after seeing failures on that family. All 55 remaining errors across both walk panels came from one training program. The larger walk run includes the earlier 4,096 walk functions, so the stress totals overlap.

### How a verified program fails

The remaining failures all used the 28th verified self program (zero-based index 27). A walk restriction applies to consecutive pairs of edges. This program initializes its transition matrix with a fictitious edge from vertex 0 to vertex 0. A forbidden triple starting with two zeroes can therefore exclude a legal first edge. For example, with a single self-loop of weight 3 and the triple (0, 0, 0) forbidden, the length-one walk has weight 3. The spurious predecessor would give 0.

A [separate recurrence](walk_diagnostic.py) imposing that single extra restriction reproduced the program’s exact output on all 12 matching training questions and all 394 stress questions where it was selected. No training question had this trigger. In the stress run all 55 affected cases were wrong and the other 339 were right. This diagnosis came after inspecting the failures. We kept the original program in the library. The source answer is correct on its own instance. Verification on that one answer cannot certify the general algorithm.

### What remains for the model?

After alignment the training library returned 153 correct answers on 330 original questions and 158 on the first 280 fresh questions. It abstained on the others. Neither panel is blind for this improvement. A single model call on each abstention gives the following retrospective totals. The generated tokens include unsuccessful calls.

| Setting | Remaining model calls | Base total | Self Harmony total | Base generated tokens | Self Harmony generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| H200 medium, three draws | 531 | 551/990 | 592/990 | 1,463,741 | 1,429,396 |
| First A100 low, one draw | 122 | 212/280 | 202/280 | 177,243 | 218,120 |

On the 177 original questions that still needed a model, Self Harmony got 133/531 against 92/531. The 7.72-point gain has a paired 95% task interval of 3.95 to 11.68. On the first fresh panel at low effort, Self Harmony got 44/122 against 54/122. The intervention changes the task mix and requires the full training programs and an execution sandbox at inference. It supplies no evidence of checkpoint-only accuracy at these combined scores.

### Confirmation on unused answer functions

We fixed the corrected binding rule before scoring the second 280-question panel. The basic library returned 90 integers and got all 90 right. The wider rule returned 154. It got 149 right before the change and 154 after it. A low-effort standard call on each remaining question gave the following totals.

| Training-only library | Model calls | With Base | With Self Harmony | Base generated tokens | Self Harmony generated tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Basic | 190 | 167/280 | 180/280 | 279,027 | 346,751 |
| With corrected alignment | 126 | 194/280 | 210/280 | 184,410 | 234,115 |

After alignment each fallback also used 39,728 prompt tokens. On those 126 questions the submitted model solved 56 and Base 40, a difference of 12.70 points (paired task 95% interval 3.97 to 21.43). The intervention uses a particular subset with fewer templates the training library can handle. A separate [ten-program system](COMPILED.md) also uses labels and generated solutions from a further development panel covering all seven families.

See the [reproduction commands](REPRODUCE.md) and the [score files](../evidence/library/).
