# Does a clear arithmetic protocol close the gap?

We know the results on the original 150 GSM8K test items. Most of the gain
on the paired RTX run appeared on numerically correct responses with
unreadable equations. A format-only reward produced similar results to the
full verifier. This plan is fixed before running either model on the
remaining test questions. Their original public release predates these
experiments. We make no claim about pretraining overlap.

## Cases and treatments

Use the last 1,169 questions in the pinned GSM8K test file in original
order after verifying that the first 150 exactly match the published panel.
Report any exact or number-masked match to the 300 training questions,
the earlier test panel or another new item. The primary analysis retains
all questions and clusters number-masked matches. Also show a sensitivity
analysis after removing matches across sets and retaining only the first
instance of each repeated template.

Use the same two published checkpoints as in the paired study. Keep
the template, nonthinking mode, 512-token cap, temperature 0.7, top-p 1,
top-k disabled, and seeds 42, 137, 2026. Pin the order using a hash before
inference. Pair the models on the same hardware and engine. Use the standard
prepended user instruction on all questions, varying only its content.

* Original is the published `MATH_NOTE`.
* Rules appends this exact text to the original. “Use only numbers, decimal
  points, spaces, parentheses and the signs + - * / = on calculation
  lines. Use one equals sign per line. Give no headings, words, currency
  symbols, thousands separators or units on these lines. The final
  calculation must reach the answer. Give no other text.”
* Example adds to Rules a single, fixed unrelated worked example with two
  calculation lines, and explicitly marks it as formatting guidance.

No prompt includes the answer to the test question. No next attempt sees
any previous output. Apply each original scorer without normalizing the
model's response. Check exact numeric answers, exact answers with fully
verified arithmetic, connected correct proofs, answers with checked
equations that miss the reference number, and agreement with the numeric
operation multiset in calculator annotations. Report the denominator for
the last measure and keep the distinction between reference agreement
and validity. Even a connected calculation may solve a different problem.

## Primary contrast

For each matched question and seed, compute the change in the training
gain in verified exact accuracy from Original to Rules. Use all 3,507
outputs per cell. Report the signed interaction in percentage points, a
50,000-draw percentile interval over question templates and a two-sided
exact sign-flip test. One template receives one sign across models,
instructions and seeds. Report raw counts, per-seed effects and harmful
changes, especially correct verified arithmetic with the wrong answer.
The Example cell, overlap restriction, comparisons between model/prompt
packages and other endpoints are secondary. A larger score on a shared
instruction does not establish a gain in mathematical reasoning.

## Inference-time selection, secondary

For each model, instruction and question compare the first draw with
choosing a single unmodified answer among all three. Use the modal final
number, then a connected proof, then fully verified arithmetic, then the
earlier seed in the registered order. A missing or invalid number receives
zero votes. Compare with a pure majority tie-breaking by seed order and
a rule which ignores agreement and simply prefers connected proofs.
Charge every sampled token. This cannot recover an answer absent from the
draws. Separate this analysis from single-draw accuracy.
