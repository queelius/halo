# Which release did the quotation describe?

A correct number can describe the wrong version. Consider the `fft` parameter of `statsmodels.tsa.stattools.acf`. In one version the signature said `None`. A second signature gave it a different default. What should a reader conclude if the only matching line is in a file marked `archived`?

We ran this secondary test of [GroundCheck](../WRITEUP.md) to separate reading the document from guessing a default. The answer depends on the documents supplied. Runtime behavior can differ from the declaration. We designated one build active in a fictional setting. Either release could be active.

## Design

We extracted changed single-line Python literals from [22 pinned source distributions](release_pins.json) across 11 projects. A second pass checked the argument and value against tokens in the original sources. We used 188 distinct functions in 87 modules. Neither pass installs, imports or runs the downloaded code. No claim shared a five-word sequence with a training claim in the 656 supervised solver conversations. No generated document shared a ten-word sequence with those training documents. This check cannot exclude prior exposure to the software.

For each function, we kept the claim fixed. We presented the conflicting releases in the same order, then swapped the words `active` and `archived`. The correct verdict had to switch from supported to contradicted or vice versa. For the third context, we replaced the active declaration with an unrelated fact. The right response was to abstain. We repeated the three contexts with an unrelated declaration in place of the competing archived value. That gave six contexts per function. The text comes from three templates. Each function uses just one. We never sent the labels or reference spans to the inference service.

We fixed the prompt file, models, decision rule, outcomes and cluster analysis before running the two models. The original internal plan had SHA-256 `a6f289914971e4b2795738d472643fdf8b91105ba61dadaa6fe6be4d59a30bfa`. The questions had SHA-256 `e9dcbd00bc125d1e4eb25b124227e610eac5b84161606883883abd96804a5b00`. The shortcut check came after reading the templates. The line expansion rule came after inspecting failures.

We used the same pinned BF16 models as on the web task. One RTX PRO 6000 ran vLLM 0.32.0 with PyTorch 2.13.0 and Transformers 5.19.0. Both models saw matching input tokens. We used greedy decoding at seed 42 with thinking disabled, a 4,096-token context, 1,024 output tokens, 16 simultaneous requests, prefix caching and float32 Mamba state. We ran the direct and passage-ID prompts on every item for both models. Eight of the 4,512 generations hit the limit. All stayed in the analysis.

A **complete** answer needs a correct verdict, valid quotations of 20 to 320 characters and the entire active declaration through the literal in at least one quotation. Whitespace can vary. If the fact is missing, the reply must abstain with no citations or conflict detail. The original **strict** metric checks anchors and conflict text under its own length rules. Either metric can pass when the other fails. Thirty-two base ID replies proposed the right label but supplied an empty answer. They failed both metrics.

## Primary question

Could two small entailment models decide when to accept a local match and skip a second generative call? We compared the 0.50 threshold with always asking for passage IDs after a locally detectable citation error. Both policies preserve the initial verdict.

On the trained checkpoint's 376 answerable cases with a competing archive, **only one reply triggered the fallback**. Both policies got the same 330 cases complete. Routing used two encoder comparisons and saved one request of 80 generated tokens (52,472 down to 52,392). The change in request rate was −0.27 percentage point, with a 95% project interval of −0.63 to 0.00. The exact two-sided project sign test gave p = 1. A single trigger gives very little information about the safety of skipping a call. We found no useful test of equivalence here.

## What training changed

| Direct answer with competing archive | Base | Trained |
|---|---:|---:|
| Complete on supported claims / 188 | 127 | 154 |
| Complete on contradictions / 188 | 182 | 175 |
| Correct abstention / 188 | 10 | 80 |
| Both answerable versions complete / 188 | 124 | 147 |
| All three versions complete / 188 | 7 | 68 |

The model gained 61 complete triples and lost none, a change of 32.45 points (95% project interval 25.31 to 38.19). It still missed 120 triples. Correct abstentions accounted for 70 of the 90 additional complete answers. When the active fact was missing, it still called 107 of 188 cases contradictions.

On the 376 answerable cases, the trained model gained 32 and lost 12. Among gains, 27 fixed the verdict while both replies quoted the decisive clause. Three fixed the quotation alone, and two fixed both. Ten losses dropped the full clause despite a correct verdict. The other two lost the verdict. The net gain of 5.32 points has a project interval of −0.51 to 10.37 and exact p = 0.203. Holding projects fixed and resampling modules gave 1.90 to 8.33. These intervals answer different questions.

Removing the competing archived fact changed the story. Complete answers on the two answerable versions fell from 358 to 336 with training. A short quotation often named the function, argument and value but omitted the release status. In 26 trained control contradictions, the original strict check accepted such evidence. Across all three versions, adding the competing fact cost the trained model 92 complete answers (16.31 points) and Base 151 (26.77 points).

Each interval uses 50,000 paired resamples of whole projects. The second calculation keeps all 11 projects fixed and resamples modules within each. Sign tests flip each whole cluster. The secondary comparisons are descriptive. The projects and wording were chosen deliberately. No interval covers training randomness or arbitrary documentation.

## Full comparison

Each cell gives the base count first and the trained count second. Strict and generated tokens cover 564 requests per side, counting extra generation in the token total. Complete restricts to 376 answerable cases. Triples require all three answers. ID only supplies one independent answer. Every other alternative changes evidence only after the initial citation check fails. Local chooses the closest passage by word-count cosine. Selector asks for IDs. Routed uses two local encoders to choose between these options.

| Competing archive | Strict | Complete | Triples / 188 | Extra requests | Generated tokens |
|---|---:|---:|---:|---:|---:|
| Direct | 322 → 422 | 309 → 329 | 7 → 68 | 0 → 0 | 107,027 → 77,606 |
| ID only | 303 → 385 | 299 → 322 | 5 → 55 | 0 → 0 | 76,002 → 57,474 |
| Local | 322 → 423 | 309 → 330 | 7 → 68 | 0 → 0 | 107,027 → 77,606 |
| Selector | 322 → 423 | 309 → 330 | 7 → 68 | 37 → 22 | 113,525 → 80,311 |
| Routed | 322 → 423 | 309 → 330 | 7 → 68 | 18 → 9 | 110,592 → 78,829 |

| Unrelated archive | Strict | Complete | Triples / 188 | Extra requests | Generated tokens |
|---|---:|---:|---:|---:|---:|
| Direct | 473 → 531 | 358 → 336 | 102 → 132 | 0 → 0 | 85,857 → 60,701 |
| ID only | 422 → 523 | 359 → 358 | 62 → 151 | 0 → 0 | 59,239 → 44,596 |
| Local | 474 → 531 | 360 → 336 | 104 → 132 | 0 → 0 | 85,857 → 60,701 |
| Selector | 474 → 531 | 360 → 336 | 104 → 132 | 10 → 0 | 87,247 → 60,701 |
| Routed | 474 → 531 | 360 → 336 | 104 → 132 | 3 → 0 | 86,249 → 60,701 |

Routing also used 74 and 44 encoder comparisons with a competing archive, and 20 and zero with the unrelated archive. Requests here are replay counts. We measured no end-to-end speedup.

## Simpler alternatives

We wrote a [parser](shortcut.py) that knows the three claim forms and the wording of the declarations. It read only displayed text, found the matching function and argument in the active build, and compared the literal. With these templates it solved all 1,128 cases. The test isolates sensitivity to changing evidence. It cannot establish general software understanding.

Without filtering, the closest passage came from the archived build on 99 of 188 contradictions and two of 188 supports. Keeping only passages containing the word `active` raised contradiction hits from 84 to 180. There were too few bad quotations under the original prompt check for this to matter much in the fallback.

Finally, [expand](../whole_line.py) takes a valid quotation and finds the single line containing it in the cited document. If the line fits in 320 characters, the client copies the whole line. It keeps the original verdict, answer, document ID and conflict detail. It skips ambiguous matches. On competing cases this raised complete counts from 319 to 322 for Base and 409 to 422 for trained. On the unrelated control it raised them from 470 to 474 and 501 to 531. No strict pass changed in either setting. These are retrospective results on the same cases that suggested the rule.

## Reproduce

From the fork root, inspect the [archived decisions](../artifacts/release_checks.json.gz) and recompute project, wording, call and token breakdowns on CPU with NumPy.

```bash
python3 -m groundcheck.releases.replay > /tmp/release-scores.json
```

To regenerate from scratch, use a fresh directory, the web snapshot and a machine with space for both model revisions. The first group downloads pinned source archives. The second runs GPU inference. The GPU runner sees the prompts without the answer key. The last group grades predictions against the references.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
d=/tmp/groundcheck_snapshot
python3 -m groundcheck.scripts.snapshot --output "$d"
work=$(mktemp -d)
cd "$work"
python3 -m groundcheck.releases.source_defaults
python3 -m groundcheck.releases.release_panel . --data "$d/data"
python3 -m groundcheck.releases.source_recheck
python3 -m groundcheck.releases.shortcut .

python3 -m groundcheck.releases.nli_predict --expected 5f71ac1790182faa63d0313eaeba9d07e5ec4a985d1e39ffeec337882171eee3
python3 -m groundcheck.releases.release_run --download

python3 -m groundcheck.releases.release_stats .
python3 -m groundcheck.releases.shortcut . --responses
for side in base trained
do
  python3 -m groundcheck.whole_line --items answers.jsonl --roles metadata.jsonl \
    --predictions "results/${side}_direct.jsonl"
done
```

The [diagnostic tables](../artifacts/diagnostic_tables.json.gz) also record the expansion counts, source overlap check and summary statistics. The archived decisions omit raw answers. The GPU study can produce different answers with another serving build or request schedule.
