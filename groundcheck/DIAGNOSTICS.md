# Additional checks for GroundCheck

See [the main study](WRITEUP.md) for the paired comparison and commands. Counts here refer to the same pinned checkpoints unless marked historical.

## Does text matching decide the outcome?

We checked how much the result depends on exact copying. At seed 42, requiring literal substrings as well as a strict pass gave 145 versus 221 passes. A permissive character alignment control allowed one edit in ten while preserving the sequence of digits. It gave 216 versus 276. A narrower control restored a unique matching source line after removing inline code delimiters or outer table pipes. Across all three runs that raised the counts from 504 to 525 and from 769 to 777. None of these controls changes the primary score.

Selecting passages every time reduced verdict accuracy. It also produced longer citations. Across all 1,080 requests, the trained model cited 279,369 characters with IDs versus 115,319 directly. Rendering failed on one base reply and 32 trained replies. We counted each failure. Reversing the display order within sources while preserving IDs reduced seed-42 strict passes from 223 to 186 and from 263 to 249. Assigning each ID the next passage from its own source cut the three-run totals to 253 and 353. Position matters, and the actual passage choice matters too.

For the two readers described in the main study we also sent just the claim and isolated quotations to both readers. They saw no proposed verdict, answer or model identity. Each cell below counts a strict pass **and** both readers recovering the reference, with all failures retained in the denominator. The second pair of columns limits the comparison to questions where both readers had also recovered the reference from full excerpts.

| Seed 42 | Base / 256 | Trained / 256 | Base / 237 | Trained / 237 |
|---|---:|---:|---:|---:|
| Direct | 57 | 116 | 56 | 112 |
| Inline markup restoration | 63 | 118 | 62 | 114 |
| Checklist | 58 | 113 | 58 | 110 |
| Passage IDs | 135 | 134 | 134 | 133 |
| Conditional repair | 132 | 134 | 130 | 130 |
| Reversed order | 112 | 123 | 112 | 123 |
| Rotated passage text | 16 | 9 | 16 | 9 |

We checked the live run against previously recorded reader requests. Exact matches cover every strict direct citation and all but three strict repaired sets. The direct count was 112 of 256. The repaired count is between 133 and 136, depending on how the three unrated sets would fare.

On the 76 questions where both direct answers passed strict scoring, the readers recovered the reference on 51 and 52. After repair the two systems differed by just two successes overall, with 25 gains and 23 losses. The trained model's practical advantage here is reaching that level with fewer calls and shorter responses. Readers can draw on prior knowledge, miss context or share the teacher's mistakes. These checks supply independent model judgments, with no human adjudication.

## Can a model guess the labels from writing style?

We trained logistic classifiers on just the 656 supervised examples. We fitted vocabulary, term weights and scaling on those examples alone. These controls predict the verdict and produce no citations.

| Inputs | Correct web verdicts / 360 |
|---|---:|
| Training majority label | 104 |
| Document words only | 115 |
| Claim words only | 203 |
| Word overlap and source count | 226 |
| All three feature sets | 244 |

Words and adjacent word pairs in the claim alone identified 94 of 104 unknowns. The classifier also abstained on 60 answerable items. At seed 42 the trained Nemotron model identified 99 unknowns with seven false abstentions. Style clearly offers a shortcut, although the model makes far fewer of these mistakes. On the first two controlled probes below all five simple baselines scored 120/360.

## What breaks when the evidence changes

Consider a claim about project A's default page size. The record for A gives a request timeout. Project B has the claimed page size. A's page size is unknown. Both models frequently call the claim contradicted.

We built 120 synthetic claims in four layouts covering prose, tables, two-source joins and replacement records. For each claim, we reassigned facts between entities to produce support, contradiction and insufficient evidence. The claim and the bag of words in each excerpt stay fixed. A group passes only if all three versions pass.

| Strict results at seed 42 | Base items / 360 | Trained items / 360 | Base groups / 120 | Trained groups / 120 |
|---|---:|---:|---:|---:|
| Original, explicit `unspecified` | 140 | 151 | 0 | 2 |
| Original with checklist | 172 | 148 | 0 | 2 |
| New records, unrelated property | 203 | 218 | 0 | 0 |
| New records with checklist | 205 | 212 | 1 | 0 |
| New records with passage IDs | 174 | 183 | 0 | 0 |
| New records with repair | 206 | 218 | 0 | 0 |

The initial wording was ambiguous and some table fragments were too short to qualify. The second probe uses fresh names, longer rows and an unrelated property wherever information is missing. Neither model abstained on any of the 120 unknowns at seed 42. The two models called 115 and 113 contradictions. Both still passed zero complete groups at seed 137, even scoring verdicts alone. The extra checklist asked the models to check the entity, property, time and units and to copy complete lines. On web questions it moved strict passes from 170 to 177 and from 259 to 257. It did little to resolve the omission error.

### Earlier measurements and regressions

The historical comparison used a single base run against three final runs. The final three-run strict mean was 71.48% with thinking off and 59.72% with thinking on. The matched job above reran both sides at the same three seeds. Here are the historical seed-42 results, including every checkpoint with recorded scores.

| Checkpoint | Strict off | Invalid off | Strict on | Truncated on / 360 | General / 150 |
|---|---:|---:|---:|---:|---:|
| Base | 46.11% | 41.11% | 58.06% | 81 | 120 |
| SFT 75 | 70.83% | 15.00% | 61.39% | 65 | 110 |
| GRPO 30 | 70.56% | 13.89% | 60.00% | 78 | 107 |
| GRPO 60 | 70.56% | 13.89% | 63.33% | 62 | 110 |
| GRPO 90 | 71.67% | 12.50% | 58.89% | 71 | 107 |
| Alternative 30 | 70.83% | 12.78% | 58.33% | 77 | 103 |
| Alternative 60 | 70.28% | 11.39% | 60.28% | 71 | 108 |

SFT accounted for most of the observed change. GRPO 90 gained 14 strict passes and lost 11 against SFT at seed 42. The alternative changed the penalty, learning rate and schedule together. These comparisons cannot isolate the penalty's effect. The historical archive contains 2,160 replies for Base, SFT 75 and GRPO 90 in both modes. We regraded all six sets. On the 332 full-reader agreements the direct comparison was 162 to 243 passes. The quote-only check on 256 historical items gave 58, 114 and 113 successes respectively.

Thinking on uses a 4,096-token cap. On the out-of-domain split it lowered the final model's score relative to Base from 59.58% to 57.08%. With thinking off the trained model passed just five of 16 multi-document synthesis items and eight of 24 items tagged for newer evidence replacing older information. Across both splits 29 of the 31 latter items require citing only one source. They provide limited evidence of temporal reasoning.

General sanity combines 50 ARC-Challenge items, 50 GSM8K problems and 50 programmatic instruction checks. The original ARC scorer rejects bare letters. Accepting unambiguous bare letters for a separate sensitivity check adds 11 correct base answers and 21 trained answers, changing the combined scores to 131 and 128. The original fall from 120 to 107 remains a real loss of formatting compliance.

## Two alternatives to asking for passage IDs

All repairs require an observable citation failure on the first reply. They retain the verdict. Lexical ranks client passages by cosine of case-folded alphanumeric term counts. Routed checks that single passage against the claim with two [NLI classifiers](releases/nli_refs.json). If both give at least 0.50 probability to the proposed verdict, copy the local passage. Otherwise ask the original solver for IDs. The NLI models never see the answer key. Their computation has a cost.

| Policy on 1,080 web replies | Strict | Extra solver calls | Generated tokens | Encoder comparisons | Both readers and strict / 768 |
|---|---:|---:|---:|---:|---:|
| Base lexical | 709 | 0 | 178,646 | 0 | 345 |
| Trained lexical | 827 | 0 | 133,553 | 0 | 393 |
| Base conditional IDs | 769 | 458 | 240,853 | 0 | 395 |
| Trained conditional IDs | 844 | 145 | 148,657 | 0 | 401 |
| Base routed | 766 | 295 | 220,834 | 916 | 395 |
| Trained routed | 848 | 96 | 144,147 | 290 | 405 |

For trained, the correct verdict with both quote readers correct went from 462 under conditional IDs to 445 under lexical repair. Lexical gained ten and lost 27. Resampling all 21 primary hosts together gave a 95% range of −3.85 to −0.17 points. The exact two-sided host sign test gave p = 0.082. These summaries differ in sensitivity to unequal cluster sizes. Treat the loss as a warning. We explored thresholds of 0.34, 0.50, 0.70, 0.90 and 0.99 on the same data. Trained extra requests ranged from 96 to 127, with 845 to 848 strict passes. See [reader_audit.py](scripts/reader_audit.py) for all counts and [the follow-up](releases/STUDY.md) for the fixed 0.50 check.

The [line expansion rule](whole_line.py) has a different use. It adds context around already valid quotes. Earlier [inline markup restoration](scripts/restore_lines.py) tried to fix inaccurate copying. Adding local context is also familiar from [sentence windows](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/node_parser/text/sentence_window.py). Our intervention operates on an existing citation after generation. To audit one web file from the main reproduction, use

```bash
python3 -m groundcheck.whole_line --items /tmp/groundcheck_snapshot/data/eval_ood_hosts.jsonl \
  /tmp/groundcheck_snapshot/data/eval_fresh_live.jsonl --predictions /tmp/trained_s42.jsonl
```

## Changed instructions

We used [contrast sets](https://aclanthology.org/2020.findings-emnlp.117/) as a diagnostic. Each of six generators produced 12 pairs for each of three seeds. Tasks involved routing, invoices, shelving, job priority, sequences and lookup. Each sibling changes one fact while keeping the options fixed. Every ordered pair of distinct answer labels occurs once per task and seed. Half the pairs require JSON with an answer key, half a bare letter. Both checkpoints received identical prompt tokens, with thinking off and a 1,600-token cap. The RTX PRO 6000 used the same software versions as the release study.

Both models followed the format on all 432 questions. Correct individual answers went from 159 to 172. Both siblings were correct on 26 and 22 of 216 pairs. The JSON subset went from 18 to 15 and letters from eight to seven. Base repeated the same answer 150 times and trained repeated it 152 times. Four gains against eight losses gave −1.85 percentage points (95% interval −4.63 to 0.93, resampling pairs within task and seed 50,000 times). Exact p = 0.388. Across five planned tests, treating three incomplete comparisons as p = 1, the Holm-adjusted p was 1. This low-scoring probe cannot tell us how general knowledge changed. [Replay the decisions](scripts/instruction_pairs.py) without GPU inference.
