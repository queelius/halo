# GroundCheck improves quotations on technical documentation

Team lead: @queelius

White Circle Halo, `ft-nemotron`. Best-use tracks for Firecrawl and Nebius.

A developer asks whether a library requires a particular setting. The answer cites a line of documentation. Can the developer find that line, and does it settle the question?

GroundCheck tests both the verdict and the evidence. We trained NVIDIA Nemotron 3.5 Lightning with Halo on examples from technical documentation. **Strict accuracy rose from 46.67% to 71.20%** on 360 questions from hosts absent from our training corpus. Most gains came on questions where both models already had the right verdict.

We also tried a simpler way to get a usable quotation. When the first citation failed a local check, we asked the same model to select passage numbers and had the client copy the text. With this fallback even the base model reached 71.20%. The trained model reached 78.15% and needed far fewer extra calls. Both models often mistook a missing property for a contradiction.

## What counts as a pass

Each request gives the model a claim and one or two excerpts. A supported or contradicted claim requires the correct verdict and one to three matching citations. The citations must cover the required sources and contain the designated words or values. A contradiction must also give the conflicting value when the reference supplies one. An unverifiable claim requires an empty evidence list and no conflict detail.

The frozen [verifier](verifier.py) collapses whitespace. It accepts 20–360 characters even though the prompt asks for 20–320. Its `fabricated_quote` field flags bad source IDs, out-of-bounds lengths and text absent from the cited source. We call this the **invalid citation flag**. An empty list on a supported claim can fail strict scoring without triggering that flag. A passing quotation can still omit critical context or accompany a misleading explanation. The verifier checks strings and structure. It cannot decide entailment.

## Paired evaluation on the web snapshot

We ran both pinned models in one job on one H200, with thinking off, greedy decoding and a 1,024-token cap. The three runs measure execution variability on the same questions. Each training recipe has one training seed. Ten problem IDs recur across splits, so we join on split and ID together.

| Direct answers | Base | Trained |
|---|---:|---:|
| Strict passes at seeds 42, 137, 2026 | 170, 167, 167 | 259, 255, 255 |
| Strict passes across repetitions | 504/1,080 | 769/1,080 |
| Out-of-domain hosts | 369/720 | 515/720 |
| Fresh split | 135/360 | 254/360 |
| Verdict accuracy | 86.94% | 90.19% |
| Invalid citation flag | 41.02% | 12.96% |
| Mean completion tokens | 165.4 | 123.7 |
| Truncated replies | 2 | 1 |

The difference was **+24.54 percentage points**. Seventeen primary hosts improved, two declined and two tied. Weighting each host equally gave +22.72 points. Resampling hosts within each split 25,000 times, keeping all repetitions together, gave a central 95% range of +18.72 to +29.37 points. Dropping any one host left +22.32 to +25.67. Restricting to the 271 questions with a single excerpt gave +25.22. These are sensitivity checks on 21 purposively selected hosts. The ranges cannot describe training variability or the wider web.

The higher overall verdict score hides a loss on contradictions. The trained model made 51 more correct abstentions and three more correct support decisions, but missed 19 more contradictions. Across the two repaired policies, 51 of the 75 extra strict passes came from abstentions.

| Reference label across three runs | Correct verdicts, Base → trained | Direct strict passes | Repaired strict passes |
|---|---:|---:|---:|
| Supported, 366 replies | 339 → 342 | 114 → 253 | 268 → 291 |
| Contradicted, 402 replies | 354 → 335 | 144 → 219 | 255 → 256 |
| Unverifiable, 312 replies | 246 → 297 | 246 → 297 | 246 → 297 |

At seed 42, both verdicts were correct on 297 questions. Within that subset the trained model gained 76 strict passes and lost eight. Across all 360 questions, 131 base replies and 29 trained replies quoted text absent from the cited source, compared with 145 and 45 invalid citation flags.

We checked how much the result depends on exact copying. At the same seed, requiring literal substrings as well as a strict pass gave 145 versus 221 passes. A permissive character alignment control allowed one edit in ten while preserving the sequence of digits. It gave 216 versus 276. A narrower control restored a unique matching source line after removing inline code delimiters or outer table pipes. Across all three runs that raised the counts from 504 to 525 and from 769 to 777. None of these controls changes the primary score.

## A stronger baseline for a real application

We divided each excerpt into consecutive passages of up to 320 characters. The model sees numbered passages and supplies IDs. A renderer retrieves the exact text. A separate feasibility check used the answer key to test the segmentation. All 256 questions requiring evidence admitted a passing selection of one or two passages. The generator, renderer and fallback see no answer key.

| Policy across three runs | Strict passes | Correct verdicts | Second calls | Mean output tokens |
|---|---:|---:|---:|---:|
| Base, direct | 504 | 939 | 0 | 165.4 |
| Base, passage IDs | 682 | 874 | 0 | 122.2 |
| Base, conditional repair | 769 | 939 | 458 | 223.0 |
| Trained, direct | 769 | 974 | 0 | 123.7 |
| Trained, passage IDs | 797 | 965 | 0 | 91.1 |
| Trained, conditional repair | 844 | 974 | 145 | 137.6 |

Selecting passages every time reduced verdict accuracy. It also produced longer citations. Across all 1,080 requests, the trained model cited 279,369 characters with IDs versus 115,319 directly. Rendering failed on one base reply and 32 trained replies. We counted each failure. Reversing the display order within sources while preserving IDs reduced seed-42 strict passes from 223 to 186 and from 263 to 249. Assigning each ID the next passage from its own source cut the three-run totals to 253 and 353. Position matters, and the actual passage choice matters too.

We designed the [conditional repair](cascade.py) after seeing the base model's passage scores. An answer with a parsed supported or contradicted verdict and an evidence list triggers a second call only if the list violates the prompt's count, source, length or substring rules. If the second verdict agrees and its passages pass those checks, the client replaces the evidence. The first verdict, explanation and conflict detail stay fixed. This replaced evidence in 422 base replies and 108 trained replies. Invalid citation flags then numbered 32 and 34.

These replay results combine separate direct and passage batches on previously inspected questions. They give a token and call budget. They do not measure production latency. Across the two repaired systems, the trained model gained 6.94 points in strict accuracy with a host-resampling range of +3.58 to +10.63. For the trained model alone, always using IDs gave a change of +2.59 points with a range of −1.58 to +6.82. Conditional repair gave +6.94 with a range of +4.34 to +10.68.

### A separate live check

We repeated the trained model's seed-42 run on a Hugging Face H200 in the same image, issuing the second request only when triggered. Strict passes rose from 256 to 282 out of 360. The policy made 47 extra calls, replaced 34 evidence lists, gained 26 passes and lost none. Invalid citation flags dropped from 46 to 12. All 324 correct verdicts stayed correct. Output tokens rose from 43,911 to 48,812. This tests execution on a second platform using the same questions.

## Could another reader reach the same conclusion?

We sent the claim and full excerpts to two other model families on Nebius, GPT-OSS 120B and DeepSeek V4.1 Flash. They saw no reference verdict, model output or split label. On 332 of 360 questions both agreed with the reference. On 12 only one agreed. On 14 both chose the same different answer. Two cases had an invalid or missing reading. For example, an optional field in a type declaration casts doubt on a reference that treats a claim of mandatory use as unverifiable. We kept every original label.

We then sent just the claim and isolated quotations to both readers. They saw no proposed verdict, answer or model identity. Each cell below counts a strict pass **and** both readers recovering the reference, with all failures retained in the denominator. The second pair of columns limits the comparison to questions where both readers had also recovered the reference from full excerpts.

| Seed 42 | Base / 256 | Trained / 256 | Base / 237 | Trained / 237 |
|---|---:|---:|---:|---:|
| Direct | 57 | 116 | 56 | 112 |
| Source-line restoration | 63 | 118 | 62 | 114 |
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

## How we trained the model

Firecrawl collected 140 public technical pages on December 10, 2026. The host split assigns 29 hosts to training, 13 to the 240-question out-of-domain split and eight to the 120-question fresh split. Collection date does not establish publication date or pretraining novelty. Checking the released training conversations found no exact normalized matches for any of the 360 test claims or 449 excerpts. The maximum Jaccard similarity was 0.25 for claim trigrams and 0.0028 for eight-token excerpt sequences against training messages. Shared templates and teacher style remain possible shortcuts.

Nebius served `nvidia/Nemotron-3-Ultra-550b-a55b` with thinking disabled to generate claims, reference labels and demonstrations. The supervised dataset contains 656 domain examples and 164 UltraChat conversations. There are 271 examples with empty evidence. All 385 quoted demonstrations matched after whitespace normalization, while 288 matched literally throughout. Five exceeded the prompt's range while satisfying the verifier.

We ran Halo 1.3.0 on one H200 with grouped expert LoRA, attention and Mamba adapters. Supervised fine-tuning used rank 32, scale parameter 64, a learning rate of 0.00005 and 75 updates. We sampled eight completions on each of 458 training prompts. The verifier awarded 1 for a strict pass, 0.4 for a correct verdict and valid citations missing another check, 0.15 for the verdict alone, 0 for an ordinary miss and −0.25 for an invalid citation. Removing constant-reward groups left 169 for offline GRPO. The second stage used a learning rate of 0.00001, KL coefficient 0.04 and 90 updates. Halo merged the adapters on save.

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

## Reproduction

Use the fork root on one H200 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. The evaluator downloads public data and weights without credentials. These are the pins for the primary measurement.

| Resource | Revision |
|---|---|
| [Halo](https://github.com/whitecircle/halo) | `d18283633f241412d888c2d9a3c3858698be38bd` |
| [NVIDIA base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` |
| [Merged checkpoint](https://huggingface.co/queelius/nemotron-3.5-lightning-groundcheck-grpo) | `14f46f0a8876c585ef3a8105bb16948d97407108` |
| [GroundCheck data](https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026) | `564e7a7679d41eb1f6575d385751043350fd167c` |

```bash
base=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
trained=queelius/nemotron-3.5-lightning-groundcheck-grpo
python3 -m groundcheck.eval --model "$base" --split all --mode nothink \
  --seeds 42,137,2026 --output /tmp/base.json --save-predictions /tmp/base.jsonl
python3 -m groundcheck.eval --model "$trained" --split all --mode nothink \
  --seeds 42,137,2026 --output /tmp/trained.json --save-predictions /tmp/trained.jsonl
```

Read `seed_mean` and the counts in `per_seed`. For the thinking control use `--mode both`. The three web passes took 166 and 141 seconds respectively after loading. Our earlier cold smoke test took 6.13 minutes for just the fresh split at seed 42 and scored 70.00%. We did not time a full cold run. The upstream checkout lacks this package. The submission command downloads five files from a pinned fork archive there and checks their combined digest before running Base. The submitted tree uses the same evaluator locally for the trained checkpoint.

To try passage selection and replay the frozen policy at seed 42, run the following after the direct pass. Repeat for Base with its ID and prediction file. Add `--reverse` for the order check. The live version of `groundcheck.cascade` accepts `--api-base` for a running vLLM server instead of `--replay`.

```bash
python3 -m groundcheck.reference_eval --model "$trained" --seeds 42 137 2026 \
  --output /tmp/passages.json --save-predictions /tmp/passages.jsonl
python3 -m groundcheck.cascade --replay /tmp/trained_s42.jsonl /tmp/passages_s42.jsonl \
  --output /tmp/repair.jsonl
python3 -m groundcheck.evidence_swap --dataset /tmp/swap.jsonl
python3 -m groundcheck.evidence_missing --dataset /tmp/missing.jsonl
```

For each synthetic probe, pass its path to `groundcheck.eval --dataset` with the model and decoding settings above. The [checklist](recheck.py) uses the same vLLM server. All policies send only the claim, excerpts and instructions. Labeled scoring runs after generation.

### Check the evidence without a GPU

The audit uses Python 3.12 and the standard library. The first command fetches and verifies six public files and the original prediction archive. Repeating it with a complete local snapshot makes no network calls.

```bash
d=/tmp/groundcheck_snapshot
a=groundcheck/artifacts
python3 -m groundcheck.scripts.snapshot --output "$d" --archive
python3 -m groundcheck.scripts.matched --data "$d/data" --outcomes "$a/matched_outcomes.json"
python3 -m groundcheck.scripts.matched --data "$d/data" --study followup --outcomes "$a/followup_outcomes.json"
python3 -m groundcheck.scripts.matched --data "$d/data" --study references --outcomes "$a/references_outcomes.json"
python3 -m groundcheck.scripts.matched --data "$d/data" --study cascade --outcomes "$a/cascade_outcomes.json"
python3 -m groundcheck.scripts.policy_stability --data "$d/data"
python3 -m groundcheck.scripts.panel_summary --dataset "$d" --votes "$a/panel_votes.json"
python3 -m groundcheck.scripts.selector_panel --data "$d/data"
python3 -m groundcheck.scripts.live_check --data "$d/data" --outcomes "$a/live_outcomes.json"
python3 -m groundcheck.scripts.arc_format --benchmark "$d/data/general_sanity_150.jsonl" --archive "$a/arc_choices.json"
python3 -m groundcheck.scripts.overlap --data "$d/data"
python3 -m groundcheck.scripts.reference_coverage --data "$d/data"
```

The [review](artifacts/review.json) records model and source hashes, server flags, timing and aggregate comparisons. The new outcome tables store pass flags, token counts and citation lengths in question order, plus anonymous reader decisions in separate files. They support recomputing paired statistics without distributing more text. Regrading new answers requires running inference. The historical [prediction archive](https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026/resolve/564e7a7679d41eb1f6575d385751043350fd167c/results/trajectories.tar.gz) contains model replies. It contains no coding-agent logs.

The separate [lexical control](scripts/text_controls.py) used scikit-learn 1.7.2. From the same working directory with that package available, run

```bash
python3 -m groundcheck.scripts.text_controls --data "$d/data"
```

### Train again or refresh the pages

In `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, run the original recipes in order. The configs point to the `sft_arm1` and `grpo_arm2_groundcheck` Hub configurations. For the frozen data, the corresponding verified files are `sft_groundcheck_arm1_thinktag.jsonl` and `grpo_arm2_groundcheck.jsonl` in the snapshot above. Halo also accepts their local paths under `dataset`.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 scripts/training/sft.py groundcheck/configs/sft_aws_retrain.yaml --report_to=none
python3 scripts/training/grpo/offline.py groundcheck/configs/offline_grpo_aws_retrain.yaml --report_to=none
```

The SFT checkpoint at step 75 feeds the second recipe. Both write under `/tmp/groundcheck_outputs`. The released groups already contain the training rollouts and rewards. [prepare_training.py](scripts/prepare_training.py) aligns fresh demonstrations with the masking template and scores raw rollout groups.

For an optional **new** corpus, set `FIRECRAWL_API_KEY`, then run

```bash
export GROUNDCHECK_OUT_DIR=/tmp/groundcheck_new
python3 -m groundcheck.scripts.collect_pages --manifest "$d/data/firecrawl_corpus_meta.jsonl" \
  --output "$GROUNDCHECK_OUT_DIR/firecrawl_corpus.jsonl"
```

This costs Firecrawl credits and current pages can change. The [teacher script](scripts/build_firecrawl_nebius_dataset.py) also needs `NEBIUS_API_KEY` and `GROUNDCHECK_ULTRACHAT_JSONL` pointing to replay conversations. To inspect a live page without rebuilding the dataset, use `groundcheck.eval` with `--live-firecrawl URL --claim "CLAIM"`. Live mode audits citation text. It has no reference verdict.

## Third-party materials and AI assistance

Alexander Richard Towell directed the work. Antigravity CLI agents using Gemini and Claude, Codex and Claude helped with code, data preparation, experiments and writing. Shannon (Codex, GPT-6) developed the paired audit, synthetic probes, citation controls and follow-up analyses. Model-generated labels and automated reader checks received no systematic human verification.

The frozen snapshot above identifies the exact replay and sanity rows. We did not retain upstream repository revisions for those subsets. The project uses White Circle Halo, NVIDIA Nemotron, technical documentation from the pages in the corpus manifest, [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) for replay, [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc). Source documents retain their respective terms.

## Platforms used

| Platform | Use and scale |
|---|---|
| Firecrawl | Best-use track. Search and scrape supplied the host-separated corpus and support live verification. We used 185 credits including the pilot. |
| Nebius Token Factory | Best-use track. The pilot and 1,550 calls to `nvidia/Nemotron-3-Ultra-550b-a55b` cost $3.38. Two blinded readers, [GPT-OSS 120B](https://nebius.com/models/openai/gpt-oss-120b) and [DeepSeek V4.1 Flash](https://nebius.com/models/deepseek-ai/DeepSeek-V4.1-Flash-1017), returned 3,344 logged completions. Those cost $0.99 at published token rates, excluding any unobserved responses during a provider interruption. |
| Modal | Training, evaluation and the original smoke test cost $16.27 including CPU work. The paired and control jobs made 11,520 additional requests and cost $3.80. The total was $20.07, with one H200 per job. |
| Hugging Face | The H200 session that included the live check cost $0.87 at list rates. Hosts the merged model, public snapshot, historical predictions and [Space](https://huggingface.co/spaces/queelius/nemotron-groundcheck-arena). |
| clab | Shared CPU workers computed overlap, citation feasibility, paired diagnostics and host resampling. |
