# Training Nemotron to quote the source word for word

Team lead: @queelius

Alexander Richard Towell · White Circle Halo Competition · `ft-nemotron` · Firecrawl, Nebius and Modal

When a model quotes a document, I want to find those words on the page. I asked Nemotron to check 360 claims against technical documents. In one run, **131 replies** quoted text I couldn’t find word for word. After training, that fell to **29**.

The documents came from 21 sites we left out of training. We ran the test three times. To pass, a reply needed the right verdict and the required evidence. Passes rose from **504 to 769 of 1,080 replies**.

The main benefit was getting usable evidence on the first try. In a replay, the original model could match 769 passes with 458 extra calls. With the same repair, the trained model reached 844 with 145 extra calls. It still missed more contradictions than the original model.

## What counts as a pass

Each request gives the model a claim and one or two excerpts. A supported or contradicted claim requires the correct verdict and one to three matching citations. The citations must cover the required sources and contain the designated words or values. A contradiction must also give the conflicting value when the reference supplies one. An unverifiable claim requires an empty evidence list and no conflict detail.

The frozen [verifier](verifier.py) collapses whitespace. It accepts 20–360 characters even though the prompt asks for 20–320. Its `fabricated_quote` field flags bad source IDs, out-of-bounds lengths and text absent from the cited source. We call this the **invalid citation flag**. An empty list on a supported claim can fail strict scoring without triggering that flag. A passing quotation can still omit critical context or accompany a misleading explanation. The verifier checks strings and structure. It cannot tell whether the quote proves the claim.

## Results on 360 claims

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

In the run quoted at the start (seed 42), both models got the verdict right on 297 questions. Within that subset the trained model gained 76 strict passes and lost eight. In 131 of the 360 replies, the original model quoted text missing from the cited source. The trained model did this 29 times. The broader check flagged 145 and 45 replies respectively.

## What if the software copies the quote?

We divided each excerpt into consecutive passages of up to 320 characters. The model sees numbered passages and supplies IDs. A renderer retrieves the exact text. A separate feasibility check used the answer key to test the segmentation. All 256 questions requiring evidence admitted a passing selection of one or two passages. The generator, renderer and fallback see no answer key.

| Policy across three runs | Strict passes | Correct verdicts | Second calls | Mean output tokens |
|---|---:|---:|---:|---:|
| Base, direct | 504 | 939 | 0 | 165.4 |
| Base, passage IDs | 682 | 874 | 0 | 122.2 |
| Base, conditional repair | 769 | 939 | 458 | 223.0 |
| Trained, direct | 769 | 974 | 0 | 123.7 |
| Trained, passage IDs | 797 | 965 | 0 | 91.1 |
| Trained, conditional repair | 844 | 974 | 145 | 137.6 |

We designed the [repair](cascade.py) after seeing the results for passage numbers. We first look for a verdict of supported or contradicted and a list of citations. We check the count, source, length and exact wording. A failed check triggers a second call. If the verdict agrees and the new passages pass, we replace only the evidence. The verdict, explanation and conflict details stay fixed. We replaced evidence in 422 original replies and 108 trained replies. The citation check still flagged 32 and 34 respectively.

These replay results combine separate direct and passage batches on previously inspected questions. They give a token and call budget. They do not measure production latency. With repairs, the trained model led by 6.94 percentage points. Resampling sites gave a range of +3.58 to +10.63 points. For the trained model alone, always using IDs gave a change of +2.59 points with a range of −1.58 to +6.82. Conditional repair gave +6.94 with a range of +4.34 to +10.68.

### A separate live check

We repeated the trained model's seed-42 run on a Hugging Face H200 in the same image. Here we made the second request only when the check failed. Strict passes rose from 256 to 282 out of 360. The policy made 47 extra calls, replaced 34 evidence lists, gained 26 passes and lost none. Invalid citation flags dropped from 46 to 12. All 324 correct verdicts stayed correct. Output tokens rose from 43,911 to 48,812. This tests execution on a second platform using the same questions.

## Could another reader reach the same conclusion?

We sent the claim and full excerpts to two other model families on Nebius, GPT-OSS 120B and DeepSeek V4.1 Flash. They saw no reference verdict, model output or split label. On 332 of 360 questions both agreed with the reference. On 12 only one agreed. On 14 both chose the same different answer. Two cases had an invalid or missing reading. One claim says a field is mandatory. The reference labels that claim unverifiable. Yet the type declaration marks the field as optional. We kept every original label.

For the 256 answerable claims we asked both readers to decide again using only the claim and the quotations. Each reader saw the document IDs but no explanation, proposed verdict or model identity. Repeated identical passages reuse decisions. Invalid quotes and wrong verdicts count as failures. A missing vote cannot pass. These are model judgments. They cannot replace a human assessment of the answer.

| Across three runs | Correct verdict and both readers agree with reference / 768 | Also passes strict / 768 | Also both readers agreed on full docs / 711 | Second calls / 1,080 |
|---|---:|---:|---:|---:|
| Base | 197 | 172 | 169 | 0 |
| Trained | 388 | 338 | 326 | 0 |
| Base with ID repair | 469 | 395 | 389 | 458 |
| Trained with ID repair | 462 | 401 | 389 | 145 |

On direct replies, the change in strict passes with both readers correct was +21.61 percentage points. A paired 95% interval from 50,000 whole-host resamples was +13.90 to +28.91. After the same repair the difference was +0.78 points (−4.08 to +6.29). On the 711 replies whose full excerpts persuaded both readers, the two repaired systems tied. For answerable questions alone, the trained model actually made fewer correct direct decisions, 677 against 693.

**Training helps most on the first call.** If retries are cheap, try the same repair on the original model before training. A cheaper alternative copies the passage with the highest word-count cosine on a citation failure. It needs no extra model call. Trained plus this rule passed 827 strict checks, including 393 with both readers correct on answerable claims. [Other policies and thresholds](DIAGNOSTICS.md) show how a second call changes the result.

## How we trained the model

Firecrawl collected 140 public technical pages on December 10, 2026. The host split assigns 29 hosts to training, 13 to the 240-question out-of-domain split and eight to the 120-question fresh split. Collection date does not establish publication date or pretraining novelty. Checking the released training conversations found no exact normalized matches for any of the 360 test claims or 449 excerpts. The maximum Jaccard similarity was 0.25 for claim trigrams and 0.0028 for eight-token excerpt sequences against training messages. Shared templates and teacher style remain possible shortcuts.

Nebius served `nvidia/Nemotron-3-Ultra-550b-a55b` with thinking disabled to generate claims, reference labels and demonstrations. The supervised dataset contains 656 domain examples and 164 UltraChat conversations. There are 271 examples with empty evidence. All 385 quoted demonstrations matched after whitespace normalization, while 288 matched literally throughout. Five exceeded the prompt's range while satisfying the verifier.

We ran Halo 1.3.0 on one H200 with grouped expert LoRA, attention and Mamba adapters. Supervised fine-tuning used rank 32, scale parameter 64, a learning rate of 0.00005 and 75 updates. We sampled eight completions on each of 458 training prompts. A full pass earned 1. A correct verdict with valid citations that missed another check earned 0.4. The verdict alone earned 0.15. An ordinary miss scored 0. An invalid citation scored −0.25. Removing constant-reward groups left 169 for offline GRPO. The second stage used a learning rate of 0.00001, KL coefficient 0.04 and 90 updates. Halo merged the adapters on save.

The historical supervised model already passed 255 of 360 web items at seed 42. The final model passed 258 in that run. Most of the observed change preceded offline GRPO. The historical general check fell from 120 to 107 of 150. Accepting bare ARC letters changed those counts to 131 and 128. A second test changed one fact on 216 pairs of unrelated instructions. Individual answers improved from 159 to 172 of 432 while solving both versions fell from 26 to 22 pairs. The [diagnostics](DIAGNOSTICS.md) give the scoring details and the results with thinking enabled.

## Further tests with different evidence

Words in a claim alone let a logistic classifier identify 94 of 104 unanswerable web questions. We therefore kept claims fixed and changed the evidence. In one study, each of 120 claims had a supporting record, a contradicting record and a record about a different property. Neither model handled all three versions of a single claim. Both tended to call missing evidence a contradiction.

We tested a second setting with 188 Python functions from [22 source distributions](releases/release_pins.json). The text described real default values, with one build marked active. We exchanged the roles of the two releases, then removed the relevant active declaration. We counted a complete answer only when the reader could see the full decisive clause or the solver correctly abstained.

| Complete answers, each out of 188 | Base | Trained |
|---|---:|---:|
| Supported | 127 | 154 |
| Contradicted | 182 | 175 |
| Missing | 10 | 80 |
| All three versions | 7 | 68 |

Of the 90 additional complete replies, 70 came from abstention. The main question for this follow-up concerned a proposed way to avoid extra calls. It saved only one request on 376 answerable cases. The templates were simple enough for a parser to solve all 1,128 questions, including the separate controls. See the [design, controls and replay](releases/STUDY.md) before drawing conclusions about transfer.

A small client change helped when a short but valid quote omitted which build was active. If just one source line contains that quote and fits the prompt limit, [copy the whole line](whole_line.py). This recovered 13 complete trained answers on competing releases and 30 on the unrelated control. We tried the same change later on saved web replies. Passes rose from 769 to 775 after training and from 504 to 508 before training. We saw no losses. The 138 expanded trained web quotations grew from 16,132 to 22,572 characters. We have no blinded reviews of these expanded quotes.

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
python3 -m groundcheck.eval --backend vllm --model "$base" --split all --mode nothink \
  --seeds 42,137,2026 --output /tmp/base.json --save-predictions /tmp/base.jsonl
python3 -m groundcheck.eval --backend vllm --model "$trained" --split all --mode nothink \
  --seeds 42,137,2026 --output /tmp/trained.json --save-predictions /tmp/trained.jsonl
```

Read `seed_mean` and the counts in `per_seed`. For the thinking control use `--mode both`. The three web passes took 166 and 141 seconds respectively after loading. Our earlier cold smoke test took 6.13 minutes for just the fresh split at seed 42 and scored 70.00%. We did not time a full cold run. The upstream checkout lacks this package. The manifest reads five files from a pinned Git object there, with an archive download as a fallback. Both branches verify the same combined digest. The upstream checkout runs Base. The submission runs the trained model.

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

Use Python 3.12 with NumPy in the Halo image. The first command fetches and verifies six public files and the original prediction archive. Repeating it with a complete local snapshot makes no network calls.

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
python3 -m groundcheck.scripts.reader_audit --data "$d/data"
python3 -m groundcheck.scripts.instruction_pairs
python3 -m groundcheck.releases.replay > /tmp/release-scores.json
```

The [review](artifacts/review.json) records model and source hashes, server flags, timing and aggregate comparisons. The tables list passes, token counts and citation lengths in question order. Separate files contain the anonymous reader decisions. They support recomputing paired statistics without distributing more text. Regrading new answers requires running inference. The historical [prediction archive](https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026/resolve/564e7a7679d41eb1f6575d385751043350fd167c/results/trajectories.tar.gz) contains model replies. It contains no coding-agent logs.

The separate [lexical control](scripts/text_controls.py) used scikit-learn 1.7.2. From the same working directory with that package available, run

```bash
python3 -m groundcheck.scripts.text_controls --data "$d/data"
```

### Train again or refresh the pages

In `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, run the original recipes in order. The recipes pin the original `sft_groundcheck_arm1_thinktag.jsonl` and `grpo_arm2_groundcheck.jsonl` files by Hub revision. We checked the anonymous Halo loader against the snapshot. It read 820 examples and 169 groups.

```bash
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DOWNLOAD_TIMEOUT=180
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

## Related work

[ALCE](https://arxiv.org/abs/2305.14627) studies citations in generated answers and provides [automated evidence scoring](https://github.com/princeton-nlp/ALCE/blob/main/eval.py). [RARR](https://arxiv.org/abs/2210.08726) revises text against retrieved evidence. [Attribute or Abstain](https://arxiv.org/abs/2407.07799) connects evidence selection with missing information. [CodeUpdateArena](https://arxiv.org/abs/2407.06249) studies changed APIs. We held the first verdict fixed and let the client fix the quote. We measured the extra calls and checked what two other models could infer from the quotes.

## Third-party materials and AI assistance

Alexander Richard Towell directed the work. Antigravity CLI agents using Gemini and Claude, Codex and Claude helped with code, data preparation, experiments and writing. Shannon (Codex, GPT-6) developed the paired audit, synthetic probes, citation controls and follow-up analyses. Model-generated labels and automated reader checks received no systematic human verification.

The frozen snapshot above identifies the exact replay and sanity rows. We did not retain upstream repository revisions for those subsets. We used White Circle Halo, NVIDIA Nemotron and the documentation listed in the corpus. We also used [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) for replay, [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc). Source documents retain their respective terms.

## Files and code

[Base `a9904d24bc`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) · [Checkpoint `14f46f0a88`](https://huggingface.co/queelius/nemotron-3.5-lightning-groundcheck-grpo/tree/14f46f0a8876c585ef3a8105bb16948d97407108) · [Dataset `564e7a7679`](https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026/tree/564e7a7679d41eb1f6575d385751043350fd167c)

The [submission branch](https://github.com/queelius/halo/tree/work-nemotron) contains the [manifest](../competition/submission.yaml), [training configuration](https://github.com/queelius/halo/blob/work-nemotron/groundcheck/configs/offline_grpo_aws_retrain.yaml) and [data preparation code](https://github.com/queelius/halo/blob/work-nemotron/groundcheck/scripts/build_firecrawl_nebius_dataset.py). We used [Halo 1.3.0](https://github.com/whitecircle/halo/tree/d18283633f241412d888c2d9a3c3858698be38bd). Use `run.command` on each checkout to score both models. Use `finetune.command` to train from the saved data.

## Platforms used

| Platform | Use and scale |
|---|---|
| Firecrawl | Best-use track. Search and scrape supplied the host-separated corpus and support live verification. We used 185 credits including the pilot. |
| Nebius Token Factory | Best-use track. The pilot and 1,550 calls to `nvidia/Nemotron-3-Ultra-550b-a55b` cost $3.38. Two blinded readers, [GPT-OSS 120B](https://nebius.com/models/openai/gpt-oss-120b) and [DeepSeek V4.1 Flash](https://nebius.com/models/deepseek-ai/DeepSeek-V4.1-Flash-1017), returned 3,566 logged completions. Those cost about $1.05 at published token rates, excluding any unobserved responses during a provider interruption. |
| Modal | Training, evaluation and the original smoke test cost $16.27 including CPU work. The paired and control jobs made 11,520 additional requests and cost $3.80. The total was $20.07, with one H200 per job. |
| Hugging Face | H200 follow-ups took 2,593 running seconds ($3.60 list), including a $0.87 session with the live check and separate training controls. Hosts the merged model, public snapshot, historical predictions and [Space](https://huggingface.co/spaces/queelius/nemotron-groundcheck-arena). |
| clab | Shared CPUs audited data and scores. An A100 scored 18,012 web and probe pairs plus 3,008 release pairs with each of two [pinned DeBERTa classifiers](releases/nli_refs.json). |
| Google Colab | An RTX PRO 6000 ran 4,512 release requests and 864 instruction checks. About 8 prepaid compute units including setup. |

Claude Fable 5.2 reviewed the report and post.
