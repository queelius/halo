# GroundCheck: quote-grounded verification of live 2026 web docs on Nemotron-3.5-Lightning

**Team lead:** @queelius

For the White Circle Halo Competition, track `ft-nemotron`, with the `firecrawl` and `nebius` best-use tracks.

## 1. What we built and why

With thinking off, the fine-tuned model verifies live-web claims better than the base model does with thinking on: `71.48%` against `58.06%` strict grounded accuracy, at `124` tokens a reply against `2,599`.

The task is to check a claim against freshly scraped technical documentation and quote the exact line that settles it. Ask base `Nemotron-3.5-Lightning-30B-A3B` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24`) to do that on Nov-Dec 2026 pages with thinking off, and it fabricates or alters a quote on `41.11%` of items. Turn thinking on with a 4,096-token budget, and it spends `2,599` tokens a reply, runs out of budget on `22.5%` of them, and scores `58.06%`.

We scraped `140` Nov-Dec 2026 primary technical pages from `50` disjoint hosts with Firecrawl v2 (`29` train, `13` OOD eval, `8` fresh eval, `0` host overlap), wrote teacher traces on Nebius Token Factory (`nvidia/Nemotron-3-Ultra-550b-a55b`) that each pass an exact-substring check, and trained `Nemotron-3.5-Lightning` on `1x H200` in Halo: grouped expert-LoRA SFT, then offline GRPO with a `-0.25` penalty for a fabricated quote.

Three terms recur. *Verdict* means the `SUPPORTED` / `CONTRADICTED` / `UNVERIFIABLE` label is right. *Verbatim quote* means every cited quote matches the scraped markdown character for character after whitespace normalization. *Strict grounded* means the verdict, the verbatim quotes, the decisive anchor spans, the conflict detail and the abstention rule all pass a deterministic check, with no LLM judge.

| `360` items on unseen Nov-Dec 2026 hosts, seed 42 unless noted | Base, thinking off | Base, thinking on | SFT | **Final model (SFT + GRPO)** |
|---|---:|---:|---:|---:|
| Strict grounded, all `360` | 46.11% | 58.06% | 70.83% | **71.48%** 3-seed mean (`+/- 0.32`; seed 42 `71.67%`) |
| Quote fabrication, all `360` ↓ | 41.11% | **9.17%** | 15.00% | 12.50% (`p=0.04904` vs SFT) |
| Verdict accuracy, all `360` | 86.67% | 73.61% | 89.72% | **90.56%** |
| Unverifiable claims on OOD hosts (`69`), strict / fabrication | 75.36% / 17.39% | - | 91.30% / 2.90% | **97.10% / 0.00%** (`0/69`) |
| Average output tokens / truncated replies | 166 / 0.3% | 2,599 / 22.5% | 127 / 0.0% | **123 / 0.0%** |
| General sanity (`150` items: ARC + GSM8K + IFEval-style constraints) | **80.00%** | - | 73.33% | 71.33% (`-8.67 pp`) |

Two results frame the claim. **The gain is not bought with tokens:** the final model with thinking off scores `+13.43 pp` above Base with thinking on (`+13.61 pp` when both are taken at seed 42) at `21x` fewer tokens. **It costs general ability:** the general sanity set drops `-8.67 pp` from Base (`80.00%` to `71.33%`) despite `164` UltraChat replay rows.

Zero fabrication is a claim about one subgroup. The final model fabricates no quote on the `69` unverifiable claims of the OOD-host split. Over all `360` items its fabrication rate is `12.50%`.

The whole pipeline cost `185` Firecrawl credits, `$3.38` on Nebius Token Factory and `$16.27` on Modal `1x H200`. Modal is listed under Platforms used and is not entered in `partner_tracks`. The weights, datasets, verifier and eval splits are public and run without a token from a clean checkout.

## 2. Method: Firecrawl corpus, Nebius teacher, and deterministic GRPO

### Live corpus on `50` disjoint hosts

With Firecrawl v2 (`/v2/search` and `/v2/scrape`, `185` credits) we collected `140` primary technical pages published or updated in late 2026: release notes, CVE and KEV advisories, SDK and API changelogs, CLI docs. We split them by host, so no host appears on both sides of the train/eval line:

- **Train (`29` hosts):** the source of the SFT traces (`sft_arm1`) and of the `458` GRPO rollout prompts.
- **OOD eval (`13` hosts, `eval_ood_hosts`, `240` items):** technical domains absent from training.
- **Fresh eval (`8` hosts, `eval_fresh_live`, `120` items):** a second, independent set of unseen hosts.

Each item tests one of four regimes (`groundcheck/schema.py`, `groundcheck/verifier.py`):

1. `single_doc_subtle_conflict` (`CONTRADICTED`): one small mutation to a version number, CLI flag, date, default value or CVSS score.
2. `multi_doc_synthesis` (`SUPPORTED`): needs verbatim quotes from several documents (`[DOC 1..3]`) at once.
3. `multi_doc_temporal_supersede` (`CONTRADICTED`): an older doc paired with a Nov-Dec 2026 changelog or advisory that supersedes it.
4. `adversarial_unverifiable` (`UNVERIFIABLE`): real entities from the scraped page paired with one plausible detail the page does not state. The model must abstain (`evidence: []`) and quote nothing.

### Nebius teacher synthesis and two-stage Halo training on `1x H200`

On Nebius Token Factory (`$3.38`, `1,550` calls in Stage 1 with `0` errors) `nvidia/Nemotron-3-Ultra-550b-a55b` with `enable_thinking: false` wrote the claims, the counterfactual edits and the quoted explanations. We kept only rows that pass the deterministic substring verifier (`groundcheck/verifier.py`).

Both training stages run on one H200 (about `65.6 GiB` peak VRAM) in Halo (`whitecircle/halo`, commit `d1828363`) with `use_grouped_gemm: true` and `merge_expert_lora_on_save: true`. The second option folds the attention, Mamba and all 128x23 grouped expert-LoRA weights into a standalone BF16 checkpoint that vLLM serves as is:

- **Stage 1, SFT:** `820` rows (`656` verified GroundCheck traces + `164` MIT UltraChat replay rows, `queelius/groundcheck-firecrawl-2026:sft_arm1`), `75` steps, `lora_r=32`, `lora_alpha=64`, writing to `/tmp/groundcheck_outputs/nemotron-groundcheck-sft`.
- **Stage 2, offline GRPO (the final model):** from the folded SFT `checkpoint-75` we sampled `458 x 8 = 3,664` rollouts on train-host prompts the SFT stage had not seen and scored each one deterministically: `+1.00` strict grounded, `+0.40` right verdict with a verbatim quote but a missed anchor or conflict, `+0.15` verdict only, `0.00` wrong or unparseable, and **`-0.25` for a fabricated quote**. We trained `90` steps (`kl_beta=0.04`, `lr=1e-5`, `use_chunked_grpo_logprobs: true`, `queelius/groundcheck-firecrawl-2026:grpo_arm2_groundcheck`). A penalty ablation (`-0.50` for a fabricated quote, `lr=3e-5`, `60` steps) cut fabrication a little further (`11.39%` over all 360 items, `8.33%` on the fresh hosts) and lost `1.39 pp` of strict accuracy (`70.28%`).

## 3. Complete results

Every evaluation runs at `temperature=0.0` in `halo:vllm-0.32.0-1.3.0` (`--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`) in two modes, so a grounding gain can be told apart from a token-budget effect: thinking off (`--mode nothink`, `max_tokens=1024`) and thinking on (`--mode think`, `max_tokens=4096`).

### All arms in both modes (`n=360` on unseen hosts, `seed=42`)

| Arm (`1x H200`) | Mode | OOD hosts (`240`) strict / fab ↓ | Fresh hosts (`120`) strict / fab ↓ | **All `360` strict / fab ↓** | Verdict | Avg tokens | Truncated | General sanity |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Base | thinking off | 50.83% / 34.17% | 36.67% / 55.00% | 46.11% / 41.11% | 86.67% | 166.4 | 0.3% | **80.00%** |
| Base | thinking on | 59.58% / 7.50% | 55.00% / 12.50% | 58.06% / 9.17% | 73.61% | 2,598.7 | 22.5% | - |
| SFT (step 75) | thinking off | 70.42% / 14.17% | 71.67% / 16.67% | 70.83% / 15.00% | 89.72% | 127.3 | 0.0% | 73.33% |
| SFT (step 75) | thinking on | 60.42% / 8.33% | 63.33% / 7.50% | 61.39% / 8.06% | 76.94% | 2,277.4 | 18.1% | - |
| GRPO step 60 | off / on | 71.25 / 62.08% | 69.17 / 65.83% | 70.56 / 63.33% (fab 13.89 / 7.50%) | 90.0 / 77.5% | 123 / 2269 | 0 / 17.2% | 73.33% |
| Penalty ablation (step 60, `-0.50`) | thinking off | 68.75% / 12.92% | **73.33% / 8.33%** | 70.28% / **11.39%** | 87.50% | 121.9 | 0.0% | 72.00% |
| **Final model (GRPO step 90)** | **thinking off** | **71.67% / 12.08%** | **71.67% / 13.33%** | **71.67% / 12.50%** | **90.56%** | **123.3** | **0.0%** | 71.33% |
| Final model (GRPO step 90) | thinking on | 57.08% / 7.92% | 62.50% / 7.50% | 58.89% / 7.78% (3-seed mean `59.72%`) | 74.72% | 2,279.7 | 19.72% | - |

### The final model at three eval seeds (`42, 137, 2026`, thinking off)

Across three evaluation seeds the final model holds **`71.48 +/- 0.32%`** strict accuracy over all 360 items (`71.67 / 71.11 / 71.67%`, `772` of `1,080` scored replies), **`71.67 +/- 0.00%`** on the OOD hosts, **`71.11 +/- 0.96%`** on the fresh hosts, **`12.69 +/- 0.32%`** quote fabrication and **`90.46 +/- 0.42%`** verdict accuracy at `124.0 +/- 0.95` tokens. Base, SFT and the ablations were scored at seed 42 only.

### By regime (OOD hosts, `n=240`, thinking off, seed 42) and exact paired McNemar tests (`n=360`)

- **Unverifiable claims (`n=69`):** Base `75.36%` (`17.39%` fabrication) -> SFT `91.30%` (`2.90%`) -> **final model `97.10%` strict with `0/69` fabricated quotes**.
- **Single-document conflicts (`n=131`):** Base `45.04%` (`38.17%` fabrication) -> **final model `70.23%` strict (`12.21%` fabrication, `89.31%` verdict)**.
- **Multi-document synthesis (`n=16`):** Base `12.50%` -> **final model `31.25%`**.
- **Temporal supersede (`n=24`):** quote fabrication drops from `45.83%` to `20.83%`. Strict accuracy does not improve: `37.50%` for Base, `33.33%` for the final model.

Exact two-sided McNemar tests over all 360 items at seed 42, paired by `(split, problem_id, idx)`. `+a/-b` counts the items where the first arm has the property and the second does not, and the reverse:

- **Final model vs Base (thinking off):** strict `+103/-11` (`p = 6.92e-20`), quote fabrication `+9/-112` (`p = 9.23e-24`).
- **SFT vs Base (thinking off):** strict `+97/-8` (`p = 1.50e-20`), quote fabrication `+11/-105` (`p = 2.11e-20`).
- **Final model vs SFT (thinking off):** quote fabrication **`+4/-13` (`p = 0.04904`)**, strict `+14/-11` (`p = 0.69`). The penalty ablation vs SFT: quote fabrication `+8/-21` (`p = 0.02412`).
- **GRPO step 60 vs Base (thinking on):** strict `+43/-24` (`p = 0.02712`).

### Limits

- **General sanity:** the 150-item set drops `-8.67 pp` from Base (`80.00%` to `71.33%`; SFT `73.33%`, penalty ablation `72.00%`). The model specializes toward short JSON verification despite `164` UltraChat replay rows.
- **GRPO against SFT:** GRPO does not raise accuracy over SFT (`+14/-11` items, `p = 0.69`). It cuts fabricated quotes, `15.00%` to `12.50%` (`p = 0.04904`). Each arm has one training seed.
- **Where zero fabrication holds:** only on the `69` unverifiable claims of the OOD-host split. The `35` unverifiable claims of the fresh-host split have `2` fabricated quotes (`5.71%`), and the rate over all 360 items is `12.50%`.
- **Multi-document items:** synthesis reaches `31.25%` (`n=16`), and strict accuracy on temporal supersede is below Base (`33.33%` against `37.50%`, `n=24`).
- **Thinking on:** the 4,096-token cap still truncates `19.72%` of the final model's replies (`71/360`, against `22.5%` for Base). Seed-42 strict accuracy on the OOD hosts drops from `59.58%` to `57.08%`, and GRPO step 90 trails step 60 (`58.89%` against `63.33%`).
- **Eval seeds:** Base, SFT and the ablations have one eval seed.

## 4. How to reproduce

Everything is public on Hugging Face and runs without a token from a clean checkout:

- **Final model, folded BF16:** `https://huggingface.co/queelius/nemotron-3.5-lightning-groundcheck-grpo` (revision `14f46f0a8876c585ef3a8105bb16948d97407108`)
- **Training sets, Firecrawl corpus metadata, eval splits and seed-42 per-item predictions:** `https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026` (revision `564e7a7679d41eb1f6575d385751043350fd167c`)
- **Interactive quote-span inspector and writeup (HF Space, no login):** `https://huggingface.co/spaces/queelius/nemotron-groundcheck-arena` (revision `d0fde4c6ecae8212496987c4aecd72a020687305`)
- **Public fork (branch `work-nemotron`):** `https://github.com/queelius/halo/tree/work-nemotron`

The evaluator pins those model and dataset revisions by default; `--revision` and `--hf-dataset-revision` override them.

### Fast check on `1x H200`, no API keys

Run on a fresh `1x H200` with no volume mount and `HF_TOKEN`, `FIRECRAWL_API_KEY` and `NEBIUS_API_KEY` unset, this exited `0` after `6.13` min from a cold start (the 63 GB unauthenticated model pull and the vLLM launch included; `15.62 s` for the 120 items) and scored `70.00%` strict, `14.17%` fabrication and `89.17%` verdict accuracy at `116.9` tokens. The archived seed-42 run of the same split scored `71.67%`.

```bash
python -m groundcheck.eval \
  --model queelius/nemotron-3.5-lightning-groundcheck-grpo \
  --split eval_fresh_live \
  --mode nothink \
  --seed 42 \
  --output /tmp/groundcheck_repro.json
```

### The 3-seed headline

```bash
python -m groundcheck.eval \
  --model queelius/nemotron-3.5-lightning-groundcheck-grpo \
  --split all \
  --mode nothink \
  --seeds 42,137,2026 \
  --output /tmp/groundcheck_eval_3seed.json
```

This scores all 360 items at three seeds and writes their mean under `seed_mean`. Pass `--model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` to score the base model and `--mode both` to add the thinking-on control. Our reported numbers come from the same evaluator run once per split and per seed; this combined form is covered by CPU tests and has not been timed on a GPU. `--live-firecrawl URL --claim "CLAIM"` (with `FIRECRAWL_API_KEY`) verifies any live page.

### Retraining from scratch on `1x H200`

Two commands, no token, writing under `/tmp/groundcheck_outputs/`. Run them inside the Halo 1.3.0 image:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py groundcheck/configs/sft_aws_retrain.yaml --report_to=none \
  && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py groundcheck/configs/offline_grpo_aws_retrain.yaml --report_to=none
```

## 5. Third-party materials and AI disclosure

- **Base model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`), under the NVIDIA Open Model License.
- **Training framework:** `whitecircle/halo` (`competition` branch, commit `d18283633f241412d888c2d9a3c3858698be38bd`, Halo 1.3.0 Docker images).
- **Live web corpus and teacher:** public Nov-Dec 2026 technical docs scraped with Firecrawl v2 (`140` pages, `50` hosts), and teacher traces from Nebius Token Factory (`nvidia/Nemotron-3-Ultra-550b-a55b`).
- **General replay rows:** `164` rows from MIT-licensed UltraChat (`HuggingFaceH4/ultrachat_200k`).
- **General sanity set:** `50` questions from GSM8K (`openai/gsm8k`, MIT) and `50` from ARC-Challenge (`allenai/ai2_arc`, CC-BY-SA-4.0), plus `50` programmatic IFEval-style constraint prompts.
- **AI-assistance disclosure:** developed by Alexander Richard Towell (`@queelius`) with AI coding agents helping with code, tests, data pipelines, review and editing under the author's direction: an Antigravity CLI swarm (Gemini and Claude models), Codex (`gpt-6.2-astra`) and Claude (`claude-fable-5-2`).

## 6. Platforms used

| Platform | What we used it for | Usage and cost |
|---|---|---|
| Firecrawl | It made the eval set possible: `360` items on `21` hosts the model never trained on. `/v2/search` and `/v2/scrape` collected `140` Nov-Dec 2026 technical pages on `50` disjoint hosts (`29` train / `13` OOD / `8` fresh), and `--live-firecrawl` verifies a live URL at inference time. Entered in `partner_tracks`. | `185` credits of the `11,000` grant (`14` in the Stage 0 pilot, `171` in Stage 1). |
| Nebius Token Factory | `1,550` teacher calls, `0` errors, every kept trace checked by exact substring. `nvidia/Nemotron-3-Ultra-550b-a55b` with thinking off wrote the items of all 4 regimes and the SFT traces. Entered in `partner_tracks`. | `$3.38` of the `$100` grant (`$0.06` for the Stage 0 5-model probe, `$3.32` for Stage 1 synthesis). |
| Modal | Serverless `1x H200` compute (`groundcheck/modal/run_modal_nemotron.py`) for the Stage 0 feasibility probe, SFT, offline GRPO, both eval modes and the tokenless repro. Not entered in `partner_tracks` on this branch, to stay disjoint from our separate `ft-meta` submission. | `$16.27` in total (`$1.25` Stage 0, `$14.52` Stage 2, `$0.50` for the Stage 3 CPU upload and the `6.13` min repro). |
| HuggingFace | Hosts the folded BF16 final model (`queelius/nemotron-3.5-lightning-groundcheck-grpo`), the datasets and per-item predictions (`queelius/groundcheck-firecrawl-2026`) and the static no-login Space (`queelius/nemotron-groundcheck-arena`). | Public Hub repos and a static Space (`$0` of paid GPU). |
