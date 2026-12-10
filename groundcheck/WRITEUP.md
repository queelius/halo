# GroundCheck: Teaching Nemotron-3.5-Lightning to verify live 2026 web docs without fabricating quotes

**Team lead:** @queelius

## 1. What we built and why

Ask base `Nemotron-3.5-Lightning-30B-A3B` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, revision `a9904d24`) to verify a claim against fresh Nov-Dec 2026 technical docs and quote the exact line that proves it. In fast `nothink` mode, it fabricates or alters quotes on `41.11%` of items. Give it `4,096` tokens of chain-of-thought (`think` mode), and it burns `2,599` tokens, truncates `22.5%` of runs, and still scores only `58.05%` strict grounded accuracy.

We scraped `140` post-cutoff Nov-Dec 2026 primary technical pages across `50` strictly disjoint hosts with Firecrawl v2 (`29` train, `13` OOD eval, `8` fresh eval, `0` host overlap), synthesized deterministically verified traces on Nebius Token Factory (`nvidia/Nemotron-3-Ultra-550b-a55b`), and trained `Nemotron-3.5-Lightning` on `1x H200` in Halo (grouped expert-LoRA SFT + deterministic Offline GRPO with a `-0.25` quote-fabrication penalty).

*Verdict* means the `SUPPORTED` / `CONTRADICTED` / `UNVERIFIABLE` label is right. *Verbatim quote* means every cited quote matches the scraped markdown character-for-character (whitespace-normalized). *Strict grounded* means the verdict, verbatim quote(s), decisive anchor span(s), conflict detail, and abstention rule all pass deterministically.

| `360` unseen Nov-Dec 2026 host items (`0` overlap) | Base (`nothink`) | Base (`think 4096`) | SFT (`Arm 1`) | **GRPO Champion (`Arm 2a ckpt-90`)** |
|---|---:|---:|---:|---:|
| Pooled strict grounded (`360`) | 46.11% | 58.06% | 70.83% | **71.67%** (`3-seed: 71.48 +/- 0.32%`) |
| Quote fabrication rate (`360`) ↓ | 41.11% | **9.17%** | 15.00% | **12.50%** (`p=0.04904` vs SFT) |
| Verdict accuracy (`360`) | 86.67% | 73.61% | 89.72% | **90.56%** |
| `adversarial_unverifiable` strict / fab (`69`) | 75.36% / 17.39% | - | 91.30% / 2.90% | **97.10% / 0.00%** (`0/69` fab!) |
| Average output tokens / truncation | 166 / 0.3% | 2,599 / 22.5% | 127 / 0.0% | **123 / 0.0%** (`21x` shorter than think) |
| `general_sanity_150` (`ARC+GSM8K+IFEval`) | **80.00%** | - | 73.33% | 71.33% (`-8.67 pp` tradeoff) |

Two results frame the claim cleanly. **The gain is structural, not token truncation:** our `nothink` champion (`123` tok) beats uncapped Base `think 4096` (`2,599` tok) by **`+13.42 pp`** 3-seed (`+13.61 pp` s42) at `21x` fewer tokens. **There is a clear general-sanity cost:** `general_sanity_150` drops `-8.67 pp` from Base (`80.00%` to `71.33%`) despite `164` UltraChat replay rows.

The full pipeline cost `185` Firecrawl credits (`50` hosts), `$3.38` on Nebius Token Factory, and `$16.27` on Modal `1x H200` (disclosed transparently, not entered in `partner_tracks`). All weights, datasets, verifiers, and eval splits are public and run token-free from a clean checkout.

## 2. Method: Firecrawl corpus, Nebius teacher, and deterministic GRPO

### Live post-cutoff corpus (`50` strictly disjoint hosts)

Using Firecrawl v2 (`/v2/search` and `/v2/scrape`, `185` credits total), we collected `140` primary technical pages published or updated in late 2026 (release notes, CVE/KEV advisories, SDK/API changelogs, CLI docs) and partitioned them strictly by host so zero hosts cross between training and evaluation:

- **Train (`29` hosts):** used to synthesize SFT traces (`sft_arm1`) and unseen GRPO rollout prompts (`458` prompts).
- **Held-out OOD Eval (`13` hosts, `eval_ood_hosts`, `240` items):** completely unseen technical domains.
- **Held-out Fresh Eval (`8` hosts, `eval_fresh_live`, `120` items):** a second independent unseen host partition.

Each item tests one of four hard grounding regimes (`groundcheck/schema.py`, `groundcheck/verifier.py`):

1. `single_doc_subtle_conflict` (`CONTRADICTED`): one surgical mutation to a version number, CLI flag, date, default value, or CVSS score.
2. `multi_doc_synthesis` (`SUPPORTED`): requires verbatim quotes from multiple documents (`[DOC 1..3]`) simultaneously.
3. `multi_doc_temporal_supersede` (`CONTRADICTED`): an older doc paired with a Nov-Dec 2026 changelog or advisory that supersedes it.
4. `adversarial_unverifiable` (`UNVERIFIABLE`): real entities from the scraped page paired with one plausible unstated detail. The model must abstain (`evidence: []`) with zero fabricated quotes.

### Nebius teacher synthesis and two-stage Halo training (`1x H200`)

On Nebius Token Factory (`$3.38` total), we used `nvidia/Nemotron-3-Ultra-550b-a55b` (`enable_thinking: false`) to synthesize claims, counterfactual edits, and verbatim-quoted explanations, keeping only rows that passed our 100% deterministic substring verifier (`groundcheck/verifier.py`, zero LLM judge).

Both training stages run on a single `1x H200` GPU (~`65.6 GiB` peak VRAM) in Halo (`whitecircle/halo`, commit `d1828363`) using `use_grouped_gemm: true` and `merge_expert_lora_on_save: true`, which folds attention, Mamba, and all 128x23 grouped expert-LoRA weights directly into a standalone vLLM-ready BF16 checkpoint:

- **Stage 1 (`Arm 1` SFT):** `820` rows (`656` verified GroundCheck traces + `164` MIT UltraChat replay rows, `queelius/groundcheck-firecrawl-2026:sft_arm1`), `75` steps (`lora_r=32`, `lora_alpha=64`), writing to `/tmp/groundcheck_outputs/nemotron-groundcheck-sft`.
- **Stage 2 (`Arm 2a` Champion Offline GRPO):** From folded SFT `checkpoint-75`, we sampled `458 x 8 = 3,664` rollouts on unseen train-host prompts and scored every completion deterministically: `+1.00` strict grounded, `+0.40` right verdict + verbatim quote (missed anchor/conflict), `+0.15` verdict only, `0.00` wrong/unparseable, and **`-0.25` fabricated quote penalty**. We trained `90` steps (`kl_beta=0.04`, `lr=1e-5`, `use_chunked_grpo_logprobs: true`, `queelius/groundcheck-firecrawl-2026:grpo_arm2_groundcheck`). An ablation (`Arm 2b`, `-0.50` fabrication penalty, `lr=3e-5`, `60` steps) cut fabrication slightly further (`11.39%` pooled, `8.33%` fresh) at `-1.39 pp` strict accuracy (`70.28%`).

## 3. Complete results

All local evaluations run at `temperature=0.0` in `halo:vllm-0.32.0-1.3.0` (`--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`) in BOTH `nothink` (`max_tokens=1024`) and uncapped `think` (`max_tokens=4096`) modes so structural grounding gains are separated from token-budget effects.

### Full 3-arm dual-mode comparison (`n=360` unseen Nov-Dec 2026 hosts, `seed=42`)

| Arm (`1x H200`) | Mode | `eval_ood_hosts` (`240`) Strict / Fab ↓ | `eval_fresh_live` (`120`) Strict / Fab ↓ | **Pooled `360` Strict / Fab ↓** | Verdict | Avg Tok | Trunc | `sanity_150` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Arm 0 Base | `nothink 1024` | 50.83% / 34.17% | 36.67% / 55.00% | 46.11% / 41.11% | 86.67% | 166.4 | 0.3% | **80.00%** |
| Arm 0 Base (uncapped) | `think 4096` | 59.58% / 7.50% | 55.00% / 12.50% | 58.06% / 9.17% | 73.61% | 2,598.7 | 22.5% | - |
| Arm 1 SFT (`ckpt-75`) | `nothink 1024` | 70.42% / 14.17% | 71.67% / 16.67% | 70.83% / 15.00% | 89.72% | 127.3 | 0.0% | 73.33% |
| Arm 1 SFT (`ckpt-75`) | `think 4096` | 60.42% / 8.33% | 63.33% / 7.50% | 61.39% / 8.05% | 76.95% | 2,277.4 | 18.1% | - |
| Arm 2a `ckpt-60` | `nothink / think` | 71.25 / 62.08% | 69.17 / 65.83% | 70.56 / 63.33% (fab 13.89 / 7.50%) | 90.0 / 77.5% | 123 / 2269 | 0 / 17.2% | 73.33% |
| Arm 2b `ckpt-60` (`-0.50` fab) | `nothink 1024` | 68.75% / 12.92% | **73.33% / 8.33%** | 70.28% / **11.39%** | 87.50% | 121.9 | 0.0% | 72.00% |
| **Arm 2a Champion (`ckpt-90`)** | **`nothink 1024`** | **71.67% / 12.08%** | **71.67% / 13.33%** | **71.67% / 12.50%** | **90.56%** | **123.3** | **0.0%** | 71.33% |
| Arm 2a Champion (`ckpt-90`) | `think 4096` | 57.08% / 7.92% | 62.50% / 7.50% | 58.89% / 7.78% (`3-seed: 59.73%`) | 74.72% | 2,279.7 | 19.72% | - |

### Champion 3-seed stability (`seeds = 42, 137, 2026`, `nothink 1024`)

Across three evaluation seeds, `Arm 2a ckpt-90` holds **`71.48 +/- 0.32%`** pooled strict accuracy (`71.67 / 71.11 / 71.67%`), **`71.67 +/- 0.00%`** on `eval_ood_hosts`, **`71.11 +/- 0.96%`** on `eval_fresh_live`, **`12.69 +/- 0.32%`** pooled quote fabrication, and **`90.46 +/- 0.42%`** verdict accuracy at `124.0 +/- 0.95` tokens.

### Per-regime breakdown (`eval_ood_hosts`, `n=240`, `nothink 1024`) and exact paired McNemar (`n=360`)

- **`adversarial_unverifiable` (`n=69`):** Base `75.36%` (`17.39%` fab) -> SFT `91.30%` (`2.90%` fab) -> **Champion `97.10%` strict with `0.00%` quote fabrication (`0/69`)**.
- **`single_doc_subtle_conflict` (`n=131`):** Base `45.04%` (`38.17%` fab) -> **Champion `70.23%` strict (`12.21%` fab, `89.31%` verdict)**.
- **`multi_doc_synthesis` (`n=16`):** Base `12.50%` -> **Champion `31.25%` (`2.5x` Base)**.
- **`multi_doc_temporal_supersede` (`n=24`):** quote fabrication drops `2.2x` from `45.83%` to `20.83%`.

Exact two-sided McNemar tests (`n=360` pooled, `seed=42`, keyed by `(split, problem_id, idx)`):
- **Champion vs Base (`nothink`):** Strict `+103/-11` (`p = 6.92e-20`), Quote Fabrication `+9/-112` (`p = 9.23e-24`).
- **SFT vs Base (`nothink`):** Strict `+97/-8` (`p = 1.50e-20`), Quote Fabrication `+11/-105` (`p = 2.11e-20`).
- **Champion vs SFT (`nothink`):** Quote Fabrication **`+4/-13` (`p = 0.04904`)**, Strict `+14/-11` (`p = 0.69`). (`Arm 2b` ablation vs SFT: Quote Fabrication `+8/-21`, `p = 0.02412`).
- **Arm 2a `ckpt-60` vs Base (`think 4096`):** Strict `+43/-24` (`p = 0.02712`).

### Limits

- **General sanity tradeoff:** `general_sanity_150` drops `-8.67 pp` from Base (`80.00%` to `71.33%`, SFT `73.33%`, Arm 2b `72.00%`), showing specialization toward concise JSON verification despite `164` UltraChat replay rows.
- **GRPO vs SFT strict gain:** Offline GRPO cuts quote fabrication significantly vs SFT (`p = 0.04904`), while pooled strict accuracy over SFT is not statistically significant (`+14/-11`, `p = 0.69`, 1 training seed per arm).
- **Hard multi-document synthesis:** `multi_doc_synthesis` reaches `31.25%` (`n=16`), leaving large room for multi-hop quote aggregation.
- **Uncapped `think` truncation:** At `max_tokens=4096`, pooled `think` truncation remains `19.72%` (`71/360` vs `22.5%` Base), seed-42 OOD `think` strict drops `59.58%` to `57.08%`, and `ckpt-90` trails `ckpt-60` in `think` mode (`58.89%` vs `63.33%` s42).

## 4. How to reproduce

All artifacts are public on Hugging Face and run token-free from a clean checkout:

- **Folded BF16 Champion (`Arm 2a ckpt-90`):** `https://huggingface.co/queelius/nemotron-3.5-lightning-groundcheck-grpo` (revision `768df9ea9f855b50a12ab5e49fba53013e5ce23a`)
- **Training datasets, Firecrawl corpus metadata, unseen eval splits, and scrubbed trajectories:** `https://huggingface.co/datasets/queelius/groundcheck-firecrawl-2026` (revision `12238fbbd007cc5e1167b72bea223fbdd97bce22`)
- **Interactive Quote-Span Inspector and writeup (HF Space, no login):** `https://huggingface.co/spaces/queelius/nemotron-groundcheck-arena` (revision `1dc5cde843b5961135ee656ac4ab7fc2261c1b24`)
- **Public fork (branch `work-nemotron`):** `https://github.com/queelius/halo/tree/work-nemotron`

### 100% tokenless standalone evaluation (`1x H200`, zero API keys)

Verified verbatim on a fresh `1x H200` with zero volume mount and `HF_TOKEN`, `FIRECRAWL_API_KEY`, and `NEBIUS_API_KEY` all unset (`exit 0`, `6.13` min cold start including 63 GB unauthenticated HF pull and auto-launched vLLM, `15.62s` for all 120 items: `70.00%` strict, `14.17%` fab, `89.17%` verdict, `116.9` avg tok):

```bash
python -m groundcheck.eval \
  --model queelius/nemotron-3.5-lightning-groundcheck-grpo \
  --split eval_fresh_live \
  --mode nothink \
  --seed 42 \
  --output /tmp/groundcheck_repro.json
```

Pass `--split all --seeds 42,137,2026 --mode both` from the submission checkout to reproduce the full 360-item 3-seed headline for both Champion and Base, or `--live-firecrawl URL --claim "CLAIM"` (with `FIRECRAWL_API_KEY`) to verify any live web page.

### Token-free 2-command AWS scratch retrain (`1x H200`, writes under `/tmp/groundcheck_outputs/...`)

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py groundcheck/configs/sft_aws_retrain.yaml --report_to=none \
  && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py groundcheck/configs/offline_grpo_aws_retrain.yaml --report_to=none
```

## 5. Third-party materials and AI disclosure

- **Base model:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`), under the NVIDIA Open Model License.
- **Training framework:** `whitecircle/halo` (`competition` branch, commit `d18283633f241412d888c2d9a3c3858698be38bd`, Halo 1.3.0 Docker images).
- **Live web corpus & teacher:** Public Nov-Dec 2026 technical docs scraped via Firecrawl v2 (`140` pages, `50` hosts) and verified teacher traces synthesized via Nebius Token Factory (`nvidia/Nemotron-3-Ultra-550b-a55b`).
- **General replay slice:** `164` rows from MIT-licensed UltraChat (`HuggingFaceH4/ultrachat_200k`).
- **AI-assistance disclosure:** Developed by Alexander Richard Towell (`@queelius`) with multi-agent AI coding assistants (Antigravity CLI swarm with Gemini and Claude models) helping with code, tests, data pipelines, and editing under the author's direction and review.

## 6. Platforms used

| Platform | What we used it for | Usage and cost |
|---|---|---|
| Firecrawl | Core post-cutoff corpus ingestion (`v2/search` and `v2/scrape`) across `140` Nov-Dec 2026 technical pages on `50` strictly disjoint hosts (`29` train / `13` OOD / `8` fresh), plus `--live-firecrawl` CLI inference mode, entered in `partner_tracks: ["firecrawl", "nebius"]`. | `185` credits (`14` Stage 0 + `171` Stage 1 of `11,000` grant). |
| Nebius Token Factory | Teacher synthesis and pilot probing (`nvidia/Nemotron-3-Ultra-550b-a55b` `nothink`) generating 100% deterministically verified grounded traces across all 4 regimes, entered in `partner_tracks: ["firecrawl", "nebius"]`. | `$3.38` USD (`$0.06` Stage 0 5-model probe + `$3.32` Stage 1 synthesis of `$100` grant). |
| Modal | Serverless `1x H200` GPU compute (`groundcheck/modal/run_modal_nemotron.py`) for Stage 0 feasibility, SFT, Offline GRPO, dual-mode evals, and Stage 3 tokenless standalone repro. *(Disclosed transparently, NOT entered in `partner_tracks` on this branch to stay disjoint from our separate `ft-meta` submission.)* | `$16.27` USD total (`$1.25` Stage 0 + `$14.52` Stage 2 + `$0.50` Stage 3 CPU upload & `6.13` min tokenless repro). |
| HuggingFace | Public hosting of the folded BF16 champion (`queelius/nemotron-3.5-lightning-groundcheck-grpo`), corpus/datasets/trajectories (`queelius/groundcheck-firecrawl-2026`), and static no-login Quote-Span Inspector Space (`queelius/nemotron-groundcheck-arena`). | Public Hub repos and static Space (`$0` paid HF Jobs GPU spend). |
