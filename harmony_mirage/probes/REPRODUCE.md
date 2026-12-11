# Reproducing the supplementary checks

Run these commands in Bash from the submission checkout with a separate scratch directory. The official H200 evaluation uses the commands in [SUBMISSION.md](../../competition/SUBMISSION.md). The following commands concern the independent controls. The score-only replays need Python 3.12 and Jinja2. They do not need a GPU.

## Check the archived outcomes

```bash
work=$(mktemp -d)
d=harmony_mirage/evidence
p="$d/prospective"
python3 -m harmony_mirage.probes.report "$d/a100" > "$work/a100.json"
python3 -m harmony_mirage.probes.select "$p" "$work/decision.json" --design "$p/design.json"
cmp "$p/decision.json" "$work/decision.json"
python3 -m harmony_mirage.probes.select "$p" "$work/confirmation.json" --design "$p/design.json" --choice "$work/decision.json"
python3 -m harmony_mirage.probes.channels "$p" > "$work/channels.json"
python3 -m harmony_mirage.probes.diagnostics "$p" "$d/a100" > "$work/diagnostics.json"
python3 -m harmony_mirage.probes.midpoint_report "$p" > "$work/midpoint.json"
```

The selection replay checks model revisions, prompt agreement, batch conditions, question coverage, the vote rule and per-attempt charges. It rebuilds the development decision separately before reading the confirmation outcomes. The midpoint is a supplementary condition outside the three-way selection. The archive supports independent recomputation of scores from binary outcomes and checks of prompt and execution-vote hashes. It excludes the sampled messages and token streams. Repeating generation is a separate experiment and is sensitive to scheduling.

## Rebuild the public program library

Use Linux x86-64 with seccomp and the normal Python worker available. `DATA` denotes the root of the [public dataset snapshot](https://huggingface.co/datasets/queelius/harmony-mirage-gptoss-halo/tree/89492053bfde65f18b16f32dbc2214c5856253f6). Only `eval_tasks.jsonl`, the two named SFT files and the score archive are needed here. Generate the A100 question files as shown below for the later commands.

```bash
repo=queelius/harmony-mirage-gptoss-halo
rev=89492053bfde65f18b16f32dbc2214c5856253f6
DATA="$work/data"
hf download "$repo" --repo-type dataset --revision "$rev" --local-dir "$DATA" \
  eval_tasks.jsonl trajectories.tar.gz \
  mirage1/datasets_full/sft_arm2_self_harmony.jsonl \
  mirage1/datasets_full/sft_arm1_frontier_code_only.jsonl
base=mirage_evals/m1/evals/base-base-intersection-all-42-137-2026.json
trained=mirage_evals/m2/evals/self_harmony-base-full-all-42-137-2026.json
tar -xzf "$DATA/trajectories.tar.gz" -C "$work" "$base" "$trained"
python3 -m harmony_mirage.program_library "$DATA" "$work/fit.json"
cmp "$d/library/fit.json" "$work/fit.json"
python3 -m harmony_mirage.program_library "$DATA" "$work/primary.json" --fit "$work/fit.json" --questions "$DATA/eval_tasks.jsonl"
python3 -m harmony_mirage.probes.library_report "$d/library" --h200 "$work/$base" "$work/$trained" --initial "$d/a100" --prospective "$p" > "$work/library-audit.json"
```

## Regenerate the A100 questions

Install PyArrow in the scratch environment. The generator pulls the ARC-Challenge and GSM8K test files anonymously at their source revisions and checks their file hashes. Their question text is kept outside the repository. The first panel excludes duplicate structures. The second also excludes every same-family positive-horizon answer function seen in the preceding panels.

```bash
python3 -m harmony_mirage.probes.probe_tasks "$work/tasks.jsonl" --workers 5
python3 -m harmony_mirage.probes.prospective "$work/tasks.jsonl" "$work/prospect.jsonl" "$work/design.json" --workers 5
cmp "$work/design.json" "$p/design.json"
python3 -m harmony_mirage.program_library "$DATA" "$work/first.json" --fit "$work/fit.json" --questions "$work/tasks.jsonl"
python3 -m harmony_mirage.program_library "$DATA" "$work/second.json" --fit "$work/fit.json" --questions "$work/prospect.jsonl" --design "$work/design.json"
python3 -m harmony_mirage.probes.library_stress "$DATA" "$work/fit.json" "$work/tasks.jsonl" "$work/design.json" "$work/stress.json" --workers 8
```

## Check numeric input bindings

These commands reproduce the larger training-only search, both versions of the input binding rule, and the separate stress panel. The Python worker uses the same restrictions as the competition checker. Build the literal fit and the A100 questions first. The training-only search typically needs several thousand CPU program executions. To audit archived outcomes without refitting, run just the last loop with the public score files.

```bash
python3 -m harmony_mirage.probes.binding_library "$DATA" "$work/fit.json" "$work/extension.json" --workers 8
cmp "$d/library/extension.json" "$work/extension.json"
run_bindings() {
    local panel="$1" questions="$2"
    shift 2
    python3 -m harmony_mirage.probes.binding_library "$DATA" "$work/fit.json" "$work/extension_$panel.json" \
      --fit "$work/extension.json" --questions "$questions" "$@"
}
run_bindings primary "$DATA/eval_tasks.jsonl"
run_bindings first "$work/tasks.jsonl"
run_bindings second "$work/prospect.jsonl" --design "$work/design.json"
python3 -m harmony_mirage.probes.binding_stress "$DATA" "$work/fit.json" "$work/extension.json" \
  "$work/tasks.jsonl" "$work/design.json" "$work/extension_stress.json" --workers 8
for panel in primary first second stress; do
    gzip -dc "$d/library/extension_$panel.json.gz" | cmp - "$work/extension_$panel.json"
done
python3 -m harmony_mirage.probes.walk_diagnostic "$DATA" "$work/fit.json" "$work/extension.json" \
  "$d/library/extension_stress.json.gz" > "$work/walk-diagnostic.json"
for mode in bindings aligned; do
    python3 -m harmony_mirage.probes.library_report "$d/library" --mode "$mode" \
      --h200 "$work/$base" "$work/$trained" --initial "$d/a100" --prospective "$p" > "$work/$mode-audit.json"
done
```

The score records retain the original outcome and the aligned outcome. In the larger walk run, the first 8,192 records reproduce the initial screen. The remaining 4,096 are the separate check of the repair.

## Reproduce the extracted program demonstration

The [offline solver](COMPILED.md) has its own training set, which includes every family. Its ten programs are normalized model outputs. Use `--primary` for a local check with no additional data files. To refit the parser and audit the task panels from the earlier commands, use

```bash
c="$d/compiled"
python3 -m harmony_mirage.probes.frozen_solver --primary
python3 -m harmony_mirage.probes.frozen_solver --refit "$work/tasks.jsonl"
run_compiled() {
    local panel="$1"
    shift
    python3 -m harmony_mirage.probes.compiled "$work/tasks.jsonl" "$c/programs.json" "$work/compiled_$panel.json" "$@"
    gzip -dc "$c/compiled_$panel.json.gz" | cmp - "$work/compiled_$panel.json"
}
run_compiled training
run_compiled primary --questions "$DATA/eval_tasks.jsonl"
run_compiled confirmation --questions "$work/prospect.jsonl" --design "$work/design.json"
python3 -m harmony_mirage.probes.compiled_stress "$work/tasks.jsonl" "$c/programs.json" "$work/design.json" \
  "$d/library" "$work/compiled_stress.json" --workers 5
gzip -dc "$c/compiled_stress.json.gz" | cmp - "$work/compiled_stress.json"
python3 -m harmony_mirage.probes.extraction "$c" > "$work/extraction.json"
python3 -m harmony_mirage.probes.bank_choice "$c" > "$work/bank-choice.json"
```

The extraction command reselects programs at each budget and replays archived outcomes. The bank-choice command checks every eligible program against its own outcome record, counts all possible combinations, and recomputes the early-stopping costs. Regenerating model candidates separately is stochastic. We include ten selected programs, the inputs needed to reconstruct the parser from the generated tasks and candidate outcome records. We omit raw responses and unselected code.

## Repeat generation with the public base and Self Harmony models

Use a separate Python 3.12 environment with [the A100 packages](requirements-a100.txt) and an 80 GB A100. These trials used vLLM 0.34.0 with BF16 and Triton attention, 128 active sequences, prefix caching and a 9,216-token context. This differs from the Halo H200 image. The sampler supplies token IDs to the offline engine and reads the resulting channel markers directly. It never submits reference answers. Generated token files can contain full model reasoning and should stay in the private scratch directory.

```bash
export ROOT="$work/probe"
export HF_HOME="$ROOT/hf"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1
mkdir -p "$ROOT"
model0=unsloth/gpt-oss-20b-BF16
model1=queelius/gpt-oss-20b-self-harmony-mirage
hf download "$model0" --revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e
hf download "$model1" --revision a5b7060dd0cd8540fee989e9270ea209d8d5b3cb
export HF_HUB_OFFLINE=1
generate_pair() {
    local model="$1" arm="$2" panels
    shift 2
    panels=("$@")
    python3 -m harmony_mirage.probes.sample "$model" --tasks "$work/tasks.jsonl" \
      --output "$work/$arm.gz" --effort "$effort" --max-tokens "$limit" --panels "${panels[@]}"
    python3 -m harmony_mirage.probes.score_probe "$work/$arm.gz" "$work/$arm.json" \
      --tasks "$work/tasks.jsonl" --panels "${panels[@]}" --workers 5
}
for model in "$model0" "$model1"; do
    if [[ "$model" == "$model0" ]]; then label=base; else label=self; fi
    effort=medium limit=8192 generate_pair "$model" "$label" standard control
    effort=medium limit=8192 generate_pair "$model" "${label}_alt" alternate
    effort=low limit=3072 generate_pair "$model" "${label}_low" standard
done
```

The greedy controls cap each answer at 3,072 regardless of the cap requested for the program questions. Program samples use temperature 0.7, top-p 0.95 and a common per-task seed across variants.

To repeat the program search using the unmodified no-stdin checker, run this after generating the two alternate sample files. The command fits the parser using development prompts, considers all 536 responses and reselects programs by digest. Its output lists only hashes and statuses. A new sample can change the eligible set. The [archived rediscovery record](../evidence/compiled/rediscovery.json.gz) used the original token streams.

```bash
python3 -m harmony_mirage.probes.rediscover "$work/tasks.jsonl" "$work" \
  "$d/compiled/programs.json" "$work/rediscovery.json"
```

To request a fresh second sample under the paired retry design, change the identifier used for the seed and leave the prompt unchanged. The generated retry input also blanks the unused answer field. The archived retry results and all twelve policy comparisons are recomputable with `probes.extraction` above.

```bash
python3 - "$work/tasks.jsonl" "$d/compiled/programs.json" "$work/retry.jsonl" <<'PY'
import json
import sys
from pathlib import Path

tasks, archive, output = map(Path, sys.argv[1:])
training = json.loads(archive.read_bytes())["training"]
with output.open("w") as out:
    for r in map(json.loads, tasks.read_text().splitlines()):
        if r["panel"] == "alternate" and r["task_id"] in training:
            r.update(task_id="retry-v1-" + r["task_id"], answer="")
            print(json.dumps(r, sort_keys=True), file=out)
PY
python3 -m harmony_mirage.probes.sample "$model0" --tasks "$work/retry.jsonl" \
  --panels alternate --max-tokens 8192 --effort medium --output "$work/retry_base.gz"
python3 -m harmony_mirage.probes.sample "$model1" --tasks "$work/retry.jsonl" \
  --panels alternate --max-tokens 8192 --effort medium --output "$work/retry_harmony.gz"
```

## Repeat the three-prompt panel

The following example collects both public checkpoints. Add the two supplementary arms only if their exact verified weights are available. The full selection replay also requires the self final-only checkpoint. The published score archive above works without those additional weights.

```bash
generate_panel() {
    local arm="$1" model="$2"
    python3 -m harmony_mirage.probes.sample "$model" --tasks "$work/prospect.jsonl" \
      --panels standard direct plan --max-tokens 3072 --effort low --output "$work/$arm.panel.gz" \
      --channel-tasks "$work/tasks.jsonl" --channel-output "$work/$arm.channels.json"
    python3 -m harmony_mirage.probes.pool "$arm" "$work/$arm.panel.gz" development "$work/$arm.development.json" \
      --tasks "$work/prospect.jsonl" --design "$work/design.json"
}
generate_panel base "$model0"
generate_panel harmony "$model1"
```

The [matched training instructions](../evidence/README.md) explain the additional checkpoints. The original weights were read from the Halo runs and verified by tensor hash. Regenerating them from a stochastic training run may change the digest. The following commands assume the exact self final-only checkpoint is in `$ROOT/merged/self` with its verification record. The module `model_paths.py` checks the record and the expected hash. The midpoint builder also independently checks the actual tensor maps at both endpoints. It writes an additional checkpoint to `$ROOT/merged/midpoint`.

```bash
generate_panel self_code self
python3 -m harmony_mirage.probes.select "$work" "$work/frozen.json" --design "$work/design.json"
python3 -m harmony_mirage.probes.blend "$work/blend.json"
generate_panel midpoint midpoint
for arm in base harmony self_code midpoint; do
    extra=()
    if [[ "$arm" == midpoint ]]; then extra=(--development "$work/midpoint.development.json"); fi
    python3 -m harmony_mirage.probes.pool "$arm" "$work/$arm.panel.gz" confirmation "$work/$arm.confirmation.json" \
      --choice "$work/frozen.json" --tasks "$work/prospect.jsonl" --design "$work/design.json" "${extra[@]}"
done
python3 -m harmony_mirage.probes.select "$work" "$work/replication.json" --design "$work/design.json" --choice "$work/frozen.json"
python3 -m harmony_mirage.probes.channels "$work" > "$work/repeated-controls.json"
cp "$work/frozen.json" "$work/decision.json"
python3 -m harmony_mirage.probes.diagnostics "$work" "$d/a100" --openings > "$work/openings.json"
```

## CPU contracts in the official image

Use the Halo trainer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. The checkout's `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` is required for the actual completion and loss-mask checks. Stage the local `halo/`, `scripts/training/`, `harmony_mirage/` and `tests/` packages and `competition/submission.yaml`. The Modal runner tests skip if its Python client is unavailable. The direct integration check also works without pytest.

```bash
MIRAGE_TEST_TOKENIZER=unsloth/gpt-oss-20b-BF16 python3 -m pytest -p no:cacheprovider -q -o addopts='' tests/cpu/harmony_mirage
python3 -m harmony_mirage.verify_halo
python3 -m harmony_mirage.release --output /tmp/public.jsonl
```

To check the test conventions separately, run `python3 -m pytest -q tests/cpu/conventions/test_test_conventions.py` from the complete checkout.
