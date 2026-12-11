"""Stream matched, fixed-prompt completions to restart-safe files for independent CPU replay."""

import argparse
import gzip
import hashlib
import json
import os
import signal
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm import __version__ as vllm_version
from vllm.sampling_params import RequestOutputKind

from harmony_mirage.inference import CHAT_TEMPLATE, TEMPERATURE, TOP_P

from . import progress
from .channels import capture
from .model_paths import REVISIONS, locate
from .probe_tasks import Task
from .render import DAY, encode, fingerprint

MAX_TOKENS = 8192
MAX_LEN = 9216


def sampling(task, max_tokens):
    greedy = task.panel == "control"
    return SamplingParams(
        temperature=0.0 if greedy else TEMPERATURE,
        top_p=1.0 if greedy else TOP_P,
        top_k=0,
        max_tokens=3072 if greedy else max_tokens,
        seed=task.sample_seed,
        detokenize=False,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )


def atomic(target, value):
    temp = target.with_suffix(".part")
    temp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    os.replace(temp, target)


def finish(*_args):
    raise SystemExit(75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=tuple(REVISIONS))
    parser.add_argument("--tasks", type=Path, default=Path("tasks.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("tokens.jsonl.gz"))
    parser.add_argument("--panels", nargs="+", default=["standard", "alternate", "control"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--channel-tasks", type=Path)
    parser.add_argument("--channel-output", type=Path, default=Path("channels.json"))
    parser.add_argument("--effort", choices=("medium", "low"), default="medium")
    parser.add_argument("--max-tokens", choices=(3072, MAX_TOKENS), type=int, default=MAX_TOKENS)
    parser.add_argument("--workers", type=int, default=128)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    begin = time.monotonic()
    signal.signal(signal.SIGTERM, finish)
    revision = REVISIONS[args.model]
    model = locate(args.model)
    if not (model / "model.safetensors.index.json").is_file():
        raise RuntimeError(f"Model not found at {model}")
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
    tasks = [Task(**json.loads(line)) for line in args.tasks.read_text().splitlines()]
    tasks = [t for t in tasks if t.panel in args.panels][: args.limit]
    identifiers = [f"{t.panel}-{t.task_id}" for t in tasks]
    if len(set(identifiers)) != len(tasks) or not tasks:
        raise ValueError("No sample tasks or repeated identifier")
    encoded = {uid: encode(t, tokenizer, args.effort) for uid, t in zip(identifiers, tasks, strict=True)}
    if max(map(len, encoded.values())) + args.max_tokens > MAX_LEN:
        raise ValueError("Not enough context for encoded prompts")
    metadata = {
        "model": args.model,
        "revision": revision,
        "date": DAY,
        "vllm": vllm_version,
        "prompt_digest": fingerprint(encoded),
        "max_len": MAX_LEN,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "eager": args.eager,
        "workers": args.workers,
        "template_sha256": hashlib.sha256(CHAT_TEMPLATE.read_bytes()).hexdigest(),
        "tasks_sha256": hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
    }
    ident = fingerprint(metadata)
    default = Path(os.environ["ROOT"]) / "progress" / ident
    state = Path(os.environ.get("CLAB_CHECKPOINT_DIR", default))
    try:
        state.mkdir(parents=True, exist_ok=True)
        atomic(state / "settings.json", metadata)
    except PermissionError:
        state = default
        state.mkdir(parents=True, exist_ok=True)
        atomic(state / "settings.json", metadata)
    progress("::clab::phase loading pinned weights", json.dumps(metadata))
    llm = LLM(
        model=str(model),
        dtype="bfloat16",
        max_model_len=MAX_LEN,
        gpu_memory_utilization=0.91,
        tensor_parallel_size=1,
        seed=271828,
        max_num_seqs=args.workers,
        max_num_batched_tokens=8192,
        enforce_eager=args.eager,
        attention_config={"backend": "TRITON_ATTN"},
        enable_prefix_caching=True,
    )
    engine = llm.llm_engine
    pending = set()
    for uid, t in zip(identifiers, tasks, strict=True):
        path = state / f"{uid}.json"
        if path.is_file():
            if json.loads(path.read_bytes())["run"] != ident:
                raise ValueError("Mismatched run in original checkpoint")
            continue
        request = {"prompt_token_ids": encoded[uid]}
        engine.add_request(uid, request, sampling(t, args.max_tokens))
        pending.add(uid)
    progress("::clab::phase generating", len(pending), "remaining")
    token_count = 0
    generated = time.monotonic()
    reported = generated
    while engine.has_unfinished_requests():
        for batch in engine.step():
            if not batch.finished:
                continue
            uid = batch.request_id
            (response,) = batch.outputs
            tokens = list(response.token_ids)
            if response.finish_reason not in {"stop", "length"} or not tokens:
                raise RuntimeError(f"Generation failed for {uid}: {response.finish_reason}")
            if list(batch.prompt_token_ids) != encoded[uid]:
                raise ValueError(f"Prompt changed for {uid}")
            atomic(
                state / f"{uid}.json",
                {
                    "run": ident,
                    "id": uid,
                    "prompt_sha256": fingerprint(encoded[uid]),
                    "prompt_tokens": len(encoded[uid]),
                    "tokens": tokens,
                    "finish": response.finish_reason,
                },
            )
            pending.remove(uid)
            token_count += len(tokens)
        now = time.monotonic()
        if now - reported > 45 or not pending:
            progress(f"::clab::progress {len(tasks) - len(pending)}/{len(tasks)}")
            progress(
                f"Completed outputs: {token_count} tokens, {token_count / (now - generated):.1f} tokens/s",
            )
            reported = now
    if pending:
        raise RuntimeError("Some requests have no completions")
    metadata.update(duration=time.monotonic() - begin, generated=time.monotonic() - generated)
    with gzip.open(args.output, "wt", compresslevel=3) as out:
        out.write(json.dumps(metadata) + "\n")
        for uid in identifiers:
            out.write((state / f"{uid}.json").read_text())
    progress(json.dumps(metadata))
    if args.channel_tasks:
        capture(engine, tokenizer, args.channel_tasks, args.channel_output, metadata)
    for uid in identifiers:
        (state / f"{uid}.json").unlink()
    (state / "settings.json").unlink()


if __name__ == "__main__":
    main()
