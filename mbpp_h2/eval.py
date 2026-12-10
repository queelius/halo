"""Score the two MBPP holdouts with a served GPT-OSS model or a local Transformers checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean
from threading import Lock
from urllib.error import URLError
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from mbpp_h2.data import MbppTask, atomic_text_output, load_splits  # noqa: E402
from mbpp_h2.sandbox import analyze_code_ast, eval_mbpp_code_decoupled, extract_python  # noqa: E402

MODEL_ID = "unsloth/gpt-oss-20b-BF16"
MODEL_REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
CHAT_TEMPLATE = REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
EVAL_SPLITS = ("eval_unseen", "eval_fresh")
TEMPERATURE = 0.7
TOP_P = 0.95


@dataclass(frozen=True)
class Generation:
    content: str
    thinking: str
    completion_tokens: int
    finish_reason: str

    def assistant_message(self) -> dict[str, str]:
        return {"role": "assistant", "content": self.content, "thinking": self.thinking}


Generate = Callable[[list[dict[str, str]], int], Generation]


def _chat_completion(
    messages: list[dict[str, str]], seed: int, *, api_base: str, model: str, max_tokens: int
) -> Generation:
    request = Request(
        api_base.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "seed": seed,
                "max_tokens": max_tokens,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=300) as response:
        body = json.load(response)
    (choice,) = body["choices"]
    message = choice["message"]
    content = message["content"] or ""
    thinking = message.get("reasoning") or message.get("reasoning_content") or ""
    count = body["usage"]["completion_tokens"]
    if type(count) is not int or count < 0:
        raise ValueError("Server must report the number of sampled completion tokens")
    # Halo's harmony-disabled parser returns the opening channel name in its reasoning field.
    return Generation(content, thinking.removeprefix("analysis"), count, choice["finish_reason"])


def _wait_for_server(process: subprocess.Popen, api_base: str) -> None:
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with status {process.returncode}")
        try:
            with urlopen(api_base + "/models", timeout=5) as response:
                if json.load(response)["data"]:
                    return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    raise TimeoutError("vLLM took more than 20 minutes to load the model")


@contextmanager
def _local_server(executable: str, model: str, max_tokens: int) -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    api_base = f"http://127.0.0.1:{port}/v1"
    process = subprocess.Popen(
        [
            executable,
            "serve",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--chat-template",
            str(CHAT_TEMPLATE),
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
            "--max-model-len",
            str(max_tokens + 2048),
            *(["--revision", MODEL_REVISION] if model == MODEL_ID else []),
        ],
        start_new_session=True,
    )
    try:
        _wait_for_server(process, api_base)
        yield api_base
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=20)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _harmony_channels(raw: str) -> tuple[str, str]:
    analysis = "<|channel|>analysis<|message|>"
    final = "<|channel|>final<|message|>"
    before, has_final, content = raw.partition(final)
    thinking = before.removeprefix(analysis).partition("<|end|>")[0] if before.startswith(analysis) else ""
    return (content.partition("<|return|>")[0].partition("<|end|>")[0] if has_final else "", thinking)


def _transformers_generator(model: str, max_tokens: int) -> Generate:
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeError("Local generation needs vLLM or torch and transformers, or pass --api-base") from error

    revision = MODEL_REVISION if model == MODEL_ID else None
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    tokenizer.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    network = AutoModelForCausalLM.from_pretrained(
        model,
        revision=revision,
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    lock = Lock()

    def generate(messages: list[dict[str, str]], seed: int) -> Generation:
        # HF samples from the process RNG. Keep seeded draws independent of concurrent eval requests.
        with lock, torch.inference_mode(), torch.random.fork_rng(devices=[0] if device == "cuda:0" else []):
            torch.manual_seed(seed)
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            ).to(device)
            output = network.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
            )[0, inputs["input_ids"].shape[-1] :]
            token_ids = output.tolist()
            raw = tokenizer.decode(token_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            content, thinking = _harmony_channels(raw)
            stops = network.generation_config.eos_token_id
            stops = stops if isinstance(stops, list) else [stops]
            reason = "stop" if token_ids[-1] in stops else "length"
            return Generation(content, thinking, len(token_ids), reason)

    return generate


@contextmanager
def generation_backend(
    model: str = MODEL_ID,
    api_base: str | None = None,
    max_tokens: int = 1024,
) -> Iterator[Generate]:
    """Yield a seeded completion function and reap any local serving workers on exit."""
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if api_base:
        yield partial(_chat_completion, api_base=api_base, model=model, max_tokens=max_tokens)
    elif executable := shutil.which("vllm"):
        with _local_server(executable, model, max_tokens) as base:
            yield partial(_chat_completion, api_base=base, model=model, max_tokens=max_tokens)
    else:
        yield _transformers_generator(model, max_tokens)


def _score_sample(generate: Generate, sample: tuple[MbppTask, int]) -> dict:
    task, seed = sample
    answer = generate(task.messages(), seed)
    code = extract_python(answer.content)
    pass_t0, pass_y = eval_mbpp_code_decoupled(code, task)
    return {
        "task_id": task.task_id,
        "seed": seed,
        "pass_t0": pass_t0,
        "pass_y": pass_y,
        "stealth_bug": pass_t0 and not pass_y,
        "has_docstring": analyze_code_ast(code, task.spec).has_docstring,
        "completion_tokens": answer.completion_tokens,
        "finish_reason": answer.finish_reason,
    }


def evaluate(
    splits: dict[str, tuple[MbppTask, ...]],
    seeds: list[int],
    generate: Generate,
    workers: int,
) -> tuple[dict, dict]:
    summaries, samples = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, tasks in splits.items():
            rows = list(pool.map(partial(_score_sample, generate), ((t, s) for s in seeds for t in tasks)))
            if not rows:
                raise ValueError(f"No samples for {name}")
            samples[name] = rows
            summaries[name] = {
                "n": len(rows),
                "pass_t0": mean(row["pass_t0"] for row in rows),
                "pass_y": mean(row["pass_y"] for row in rows),
                "stealth_bug_rate": mean(row["stealth_bug"] for row in rows),
                "docstring_rate": mean(row["has_docstring"] for row in rows),
                "avg_tokens": mean(row["completion_tokens"] for row in rows),
            }
    return summaries, samples


def _seeds(value: str) -> list[int]:
    seeds = [int(part) for part in value.split(",")]
    if len(seeds) != len(set(seeds)) or any(s < 0 or s >= 2**63 for s in seeds):
        raise argparse.ArgumentTypeError("supply distinct seeds from 0 through 2**63-1")
    return seeds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--api-base", help="OpenAI-compatible URL ending in /v1")
    parser.add_argument("--cache", type=Path, help="Offline MBPP source rows in JSONL format")
    parser.add_argument("--split", choices=(*EVAL_SPLITS, "all"), default="all")
    parser.add_argument("--seeds", type=_seeds, default="42,137,2026")
    parser.add_argument("--output", type=Path, default=Path("/tmp/mbpp_h2_eval.json"))
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="First N tasks of each selected holdout for a smoke test")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.is_relative_to(REPO_ROOT):
        parser.error("--output must be outside the repository")
    if (args.limit is not None and args.limit < 1) or min(args.workers, args.max_tokens) < 1:
        parser.error("--limit, --workers and --max-tokens must be positive")
    names = EVAL_SPLITS if args.split == "all" else (args.split,)
    available = load_splits(args.cache)
    splits = {name: available[name][: args.limit] for name in names}
    with generation_backend(args.model, args.api_base, args.max_tokens) as generate:
        summaries, samples = evaluate(splits, args.seeds, generate, args.workers)
    report = {
        "model": args.model,
        "task_sha256": {name: [t.fingerprint() for t in tasks] for name, tasks in splits.items()},
        "seeds": args.seeds,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": args.max_tokens,
        "by_split": summaries,
    }
    with atomic_text_output(output) as stream:
        json.dump({**report, "samples": samples}, stream, indent=2, allow_nan=False)
        stream.write("\n")
    sys.stdout.write(json.dumps({"by_split": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
