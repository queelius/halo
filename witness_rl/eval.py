"""Score held-out math, two-stage delegation, and English cloze completions."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from functools import partial
from pathlib import Path
from statistics import mean
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from witness_rl import MODEL_ID, PINNED_REVISIONS, PLACEMENTS, Placement
from witness_rl.ast_witness import verify_equations
from witness_rl.data import Item, format_prompt, format_writer_prompt, load_splits
from witness_rl.rewards import exact_match

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "jinja-templates/gemma4/gemma4-chat.jinja"
SPLITS = ("gsm8k", "svamp", "two_stage", "cloze")
Generator = Callable[[str, int], tuple[str, int]]


def _messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def _http_generate(
    api: str, model: str, max_tokens: int, temperature: float, prompt: str, seed: int
) -> tuple[str, int]:
    request = Request(
        f"{api}/chat/completions",
        headers={"Content-Type": "application/json"},
        data=json.dumps(
            {
                "model": model,
                "messages": _messages(prompt),
                "seed": seed,
                "temperature": temperature,
                "top_p": 1.0,
                "top_k": -1,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        ).encode(),
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read(2048).decode(errors="replace")
        raise RuntimeError(f"Chat completion failed (HTTP {exc.code}): {detail}") from exc
    text = result["choices"][0]["message"]["content"]
    tokens = result["usage"]["completion_tokens"]
    if not isinstance(text, str) or type(tokens) is not int or tokens < 0:
        raise ValueError("Expected text content and a nonnegative completion_tokens count from the server")
    return text, tokens


def _wait_ready(proc: subprocess.Popen, api: str, model: str, timeout: float = 900) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited before serving {model} (exit {proc.returncode})")
        try:
            with urlopen(f"{api}/models", timeout=3) as response:
                if any(row["id"] == model for row in json.load(response)["data"]):
                    return
        except (URLError, TimeoutError, ConnectionError):
            pass
        time.sleep(1)
    raise TimeoutError(f"vLLM did not serve {model} within {timeout:g} seconds")


@contextmanager
def _hf_backend(model: str, revision: str | None, max_tokens: int, temperature: float) -> Iterator[Generator]:
    try:
        import torch  # noqa: PLC0415
        from transformers import AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError("Local inference requires vllm or torch and transformers with Gemma 4 support") from exc

    from halo.model_loading.buffer_repair import apply_buffer_repairs  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
    template = TEMPLATE.read_text(encoding="utf-8")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lm = AutoModelForImageTextToText.from_pretrained(
        model,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": device},
    ).eval()
    apply_buffer_repairs(lm)  # Gemma's nonpersistent RoPE tables and embedding scale.

    def generate(prompt: str, seed: int) -> tuple[str, int]:
        text = tokenizer.apply_chat_template(
            _messages(prompt),
            chat_template=template,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
        kwargs = {"temperature": temperature, "top_p": 1.0, "top_k": 0} if temperature else {}
        torch.manual_seed(seed)
        with torch.inference_mode():
            output = lm.generate(**inputs, max_new_tokens=max_tokens, do_sample=bool(temperature), **kwargs)
        completion = output[0, inputs.input_ids.shape[1] :]
        return tokenizer.decode(completion, skip_special_tokens=True), completion.numel()

    try:
        yield generate
    finally:
        lm = None
        if device.type == "cuda":
            torch.cuda.empty_cache()


def resolve_revision(model: str, revision: str | None = None, api_base: str | None = None) -> str | None:
    """Return the Hub commit this process loads `model` at, or None where no commit applies.

    An explicit revision wins, then the pin of a model this experiment scored. Raises ValueError for a
    revision that cannot select the weights: those of a running server or of a local directory.
    """
    if api_base:
        fixed = "the server at api_base already loaded its weights"
    elif Path(model).is_dir():
        fixed = f"{model} is a local directory"
    else:
        return revision or PINNED_REVISIONS.get(model)
    if revision is not None:
        raise ValueError(f"A revision selects a Hub commit, and {fixed}. Drop the revision.")
    return None


@contextmanager
def backend(
    model: str = MODEL_ID,
    api_base: str | None = None,
    *,
    revision: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.7,
) -> Iterator[Generator]:
    """Yield seeded text generation and the backend's actual generated-token count."""
    if max_tokens <= 0 or not 0 <= temperature <= 2:
        raise ValueError("max_tokens must be positive and temperature must be in [0, 2]")
    revision = resolve_revision(model, revision, api_base)
    if api_base:
        api = api_base.rstrip("/")
        if not api.endswith("/v1"):
            api += "/v1"
        yield partial(_http_generate, api, model, max_tokens, temperature)
        return

    executable = shutil.which("vllm")
    if executable is None:
        with _hf_backend(model, revision, max_tokens, temperature) as generate:
            yield generate
        return

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    api = f"http://127.0.0.1:{port}/v1"
    cmd = [
        executable,
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--chat-template",
        str(TEMPLATE),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(max(4096, 3 * max_tokens)),
    ]
    if revision is not None:
        cmd += ["--revision", revision]
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        _wait_ready(proc, api, model)
        yield partial(_http_generate, api, model, max_tokens, temperature)
    finally:
        # Workers share the server's process group, including if startup was interrupted.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _score(item: Item, split: str, placement: Placement, seed: int, generate: Generator) -> dict:
    """Count two-stage audited exact matches only when both answers and both equation audits pass."""
    note = None
    writer_tokens = 0
    if split == "two_stage":
        note, writer_tokens = generate(format_writer_prompt(item, placement), seed)
    completion, reader_tokens = generate(format_prompt(item, placement, note=note), seed)
    # EXP-055 measured a top-token echo. Here the observable is the first generated nonspace character.
    record = {
        "id": item.id,
        "source": item.source,
        "seed": seed,
        "split": split,
        "completion": completion,
        "tokens": writer_tokens + reader_tokens,
        "tag_echo": completion.lstrip().startswith("<"),
    }
    if split == "cloze":
        # One complete word, allowing terminal punctuation and case variation.
        record["exact_match"] = completion.strip().rstrip(".!?").casefold() == item.answer.casefold()
    else:
        audit = verify_equations(completion)
        record["reader_audit"] = audit.to_dict()
        verified = audit.all_verified and not audit.no_equations
        n_slips = audit.n_slips
        if note is not None:
            writer_audit = verify_equations(note)
            record.update(
                writer_note=note,
                writer_tokens=writer_tokens,
                writer_audit=writer_audit.to_dict(),
                writer_exact_match=exact_match(note, item.stage1_answer) if item.stage1_answer is not None else None,
            )
            verified = verified and writer_audit.all_verified and record["writer_exact_match"] is True
            n_slips += writer_audit.n_slips
        correct = exact_match(completion, item.answer)
        record.update(exact_match=correct, ast_verified_exact=correct and verified, n_slips=n_slips)
    return record


def _summary(records: list[dict], cloze: bool) -> dict:
    accuracy = mean(row["exact_match"] for row in records)
    return {
        "n": len(records),
        "sources": sorted({row["source"] for row in records}),
        "exact_match": accuracy,
        "ast_verified_exact": None if cloze else mean(row["ast_verified_exact"] for row in records),
        "arithmetic_slip_rate": None if cloze else mean(row["n_slips"] > 0 for row in records),
        "tag_echo_rate": mean(row["tag_echo"] for row in records),
        "cloze_acc": accuracy if cloze else None,
        "avg_tokens": mean(row["tokens"] for row in records),
    }


def _seeds(value: str) -> list[int]:
    try:
        seeds = [int(piece) for piece in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if len(seeds) != len(set(seeds)) or any(seed < 0 or seed >= 2**31 for seed in seeds):
        raise argparse.ArgumentTypeError("seeds must be distinct and between 0 and 2147483647")
    return seeds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", help="Hub commit, branch or tag to load instead of the model's pinned commit")
    parser.add_argument("--api-base", help="OpenAI-compatible vLLM service URL")
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--placement", choices=PLACEMENTS, default="prepend")
    parser.add_argument("--seeds", type=_seeds, default="42,137,2026")
    parser.add_argument("--data-seed", type=int, default=42, help="Fixed item selection across all generation seeds")
    parser.add_argument("--svamp-source", choices=("auto", "hf", "synthetic"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("/tmp/witness_rl_eval.json"))
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--limit", type=int, help="Score only the first N items of each selected split")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output.is_relative_to(ROOT):
        parser.error("--output must be outside the repository")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    try:
        revision = resolve_revision(args.model, args.revision, args.api_base)
    except ValueError as exc:
        parser.error(str(exc))

    splits = load_splits(svamp_source=args.svamp_source, seed=args.data_seed)
    by_split = {}
    items = []
    with backend(
        args.model, args.api_base, revision=revision, max_tokens=args.max_tokens, temperature=args.temperature
    ) as generate:
        for split in SPLITS if args.split == "all" else (args.split,):
            records = [
                _score(item, split, args.placement, seed, generate)
                for item in splits[f"eval_{split}"][: args.limit]
                for seed in args.seeds
            ]
            by_split[split] = _summary(records, cloze=split == "cloze")
            items.extend(records)

    report = {
        "model": args.model,
        "model_revision": revision,
        "placement": args.placement,
        "seeds": args.seeds,
        "data_seed": args.data_seed,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "by_split": by_split,
        "items": items,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as file:
        try:
            json.dump(report, file, ensure_ascii=False, allow_nan=False)
            file.write("\n")
            file.close()
            os.replace(file.name, output)
        finally:
            Path(file.name).unlink(missing_ok=True)
    sys.stdout.write(json.dumps({"by_split": by_split}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
