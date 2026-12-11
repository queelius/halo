"""Seeded GPT-OSS generation and token-level Harmony channel accounting."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from urllib.error import URLError
from urllib.request import Request, urlopen

MODEL_ID = "unsloth/gpt-oss-20b-BF16"
MODEL_REVISION = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
CHAMPION_ID = "queelius/gpt-oss-20b-self-harmony-mirage"
CHAMPION_REVISION = "a5b7060dd0cd8540fee989e9270ea209d8d5b3cb"
# A Hub model listed here loads its weights and tokenizer at this commit; a local checkpoint has no revision.
PINNED_REVISIONS = MappingProxyType({MODEL_ID: MODEL_REVISION, CHAMPION_ID: CHAMPION_REVISION})
CHAT_TEMPLATE = Path(__file__).resolve().parents[1] / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
MAX_MODEL_LEN = 6144
MAX_TOKENS = 3072
TEMPERATURE = 0.7
TOP_P = 0.95


@dataclass(frozen=True)
class Generation:
    content: str
    thinking: str
    thinking_tokens: int
    token_ids: tuple[int, ...]
    finish_reason: str
    raw_completion: str
    prompt_text: str | None

    @property
    def completion_tokens(self) -> int:
        return len(self.token_ids)


Generate = Callable[[list[dict[str, str]], int], Generation]


class HarmonyDecoder:
    """Read channel headers from the sampled tokens, including a channel cut off by the length cap."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.channel = tokenizer.convert_tokens_to_ids("<|channel|>")
        self.message = tokenizer.convert_tokens_to_ids("<|message|>")
        self.boundaries = {
            tokenizer.convert_tokens_to_ids(s) for s in ("<|start|>", "<|end|>", "<|return|>", "<|call|>")
        }

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def generation(self, ids: Sequence[int], finish: str, prompt_ids: Sequence[int] | None) -> Generation:
        buffers: dict[str, list[int]] = {"analysis": [], "final": []}
        header_start = None
        body = None
        for index, token in enumerate(ids):
            if token == self.channel:
                header_start, body = index + 1, None
            elif token in self.boundaries:
                header_start, body = None, None
            elif token == self.message and header_start is not None:
                name = self.decode(ids[header_start:index]).partition("<|constrain|>")[0]
                body, header_start = buffers.get(name), None
            elif body is not None:
                body.append(token)
        return Generation(
            content=self.decode(buffers["final"]),
            thinking=self.decode(buffers["analysis"]),
            thinking_tokens=len(buffers["analysis"]),
            token_ids=tuple(ids),
            finish_reason=finish,
            raw_completion=self.decode(ids),
            prompt_text=self.decode(prompt_ids) if prompt_ids is not None else None,
        )


def _vllm_response(data: dict, decoder: HarmonyDecoder) -> Generation:
    (choice,) = data["choices"]
    finish = choice["finish_reason"]
    if finish not in {"stop", "length"}:
        raise RuntimeError(f"vLLM returned finish_reason={finish!r}")
    ids = choice.get("token_ids")
    if ids is None:
        raise RuntimeError("vLLM did not return the requested sampled token IDs")
    if len(ids) != data["usage"]["completion_tokens"]:
        raise ValueError("Sampled token IDs do not match vLLM completion usage")
    return decoder.generation(ids, finish, data.get("prompt_token_ids"))


def _chat_completion(
    messages: list[dict[str, str]], seed: int, *, decoder: HarmonyDecoder, api_base: str, model: str, max_tokens: int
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
                "return_token_ids": True,
                "include_reasoning": True,
                "top_k": 0,
            }
        ).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        return _vllm_response(json.load(response), decoder)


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


def _build_serve_command(executable: str, model: str, port: int) -> list[str]:
    revision = PINNED_REVISIONS.get(model)
    return [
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
        str(MAX_MODEL_LEN),
        *(["--revision", revision, "--tokenizer-revision", revision] if revision else []),
    ]


@contextmanager
def _local_server(executable: str, model: str) -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    api_base = f"http://127.0.0.1:{port}/v1"
    process = subprocess.Popen(_build_serve_command(executable, model, port), start_new_session=True)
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


def _transformers_generator(model: str, max_tokens: int, decoder: HarmonyDecoder) -> Generate:
    import torch  # noqa: PLC0415 -- optional Transformers backend
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    tokenizer = decoder.tokenizer
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    network = AutoModelForCausalLM.from_pretrained(
        model,
        revision=PINNED_REVISIONS.get(model),
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    stops = network.generation_config.eos_token_id or tokenizer.eos_token_id
    stops = stops if isinstance(stops, list) else [stops]
    lock = Lock()

    def generate(messages: list[dict[str, str]], seed: int) -> Generation:
        with lock, torch.inference_mode(), torch.random.fork_rng(devices=[0] if device == "cuda:0" else []):
            torch.manual_seed(seed)
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
            ).to(device)
            prompt = inputs["input_ids"][0].tolist()
            if len(prompt) + max_tokens > MAX_MODEL_LEN:
                raise ValueError("Prompt and generation budget exceed the 6144-token serving context")
            output = network.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=True,
                top_k=0,
                temperature=TEMPERATURE,
                top_p=TOP_P,
            )[0, len(prompt) :].tolist()
            return decoder.generation(output, "stop" if output[-1] in stops else "length", prompt)

    return generate


@contextmanager
def generation_backend(
    model: str = MODEL_ID,
    api_base: str | None = None,
    max_tokens: int = MAX_TOKENS,
    backend: str = "auto",
) -> Iterator[Generate]:
    """Yield one seeded generator on the supplied server, the local vLLM image or Transformers."""
    if not 0 < max_tokens < MAX_MODEL_LEN:
        raise ValueError("max_tokens must be positive and smaller than the 6144-token context")
    if backend not in {"auto", "vllm", "transformers"} or (api_base and backend == "transformers"):
        raise ValueError("Choose a serving backend compatible with the API endpoint")
    from transformers import AutoTokenizer  # noqa: PLC0415 -- installed in serving images

    tokenizer = AutoTokenizer.from_pretrained(model, revision=PINNED_REVISIONS.get(model))
    tokenizer.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
    decoder = HarmonyDecoder(tokenizer)
    chat = partial(_chat_completion, model=model, max_tokens=max_tokens, decoder=decoder)
    if api_base:
        yield partial(chat, api_base=api_base)
    elif backend != "transformers" and (executable := shutil.which("vllm")):
        with _local_server(executable, model) as base:
            yield partial(chat, api_base=base)
    elif backend == "vllm":
        raise RuntimeError(
            "backend 'vllm' found no vllm executable on PATH: run inside the Halo vLLM image, "
            "or pass --backend transformers for the Transformers generator"
        )
    else:
        yield _transformers_generator(model, max_tokens, decoder)
