"""Run both published models on blinded release questions via a local vLLM server."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from groundcheck.eval import (
    CHAMPION_MODEL,
    DEFAULT_MODEL,
    PINNED_MODEL_REVISIONS,
    _call_chat_completion,
    _find_free_port,
    _wait_vllm_healthy,
)
from groundcheck.prompts import build_messages
from groundcheck.reference_eval import predict
from groundcheck.references import messages, passages

EXPECTED = "e9dcbd00bc125d1e4eb25b124227e610eac5b84161606883883abd96804a5b00"


def load_inputs(file: Path) -> list[dict]:
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != EXPECTED:
        raise ValueError("Unregistered prompts")
    data = json.loads(raw)
    if (
        len({q["id"] for q in data}) != len(data)
        or len(data) != 1128
        or any(set(q) != {"id", "claim", "docs"} for q in data)
    ):
        raise ValueError("Bad schema")
    return data


def query(q: dict, mode: str, model: str, base: str) -> dict:
    if mode == "direct":
        reply = _call_chat_completion(
            base,
            model,
            build_messages(q),
            max_tokens=1024,
            temperature=0.0,
            seed=42,
            enable_thinking=False,
        )
    elif mode == "references":
        reply = predict(q["claim"], q["docs"], api_base=base, model=model, seed=42, reverse=False)
    else:
        raise ValueError(mode)
    if reply["finish_reason"] not in ("stop", "length"):
        raise ValueError("Request incomplete")
    # Save the final answer only. No hidden reasoning data.
    reply.pop("reasoning_content", None)
    return dict(id=q["id"], **reply)


def token_digests(folder: Path, questions: list[dict]) -> list[str]:
    from transformers import AutoTokenizer  # noqa: PLC0415  # GPU-only dependencies.

    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    out = []
    maximum = 0
    for q in questions:
        for msgs in (build_messages(q), messages(q["claim"], passages(q["docs"]))):
            ids = tokenizer.apply_chat_template(msgs, enable_thinking=False, tokenize=True, add_generation_prompt=True)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            if type(ids[0]) is list:
                (ids,) = ids
            maximum = max(maximum, len(ids))
            out.append(sha256(json.dumps(ids).encode()).hexdigest())
    if maximum + 1024 > 4096:
        raise ValueError("Insufficient context")
    print("longest prompt", maximum, flush=True)  # noqa: T201
    return out


def serve(
    folder: Path,
    model: str,
    outdir: Path,
    questions: list[dict],
    workers: int,
    arm: str,
) -> dict:
    port = _find_free_port()
    address = f"http://127.0.0.1:{port}/v1"
    settings = [
        "--gpu-memory-utilization",
        "0.93",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        str(workers),
        "--mamba-ssm-cache-dtype",
        "float32",
        "--reasoning-parser",
        "nemotron_v3",
        "--enable-prefix-caching",
    ]
    cmd = [
        "vllm",
        "serve",
        str(folder),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--served-model-name",
        model,
        *settings,
    ]
    start = monotonic()
    proc = subprocess.Popen(cmd, start_new_session=True)
    details = {"model": model, "settings": settings}
    try:
        _wait_vllm_healthy(port, proc, timeout_s=1100)
        details["load_seconds"] = monotonic() - start
        for mode in ("direct", "references"):
            print("Phase", arm, mode, flush=True)  # noqa: T201
            path = outdir / (arm + "_" + mode + ".jsonl")
            before = monotonic()

            def score(q: dict, m: str = mode) -> dict:
                return query(q, m, model, address)

            with path.open("x") as dst, ThreadPoolExecutor(max_workers=workers) as pool:
                for i, row in enumerate(pool.map(score, questions), 1):
                    dst.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if i % 50 == 0 or i == len(questions):
                        dst.flush()
                        print(f"Progress {i}/{len(questions)}", flush=True)  # noqa: T201
            details[mode] = {
                "seconds": monotonic() - before,
                "sha256": sha256(path.read_bytes()).hexdigest(),
            }
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=60)
    return details


def check_shards(folder: Path, index: dict) -> dict:
    """Check file extents and actual per-shard keys against the index.

    Some released indices estimate bytes assuming a different tensor dtype.
    Read the safetensors headers directly to avoid confusing that estimate with
    a partial download. Each listed shard must match its full tensor inventory.
    """
    files = sorted(set(index["weight_map"].values()))
    if not files:
        raise ValueError("No shards")
    total = payload = 0
    for name in files:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("Invalid shard name")
        path = folder / name
        size = path.stat().st_size
        with path.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n <= 0 or n > 100_000_000 or 8 + n >= size:
                raise ValueError("Truncated safetensors header")
            headers = json.loads(f.read(n))
        headers.pop("__metadata__", None)
        if headers.keys() != {k for k, v in index["weight_map"].items() if v == name}:
            raise ValueError("Mismatched tensor inventory")
        offset = 0
        for left, right in sorted(r["data_offsets"] for r in headers.values()):
            if left != offset or right < left:
                raise ValueError("Inconsistent tensor offsets")
            offset = right
        if 8 + n + offset != size:
            raise ValueError("Truncated weights")
        total += size
        payload += offset
    return {
        "shards": len(files),
        "bytes": total,
        "tensor_bytes": payload,
        "index_claim": index.get("metadata", {}).get("total_size"),
    }


def references():
    return {
        key: {"repo": model, "revision": PINNED_MODEL_REVISIONS[model]}
        for key, model in (("base", DEFAULT_MODEL), ("trained", CHAMPION_MODEL))
    }


def locate(spec, online=False):
    from huggingface_hub import snapshot_download  # noqa: PLC0415  # GPU-only dependencies.

    folder = Path(
        snapshot_download(
            spec["repo"],
            revision=spec["revision"],
            allow_patterns=[
                "*.json",
                "*.jinja",
                "*.model",
                "model*.safetensors",
                "tokenizer.*",
            ],
            ignore_patterns=["*/*"],
            token=False,
            max_workers=4,
            local_files_only=not online,
        )
    )
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    if folder.name != spec["revision"]:
        raise ValueError("Wrong frozen revision")
    return folder, {"repo": spec["repo"], "rev": folder.name, **check_shards(folder, index)}


def main() -> None:

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--token-check", action="store_true")
    options = ap.parse_args()
    questions = load_inputs(Path("prompts.json"))
    pair = references()
    meta = {
        "versions": {p: version(p) for p in ("vllm", "transformers", "torch")},
        "device": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv",
            ],
            text=True,
        ),
        "prompt_sha256": EXPECTED,
        "workers": options.workers,
        "models": {},
    }
    root = Path("results")
    root.mkdir(exist_ok=True)
    print(meta, flush=True)  # noqa: T201
    keys = None
    for side in ("base", "trained"):
        folder, info = locate(pair[side], online=options.download)
        tokens = token_digests(folder, questions)
        if keys is None:
            keys = tokens
        if keys != tokens:
            raise ValueError("Rendered tokens differ")
        meta["token_hash"] = sha256(json.dumps(tokens).encode()).hexdigest()
        meta["models"][side] = {"info": info}
        if not options.token_check:
            meta["models"][side].update(serve(folder, pair[side]["repo"], root, questions, options.workers, side))
        (root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
