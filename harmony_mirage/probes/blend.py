"""Build one prespecified midpoint of the two merged, prompt-matched self checkpoints."""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from harmony_mirage.inference import CHAMPION_ID

from . import progress
from .model_paths import REVISIONS, locate

INDEX = "model.safetensors.index.json"
NAME = "midpoint"
PARENTS = (CHAMPION_ID, "self")


def revision(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def tensor_sha256(t):
    import torch  # noqa: PLC0415

    return hashlib.sha256(memoryview(t.reshape(-1).view(torch.uint8).numpy())).hexdigest()


def average(left, right, block=2**21):
    """Compute the coordinatewise arithmetic mean in FP32, then round to the original dtype."""
    import torch  # noqa: PLC0415

    if left.dtype != right.dtype or left.shape != right.shape:
        raise ValueError("Mismatched parent tensor")
    stats = Counter(elements=left.numel())
    if torch.equal(left, right):
        stats["shared"] = left.numel()
        return left.clone(), stats
    if left.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Unexpected divergent dtype")
    out = torch.empty_like(left)
    views = [tensor.view(-1).split(block) for tensor in (left, right, out)]
    for a, b, target in zip(*views, strict=True):
        value = (a.float() + b.float()) * 0.5
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite midpoint")
        target.copy_(value)
        shared = int(torch.count_nonzero(a == b))
        stats["shared"] += shared
        stats["left_only"] += int(torch.count_nonzero(target == a)) - shared
        stats["right_only"] += int(torch.count_nonzero(target == b)) - shared
    stats["interior"] = stats["elements"] - stats["shared"] - stats["left_only"] - stats["right_only"]
    return out, stats


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def produce(parents, output, expected):
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415

    maps = [read(p / INDEX)["weight_map"] for p in parents]
    if maps[0].keys() != maps[1].keys() or not maps[0]:
        raise ValueError("Incompatible checkpoint inventories")
    output.mkdir(exist_ok=True, parents=True)
    if any(output.resolve() == p.resolve() for p in parents):
        raise ValueError("Refusing to overwrite parent weights")
    state = output.parent / (output.name + ".progress")
    state.mkdir(exist_ok=True)
    by_file = defaultdict(list)
    for key, file in maps[0].items():
        if Path(file).name != file or not file.endswith(".safetensors"):
            raise ValueError("Invalid weight shard")
        by_file[file].append(key)
    all_hashes = [{}, {}, {}]
    numbers = Counter()

    def load(index, key):
        with safe_open(parents[index] / maps[index][key], framework="pt") as f:
            return f.get_tensor(key)

    for i, (file, names) in enumerate(sorted(by_file.items()), 1):
        destination = output / file
        record = state / (file + ".json")
        if destination.is_file() and record.is_file():
            prior = read(record)
            if prior["sources"] != expected or set(prior["hashes"][2]) != set(names):
                raise ValueError("Mismatched prior midpoint")
            local, stats = prior["hashes"], Counter(prior["numbers"])
        else:
            weights = {}
            local = [{}, {}, {}]
            stats = Counter()
            for key in names:
                left = load(0, key)
                right = load(1, key)
                midpoint, observations = average(left, right)
                for d, value in zip(local, (left, right, midpoint), strict=True):
                    d[key] = tensor_sha256(value)
                weights[key] = midpoint
                stats.update(observations)
                del left, right, value, midpoint
            tmp = destination.with_suffix(".partial")
            save_file(weights, tmp, metadata={"format": "pt"})
            del weights
            tmp.replace(destination)
            atomic(record, {"sources": expected, "hashes": local, "numbers": stats})
        with safe_open(destination, framework="pt") as f:
            if set(f.keys()) != set(names) or any(tensor_sha256(f.get_tensor(k)) != local[2][k] for k in names):
                raise ValueError("Invalid saved weights")
        for hashes, chunk in zip(all_hashes, local, strict=True):
            hashes.update(chunk)
        numbers.update(stats)
        progress(f"::clab::progress {i}/{len(by_file)}")
    for name in (
        INDEX,
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ):
        shutil.copyfile(parents[0] / name, output / name)
    return {
        "case": NAME,
        "sources": expected,
        "parent_hashes": [revision(x) for x in all_hashes[:2]],
        "revision": revision(all_hashes[2]),
        "verified": len(all_hashes[2]),
        "probe": False,
        "issues": {},
        "counts": numbers,
    }


def main():
    import torch  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    target = Path(os.environ["ROOT"]) / "merged" / NAME
    expected = {p: REVISIONS[p] for p in PARENTS}
    with torch.inference_mode():
        stats = produce(tuple(locate(p) for p in PARENTS), target, expected)
    if stats["verified"] != 411 or stats["parent_hashes"][1] != expected["self"]:
        raise ValueError("Unverified midpoint")
    if stats["parent_hashes"][0] != "39ab111b09a9e7b621111164cd0b9ef4512c3581e463a5241cd49769d5087586":
        raise ValueError("Unverified champion")
    if stats["revision"] != REVISIONS[NAME]:
        raise ValueError("Unexpected midpoint digest")
    atomic(target / "verified.json", stats)
    atomic(args.output, stats)
    progress("Verified midpoint", stats["revision"])


if __name__ == "__main__":
    main()
