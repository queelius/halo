"""Read public Google Research MBPP and partition eligible problems by content and ID."""

import ast
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import astuple, dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

DATASET = "google-research-datasets/mbpp"
REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
SPLIT_SIZES = (("train_grpo", 200), ("eval_unseen", 150), ("eval_fresh", 100), ("null_specs", 4))


@contextmanager
def atomic_text_output(destination: Path):
    """Publish a completed text file by replacing it on the destination filesystem."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        path = Path(staging) / destination.name
        with path.open("w", encoding="utf-8") as stream:
            yield stream
        os.replace(path, destination)


@dataclass(frozen=True)
class MbppTask:
    task_id: int
    spec: str
    tests: tuple[str, ...]
    setup: str = ""

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(astuple(self), ensure_ascii=False).encode()).hexdigest()

    def messages(self) -> list[dict[str, str]]:
        return [
            {
                "role": "user",
                "content": (
                    f"{self.spec}\n\nVisible test:\n{self.tests[0]}\n\n"
                    "Return the Python implementation in one Python code block."
                ),
            }
        ]


def _public_rows() -> Iterator[dict]:
    for split in ("train", "validation", "test", "prompt"):
        offset = 0
        while True:
            params = urlencode({"dataset": DATASET, "config": "full", "split": split, "offset": offset, "length": 100})
            with urlopen(f"https://datasets-server.huggingface.co/rows?{params}", timeout=45) as response:
                if response.headers.get("x-revision") != REVISION:
                    raise ValueError("MBPP viewer revision changed; supply an offline cache from the pinned revision")
                page = json.load(response)
            if page["partial"] or not page["rows"]:
                raise ValueError(f"Incomplete MBPP viewer page for {split} at {offset}")
            for item in page["rows"]:
                if item["row_idx"] != offset or item["truncated_cells"]:
                    raise ValueError(f"Incomplete MBPP row for {split} at {offset}")
                yield item["row"]
                offset += 1
            if offset == page["num_rows_total"]:
                break


def _eligible(row: dict) -> MbppTask | None:
    task_id = row["task_id"]
    spec = row.get("text", row.get("prompt"))
    tests = row["test_list"]
    if type(task_id) is not int or not isinstance(spec, str) or not isinstance(tests, list):
        raise ValueError("Expected official MBPP task_id, text/prompt and test_list fields")
    setup = row.get("test_setup_code", "\n".join(row.get("test_imports", [])))
    tests = tuple(test.strip() for test in tests if test.strip())
    if len(tests) < 3 or not spec.strip():
        return None
    tests = (*tests, *(test.strip() for test in row.get("challenge_test_list", []) if test.strip()))
    # Official rows occasionally repeat an assertion. Keep all test cases distinct from the visible example.
    try:
        parsed = [ast.parse(test) for test in tests]
        if len({ast.dump(tree) for tree in parsed}) != len(tests):
            return None
        if not all(any(isinstance(node, ast.Assert) for node in ast.walk(tree)) for tree in parsed):
            return None
        ast.parse(setup)
    except SyntaxError:
        return None
    return MbppTask(task_id, spec.strip(), tests, setup)


def build_splits(rows: Iterable[dict]) -> dict[str, tuple[MbppTask, ...]]:
    """Keep one representative of equal or near-identical specs and identical assertion suites."""
    tasks = {}
    for row in rows:
        task = _eligible(row)
        if task is None:
            continue
        previous = tasks.setdefault(task.task_id, task)
        if previous != task:
            raise ValueError(f"Conflicting rows for MBPP task {task.task_id}")
    unique = []
    kept_words: list[frozenset[str]] = []
    suites: set[tuple[str, ...]] = set()
    for task in sorted(tasks.values(), key=lambda t: hashlib.sha256(f"mbpp-h2-v1/{t.task_id}".encode()).digest()):
        words = frozenset(re.findall(r"\w+", task.spec.casefold()))
        assertions = tuple(sorted(ast.dump(ast.parse(test)) for test in task.tests))
        if assertions in suites or any(len(words & other) >= 0.88 * len(words | other) for other in kept_words):
            continue
        kept_words.append(words)
        suites.add(assertions)
        unique.append(task)
    required = sum(n for _, n in SPLIT_SIZES)
    if len(unique) < required:
        raise ValueError(
            f"Need {required} distinct eligible MBPP tasks, found {len(unique)}. Use the full configuration."
        )
    offset = 0
    splits = {}
    for split, size in SPLIT_SIZES:
        splits[split] = tuple(unique[offset : offset + size])
        offset += size
    return splits


def load_splits(cache: str | Path | None = None) -> dict[str, tuple[MbppTask, ...]]:
    """Read a local JSONL, or fetch public rows and populate a missing external cache atomically."""
    if cache is None:
        return build_splits(_public_rows())
    path = Path(cache)
    if path.exists():
        with path.open(encoding="utf-8") as source:
            return build_splits(json.loads(line) for line in source if line.strip())
    if path.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("To download a new MBPP cache, choose a path outside the repository")
    rows = list(_public_rows())
    splits = build_splits(rows)
    with atomic_text_output(path) as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return splits
