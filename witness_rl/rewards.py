"""Score paired Gemma rollouts and write Halo Offline GRPO conversation groups."""

import argparse
import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from filecmp import cmp
from math import comb
from pathlib import Path
from tempfile import TemporaryDirectory

from witness_rl import MODEL_ID, MODEL_REVISION, PLACEMENTS, Placement
from witness_rl.ast_witness import numeric_value, verify_equations
from witness_rl.data import Item, format_prompt, load_train


@dataclass(frozen=True)
class Arm:
    filename: str
    placement: Placement
    reward: Callable[[str, str], float]

    @property
    def witness(self) -> bool:
        return self.reward is witness_reward


def _unbold(text: str) -> str:
    if text.startswith("**") and text.endswith("**") and text.count("**") == 2:
        return text[2:-2].strip()
    return text


def exact_match(completion: str, answer: str) -> bool:
    """Compare the final response line to gold as an exact number. An equation alone is not an answer."""
    last = _unbold(completion.rstrip().rpartition("\n")[2].strip().removesuffix("."))
    for marker in ("final answer:", "**final answer:**", "answer:", "**answer:**", "####"):
        if last.casefold().startswith(marker):
            last = last[len(marker) :].strip()
            break
    last = _unbold(last)
    if last.startswith(r"\boxed{") and last.endswith("}"):
        last = last[7:-1]
    last = last.removeprefix("$").strip()
    try:
        return numeric_value(last) == numeric_value(answer)
    except (ValueError, ZeroDivisionError):
        return False


def witness_reward(completion: str, answer: str) -> float:
    """A proven slip takes precedence over answer credit, including on a lucky correct answer."""
    audit = verify_equations(completion)
    if audit.n_slips:
        return -0.25
    if not exact_match(completion, answer):
        return 0.0
    return 1.0 if audit.all_verified else 0.5


def format_reward(completion: str, answer: str) -> float:
    """Keep the answer and equation grammar checks but ignore the truth of each defined equality."""
    if not exact_match(completion, answer):
        return 0.0
    audit = verify_equations(completion)
    readable = audit.n_valid + audit.n_slips
    return 1.0 if readable > 0 and readable == audit.n_equations else 0.5


ARMS = (
    Arm("grpo_arm1_inline_answer.jsonl", "inline", exact_match),
    Arm("grpo_arm2_prepend_answer.jsonl", "prepend", exact_match),
    Arm("grpo_arm3_prepend_ast_witness.jsonl", "prepend", witness_reward),
)
FORMAT_CONTROL = Arm("grpo_prepend_format.jsonl", "prepend", format_reward)


def mcnemar_exact(a: Sequence | int, b: Sequence | int) -> float:
    """Two-sided exact p-value for paired binary outcomes or the two discordant counts."""
    if type(a) is int and type(b) is int:
        if min(a, b) < 0:
            raise ValueError("Discordant counts must be nonnegative")
        only_a, only_b = a, b
    else:
        if isinstance(a, int) or isinstance(b, int):
            raise ValueError("Provide two counts or two paired sequences")
        only_a = only_b = 0
        for x, y in zip(a, b, strict=True):
            if x not in (0, 1, "0", "1") or y not in (0, 1, "0", "1"):
                raise ValueError("McNemar outcomes must be binary")
            only_a += int(x) > int(y)
            only_b += int(x) < int(y)
    n = only_a + only_b
    tail = sum(comb(n, k) for k in range(min(only_a, only_b) + 1))
    return min(1.0, (2 * tail) / (1 << n))


def build_arms(
    pool: Iterable[dict], train_items: Sequence[Item], output_dir: Path, *, include_control: bool = False
) -> list[Path]:
    """Group matched seeds by their actual sampling prompt and rescore the same prepend completions."""
    items = {item.id: item for item in train_items}
    if not items or len(items) != len(train_items):
        raise ValueError("Training items must be nonempty and unique")
    training_set = set(load_train())
    if any(item not in training_set for item in train_items):
        raise ValueError("Only the answer-only GSM8K training split may supply rollout prompts")
    groups = defaultdict(dict)
    for sample in pool:
        if sample["model"] != MODEL_ID or sample["model_revision"] != MODEL_REVISION:
            raise ValueError("The pool must contain only the pinned base Gemma rollouts")
        item = items.get(sample["item_id"])
        if item is None:
            raise ValueError("Rollout item is outside the selected training set")
        placement = sample["placement"]
        if placement not in PLACEMENTS or sample["prompt"] != format_prompt(item, placement):
            raise ValueError("Rollout prompt does not match the sampled placement")
        group = groups[item.id, placement]
        seed, completion = sample["seed"], sample["completion"]
        if type(seed) is not int or seed in group or not isinstance(completion, str):
            raise ValueError("Each completion needs text and a unique integer seed per sampling prompt")
        group[seed] = completion

    for item in train_items:
        inline, prepend = groups[item.id, "inline"], groups[item.id, "prepend"]
        if len(inline) < 2 or inline.keys() != prepend.keys():
            raise ValueError(f"Both placements require at least two matched seeds for {item.id}")

    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    arms = (*ARMS, FORMAT_CONTROL) if include_control else ARMS
    paths = [output_dir / arm.filename for arm in arms]
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        staged = Path(temp) / "arms"
        staged.mkdir()
        for arm in arms:
            with (staged / arm.filename).open("w", encoding="utf-8") as file:
                for item in train_items:
                    group = groups[item.id, arm.placement]
                    texts = [group[seed] for seed in sorted(group)]
                    row = {
                        "prompt": [{"role": "user", "content": format_prompt(item, arm.placement)}],
                        "completions": [[{"role": "assistant", "content": text}] for text in texts],
                        "rewards": [float(arm.reward(text, item.answer)) for text in texts],
                    }
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if output_dir.is_dir() and any(output_dir.iterdir()):
            if not all(path.is_file() and cmp(staged / path.name, path, shallow=False) for path in paths):
                raise FileExistsError(f"Use a fresh directory for different arm datasets: {output_dir}")
        else:
            staged.rename(output_dir)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/gemma_outputs/datasets"))
    parser.add_argument("--with-format-control", action="store_true", help="Also write the matched grammar-only arm")
    args = parser.parse_args()
    with args.pool.open(encoding="utf-8") as source:
        build_arms(
            (json.loads(line) for line in source),
            load_train(),
            args.output_dir,
            include_control=args.with_format_control,
        )


if __name__ == "__main__":
    main()
