"""Stage the pinned public Self Harmony training data without resampling the policy."""

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from urllib.request import urlopen

DATASET = "queelius/harmony-mirage-gptoss-halo"
REVISION = "89492053bfde65f18b16f32dbc2214c5856253f6"
SOURCE = "mirage1/datasets_full/sft_arm2_self_harmony.jsonl"
DIGEST = "2c09b311fd17ef1da036324afde17bf76f5921c7141250dc6457b43b23e88e71"
DEFAULT_OUTPUT = Path("/tmp/gptoss_mirage/datasets") / Path(SOURCE).name


def stage(output: Path) -> int:
    """Check the bytes before creating a file, rejecting a stale or changed dataset."""
    cached = output.exists()
    if cached:
        payload = output.read_bytes()
    else:
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{SOURCE}"
        with urlopen(url, timeout=90) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected dataset digest for {output}. Use a fresh scratch directory.")
    if not cached:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("xb") as stream:
            stream.write(payload)
    return len(payload.splitlines())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    rows = stage(args.output)
    sys.stdout.write(json.dumps({"file": str(args.output), "rows": rows, "sha256": DIGEST}) + "\n")


if __name__ == "__main__":
    main()
