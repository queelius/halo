"""Resolve only pinned Hub snapshots and tensor-verified matched checkpoints."""

import json
import os
from pathlib import Path
from types import MappingProxyType

from harmony_mirage.inference import PINNED_REVISIONS

# Canonical SHA-256 over sorted tensor hashes. Self and teacher use the official Modal volume.
# The midpoint is a separate deterministic inference control.
PRIVATE = MappingProxyType(
    {
        "self": "a7cf4d7f36f25f85ee860b2a57a2023553f83ffc297e5fb688f5b79e53d8defc",
        "midpoint": "2cd41f5821981dd1d53c1ecbb3d09772dd0861b67f9d5654606dd49bdb950a4e",
        "teacher": "df86853b20d4012e29ad0cf6c6375c755123001a5999802466a94dc9682bde37",
    }
)
REVISIONS = MappingProxyType({**PINNED_REVISIONS, **PRIVATE})


def locate(name: str) -> Path:
    revision = REVISIONS[name]
    if name in PRIVATE:
        folder = Path(os.environ["ROOT"]) / "merged" / name
        check = json.loads((folder / "verified.json").read_bytes())
        if not (
            check["case"] == name
            and not check["probe"]
            and check["verified"] == 411
            and not check["issues"]
            and check["revision"] == revision
        ):
            raise ValueError("The local checkpoint has not passed per-tensor verification")
        return folder
    return Path(os.environ["HF_HOME"]) / "hub" / ("models--" + name.replace("/", "--")) / "snapshots" / revision
