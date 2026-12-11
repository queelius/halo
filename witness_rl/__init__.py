"""Answer-only Gemma training and arithmetic-witness evaluation."""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args

Placement = Literal["inline", "prepend"]
PLACEMENTS = get_args(Placement)

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CHECKPOINT_ID = "queelius/gemma-4-26b-a4b-prepend-ast-witness"
CHECKPOINT_REVISION = "c7cff2839ae7b28b542262c5929a07034004bd6a"
PINNED_REVISIONS = MappingProxyType({MODEL_ID: MODEL_REVISION, CHECKPOINT_ID: CHECKPOINT_REVISION})


@dataclass(frozen=True)
class LocalCheckpoint:
    """Identify an unpublished merge by its manifest digest, keeping local paths out of the report."""

    name: str
    path: Path
    manifest_sha256: str

    def __post_init__(self) -> None:
        if not self.name or self.name in PINNED_REVISIONS:
            raise ValueError("Use a distinct name for a local checkpoint")
        if len(self.manifest_sha256) != 64 or set(self.manifest_sha256) - set("0123456789abcdef"):
            raise ValueError("Expected a lowercase SHA-256 digest of the verified merge manifest")


def identity(model: str | LocalCheckpoint) -> tuple[str, str]:
    if isinstance(model, LocalCheckpoint):
        return model.name, model.manifest_sha256
    return model, PINNED_REVISIONS[model]
