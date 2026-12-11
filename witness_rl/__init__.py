"""Answer-only Gemma training and arithmetic-witness evaluation."""

from types import MappingProxyType
from typing import Literal, get_args

Placement = Literal["inline", "prepend"]
PLACEMENTS = get_args(Placement)

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CHECKPOINT_ID = "queelius/gemma-4-26b-a4b-prepend-ast-witness"
CHECKPOINT_REVISION = "c7cff2839ae7b28b542262c5929a07034004bd6a"
PINNED_REVISIONS = MappingProxyType({MODEL_ID: MODEL_REVISION, CHECKPOINT_ID: CHECKPOINT_REVISION})
