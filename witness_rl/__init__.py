"""Answer-only Gemma training and arithmetic-witness evaluation."""

from typing import Literal, get_args

Placement = Literal["inline", "prepend"]
PLACEMENTS = get_args(Placement)

MODEL_ID = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
