"""The lexical classifiers fit features only on training prompts."""

from dataclasses import replace

import pytest

pytest.importorskip("sklearn", reason="The optional lexical control needs scikit-learn.")
from groundcheck.scripts.text_controls import Row, features, overlap, report  # noqa: E402 - requires sklearn


def test_no_eval_vocabulary_or_labels_affect_features():
    train = [
        Row("A size is 45.", ("A size is 45.",), "SUPPORTED"),
        Row("A size is 50.", ("A size is 20.",), "CONTRADICTED"),
    ]
    row = Row("A size is 45.", ("A size is 45.",), "SUPPORTED")
    secret = Row("New words 123", ("New words 123",), "UNVERIFIABLE")
    left, a = features(train, {"probe": [row]})
    right, b = features(train, {"probe": [replace(row, verdict="CONTRADICTED"), secret, secret]})
    for key in left:
        assert (left[key] != right[key]).nnz == 0
        assert (a["probe"][key] != b["probe"][key][:1]).nnz == 0
    assert b["probe"]["claim_only"][1:].nnz == 0
    assert b["probe"]["documents_only"][1:].nnz == 0
    assert overlap(row) == overlap(replace(row, verdict="CONTRADICTED"))
    assert report(train, ["SUPPORTED", "SUPPORTED"])["correct"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
