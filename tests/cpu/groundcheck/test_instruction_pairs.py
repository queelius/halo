"""Keep both versions and both checkpoints together."""

import gzip

import pytest

from groundcheck.scripts.instruction_pairs import load, report


def test_replay(tmp_path):
    rows = load()
    stats = report(rows, draws=20)
    p = stats["paired"]["strict"]
    assert (p["units"], p["control"], p["treatment"]) == (216, 26, 22)
    with pytest.raises(ValueError, match="Duplicate"):
        report(rows[:-1])
    path = tmp_path / "bad.gz"
    path.write_bytes(gzip.compress(b"{}"))
    with pytest.raises(ValueError, match="Incorrect artifact"):
        load(path)
    rows[0][8][0] = "Z"
    with pytest.raises(ValueError, match="Bad reply"):
        report(rows)
    rows = load()
    rows[0][1] = "other"
    with pytest.raises(ValueError, match="Unmatched"):
        report(rows)
    rows = load()
    rows[0][7] = next(k for k in "ABCD" if k != rows[0][7])
    with pytest.raises(ValueError, match="Imbalanced"):
        report(rows)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
