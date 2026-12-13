"""Source extraction and the unrelated declaration tokenizer must agree."""

import ast
import tarfile
from hashlib import sha256
from io import BytesIO
from pathlib import PurePosixPath
from tarfile import TarInfo

import pytest

from groundcheck.releases import source_defaults as source
from groundcheck.releases import source_recheck as second

SAMPLE = """class S:
    def __init__(self, p: str = "uniform", /, scale=-3.5, *, n=None):
        pass
    def update(self, y, z: int=4, *, flag=True, shared=[2]):
        pass
    def _hidden(self, x=2): pass
def mean(x, skip=True, *, where='auto'):
    pass
def repeated(k=3): pass
def repeated(k=4): pass
def save_model(to='big'): pass
"""
FN = "sklearn/clustering.py"


def test_argument_alignment_and_paths():
    got = source.literals(SAMPLE, FN)
    values = {(key.qualname, key.argument): v.value for key, v in got.items()}
    assert values == {
        ("S.__init__", "p"): "'uniform'",
        ("S.__init__", "scale"): "-3.5",
        ("S.__init__", "n"): "None",
        ("S.update", "z"): "4",
        ("S.update", "flag"): "True",
        ("mean", "skip"): "True",
        ("mean", "where"): "'auto'",
    }
    independent = second.listing(FN, SAMPLE.encode())
    for key, val in got.items():
        assert (
            second.Declaration(
                FN,
                key.qualname,
                key.argument,
                val.value.replace("'", '"') if key.argument == "p" else val.value,
                val.line,
            )
            in independent
        )
    assert source.included(PurePosixPath(FN), "sklearn")
    for path in [
        "/sklearn/x.py",
        "sklearn/../x.py",
        "sklearn/datasets/m.py",
        "sklearn/classify/test_x.py",
        "sklearn_foo/x.py",
        "sklearn/foo.txt",
    ]:
        assert not source.included(PurePosixPath(path), "sklearn")


@pytest.mark.parametrize(
    "text",
    [
        "f()",
        "[1]",
        "...",
        "False or True",
        "1+3",
        "1e500",
        "'none'",
        "-True",
        "b'raw'",
        "'x'*3",
    ],
)
def test_no_implicit_default(text):
    assert source.canonical(ast.parse(text, mode="eval").body) is None


def test_archive_boundaries(monkeypatch):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tg:
        for i in range(6):
            item = TarInfo(f"v1/sklearn/foo{i}.py")
            item.size = len(SAMPLE.encode())
            tg.addfile(item, BytesIO(SAMPLE.encode()))
    data = stream.getvalue()
    url = "https://files.pythonhosted.org/packages/test.tar.gz"
    ref = source.Pin("scikit-learn", "0.24.2", url, len(data), sha256(data).hexdigest())

    class Response(BytesIO):
        def geturl(self):
            return url

    monkeypatch.setattr(source, "urlopen", lambda *a, **kw: Response(data))
    found, n = source.scan(ref)
    assert n == 6 and len(found) == 42
    subset = {second.Declaration("sklearn/foo2.py", "S.update", "flag", "True", 4)}
    assert second.audit((ref, subset))["validated"] == 1
    with pytest.raises(ValueError, match="Unable to confirm"):
        second.audit(
            (
                ref,
                {second.Declaration("sklearn/foo2.py", "S.update", "flag", "False", 4)},
            )
        )
    for name in ["https://example.com/test.tar.gz", url]:
        with pytest.raises(ValueError):
            source.fetch(source.Pin(ref.project, ref.release, name, len(data), "0" * 64))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
