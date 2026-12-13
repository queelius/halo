"""Build a reproducible signature-default benchmark from pinned PyPI archives.

Parse only bounded source members. No installs, imports or unpacking.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import re
import tarfile
import tokenize
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse
from urllib.request import urlopen

PROJECTS = {
    "scikit-learn": ("0.24.2", "1.7.2", "sklearn"),
    "pandas": ("1.1.5", "2.3.3", "pandas"),
    "matplotlib": ("3.3.4", "3.10.7", "lib/matplotlib"),
    "networkx": ("2.5.1", "3.5", "networkx"),
    "seaborn": ("0.11.2", "0.13.2", "seaborn"),
    "scipy": ("1.6.3", "1.16.3", "scipy"),
    "plotnine": ("0.8.0", "0.15.0", "plotnine"),
    "statsmodels": ("0.12.2", "0.14.5", "statsmodels"),
    "sympy": ("1.7.1", "1.14.0", "sympy"),
    "scikit-image": ("0.18.3", "0.25.2", "skimage"),
    "xarray": ("0.16.2", "2025.10.1", "xarray"),
}
LIMIT = 96 * 2**20
EXCLUDED = {
    "testing",
    "test",
    "tests",
    "benchmarks",
    "cli",
    "docs",
    "examples",
    "conftest",
    "utils",
    "io",
    "backends",
    "external",
    "datasets",
    "readwrite",
    "compat",
    "setup",
    "cache",
    "cryptography",
    "crypto",
    "sockets",
    "config",
    "printing",
    "utilities",
    "parsing",
    "codegen",
    "codegenutils",
    "sandbox",
    "vendor",
    "fileio",
    "tools",
    "authentication",
    "serialization",
    "pickle",
    "f2py",
}


@dataclass(frozen=True)
class Pin:
    project: str
    release: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True, order=True)
class Location:
    file: str
    qualname: str
    argument: str


@dataclass(frozen=True)
class Literal:
    value: str
    line: int


def fetch(ref: Pin) -> bytes:
    uri = urlparse(ref.url)
    if not (
        uri.scheme == "https"
        and uri.netloc == "files.pythonhosted.org"
        and uri.path.endswith(".tar.gz")
        and 0 < ref.size <= LIMIT
        and re.fullmatch("[0-9a-f]{64}", ref.sha256)
    ):
        raise ValueError("Unexpected archive metadata")
    with urlopen(ref.url, timeout=120) as stream:
        if stream.geturl() != ref.url:
            raise ValueError("Redirected source")
        blob = stream.read(ref.size + 1)
    if len(blob) != ref.size or hashlib.sha256(blob).hexdigest() != ref.sha256:
        raise ValueError("Archive mismatch")
    return blob


def canonical(node: ast.expr | None) -> str | None:
    """Source-code literal, preserving quotes and type. No arbitrary evaluation."""
    if node is None:
        return None
    operand = node
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        operand = node.operand
        if not isinstance(operand, ast.Constant) or type(operand.value) not in (
            int,
            float,
        ):
            return None
    if not isinstance(operand, ast.Constant):
        return None
    v = operand.value
    if v is not None and type(v) not in (float, str, bool, int):
        return None
    if type(v) is str and not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9 _-]{0,23}", v):
        return None
    if type(v) is float and not math.isfinite(v):
        return None
    result = repr(-v if node is not operand else v)
    if len(result) > 26 or type(v) is str and v.lower() in {"true", "false", "none"}:
        return None
    return result


def included(path: PurePosixPath, prefix: str) -> bool:
    if path.is_absolute() or ".." in path.parts or path.suffix != ".py":
        return False
    if not path.is_relative_to(prefix):
        return False
    return all(
        p.isidentifier()
        and p.lower().lstrip("_") not in EXCLUDED
        and not p.startswith(("test_", "_test", "bench_", "example_", "tutorial"))
        and not p.endswith("_test")
        for p in path.with_suffix("").parts
    )


def literals(source: str, filename: str) -> dict[Location, Literal]:
    module = ast.parse(source, filename)
    result: dict[Location, Literal] = {}
    funcs = []
    for item in module.body:
        if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
            funcs.append((item.name, item))
        if isinstance(item, ast.ClassDef) and not item.name.startswith("_"):
            for f in item.body:
                if isinstance(f, ast.FunctionDef) and (f.name == "__init__" or not f.name.startswith("_")):
                    funcs.append((item.name + "." + f.name, f))
    count = Counter(k for k, f in funcs)
    lines = source.split("\n")
    for name, f in funcs:
        if count[name] != 1 or any(
            part.lower().startswith(("load", "save", "fetch", "read", "write", "download", "dump", "to_"))
            for part in name.split(".")
        ):
            continue
        a = f.args
        positional = (a.posonlyargs + a.args)[len(a.posonlyargs + a.args) - len(a.defaults) :]
        for arg, default in zip(positional + a.kwonlyargs, a.defaults + a.kw_defaults, strict=True):
            value = canonical(default)
            if (
                value is None
                or default is None
                or default.lineno != default.end_lineno
                or arg.arg.startswith("_")
                or not arg.arg.isascii()
                or arg.arg.lower()
                in {
                    "path",
                    "url",
                    "password",
                    "user",
                    "token",
                    "key",
                    "file",
                    "filename",
                }
            ):
                continue
            # Retain only textually unambiguous assignments, confirmed separately
            # against the exact literal slice and the argument text on the same line.
            line = lines[default.lineno - 1].encode()
            literal = line[default.col_offset : default.end_col_offset].decode()
            if arg.lineno != default.lineno or arg.end_lineno != default.lineno:
                continue
            marker = line[arg.end_col_offset : default.col_offset].strip()
            argument = line[arg.col_offset : arg.col_offset + len(arg.arg)].decode()
            if marker != b"=" or argument != arg.arg:
                continue
            if literal not in (value, value.replace("'", '"')):
                continue
            loc = Location(filename, name, arg.arg)
            if loc in result:
                raise ValueError("Duplicate source identity")
            result[loc] = Literal(value, default.lineno)
    return result


def scan(ref: Pin) -> tuple[dict[Location, Literal], int]:
    prefix = PROJECTS[ref.project][2]
    result: dict[Location, Literal] = {}
    n = 0
    size = 0
    with tarfile.open(fileobj=io.BytesIO(fetch(ref)), mode="r|gz") as archive:
        for i, entry in enumerate(archive):
            size += entry.size
            if i > 45_000 or size > 600 * 2**20 or entry.size < 0:
                raise ValueError("Oversized archive")
            if not entry.isreg() or not 0 < entry.size <= 2 * 2**20:
                continue
            raw_path = PurePosixPath(entry.name)
            if raw_path.is_absolute() or ".." in raw_path.parts:
                raise ValueError("Unsafe path")
            path = PurePosixPath(*raw_path.parts[1:])
            if not included(path, prefix):
                continue
            with archive.extractfile(entry) as src:
                data = src.read(entry.size)
            encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
            found = literals(data.decode(encoding), str(path))
            if not result.keys().isdisjoint(found):
                raise ValueError("Ambiguous archive")
            result.update(found)
            n += 1
    if n < 5:
        raise ValueError(f"{ref.project} {ref.release} source tree not found")
    print(ref.project, ref.release, n, len(result), flush=True)  # noqa: T201
    return result, n


def compare(pair: tuple[Pin, Pin]) -> dict:
    (old, no), (new, nn) = [scan(release) for release in pair]
    project = pair[0].project
    common = sorted(old.keys() & new.keys())
    rows = [dict(**asdict(k), a=asdict(old[k]), b=asdict(new[k])) for k in common]
    changed = [k for k in common if old[k].value != new[k].value]
    print(  # noqa: T201
        project,
        "changed",
        len(changed),
        "functions",
        len({(k.file, k.qualname) for k in changed}),
        flush=True,
    )
    return {"project": project, "releases": [asdict(p) for p in pair], "files": [no, nn], "facts": rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("defaults.json"))
    options = ap.parse_args()
    keys = [(p, v) for p, versions in PROJECTS.items() for v in versions[:2]]
    refs = [Pin(**row) for row in json.loads(Path(__file__).with_name("release_pins.json").read_text())]
    if [(ref.project, ref.release) for ref in refs] != keys:
        raise ValueError("Changed release selection")
    with ProcessPoolExecutor(max_workers=4) as cp:
        contrasts = list(cp.map(compare, zip(refs[::2], refs[1::2], strict=True)))
    options.out.write_text(json.dumps(contrasts, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
