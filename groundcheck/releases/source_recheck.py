"""Cross-check all displayed declaration facts with tokenized archive text, without ast.parse."""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tokenize import COMMENT, DEDENT, INDENT, NEWLINE, NL, tokenize

from .source_defaults import Pin, fetch


@dataclass(frozen=True, order=True)
class Declaration:
    path: str
    name: str
    argument: str
    value: str
    line: int


def listing(path: str, text: bytes) -> set[Declaration]:
    """Read def headers at module scope or one class deep, splitting only at depth one."""
    tokens = list(tokenize(io.BytesIO(text).readline))
    result = set()
    indent = 0
    parent = ""
    for i, t in enumerate(tokens):
        if t.type == INDENT:
            indent += 1
        if t.type == DEDENT:
            indent -= 1
            if not indent:
                parent = ""
        if t.string == "class" and not indent:
            parent = tokens[i + 1].string + "."
        if t.string != "def" or indent > 1 or (indent and not parent):
            continue
        if tokens[i + 2].string != "(":
            continue
        name = (parent if indent else "") + tokens[i + 1].string
        depth = 1
        group = []
        for j in range(i + 3, len(tokens)):
            tok = tokens[j]
            if tok.type in (COMMENT, NL, NEWLINE):
                continue
            if depth == 1 and tok.string in (",", ")"):
                seq = [x.string for x in group]
                if "=" in seq:
                    equal = seq.index("=")
                    pieces = group[equal + 1 :]
                    if pieces:
                        raw = "".join(x.string for x in pieces)
                        result.add(Declaration(path, name, seq[0], raw, pieces[0].start[0]))
                group = []
                if tok.string == ")":
                    break
            else:
                group.append(tok)
                depth += int(tok.string in ("(", "[", "{")) - int(tok.string in (")", "]", "}"))
    return result


PATTERNS = (
    r"The (?:active|archived) build of (\S+) (\S+) declares the default for parameter (\w+) in ([\w.]+) as (.+?) (?:according to |in )",
    r"In the (?:active|archived) release \((\S+) (\S+)\), ([\w.]+) gives argument (\w+) a default of (.+?) in ",
    r"Under the (?:active|archived) configuration, (\S+) (\S+) lists (\w+) in ([\w.]+) with default value (.+?) in ",
)


def parse(row: str) -> tuple[str, str, str, str, str]:
    for k, pattern in enumerate(PATTERNS):
        m = re.match(pattern, row)
        if m:
            project, release, arg, name, value = m.groups()
            if k == 1:
                name, arg = arg, name
            return project, release, name, arg, value
    raise ValueError("Unrecognized statement")


def collect(defaults: list[dict], prompts: list[dict]) -> dict[Pin, set[Declaration]]:
    wanted = Counter(parse(row) for q in prompts for doc in q["docs"].values() for row in doc.splitlines())
    if sum(wanted.values()) != 6 * len(prompts):
        raise ValueError("Incorrect coverage")
    result = defaultdict(set)
    for project in defaults:
        for arm, release in zip("ab", project["releases"], strict=True):
            pin = Pin(**release)
            for f in project["facts"]:
                module = f["file"].removesuffix(".py").removeprefix("lib/").replace("/", ".")
                key = (
                    pin.project,
                    pin.release,
                    module + "." + f["qualname"],
                    f["argument"],
                    f[arm]["value"],
                )
                if wanted.pop(key, 0):
                    result[pin].add(
                        Declaration(
                            f["file"],
                            f["qualname"],
                            f["argument"],
                            f[arm]["value"],
                            f[arm]["line"],
                        )
                    )
    if wanted:
        raise ValueError(f"Unknown signature {next(iter(wanted))}")
    return result


def audit(study: tuple[Pin, set[Declaration]]) -> dict:
    pin, expected = study
    pending = {d.path for d in expected}
    observed = set()
    size = 0
    with tarfile.open(fileobj=io.BytesIO(fetch(pin)), mode="r|gz") as archive:
        for i, entry in enumerate(archive):
            size += entry.size
            if i > 45000 or size > 600 * 2**20:
                raise ValueError("Archive too large")
            path = PurePosixPath(*PurePosixPath(entry.name).parts[1:]).as_posix()
            if path not in pending:
                continue
            if not entry.isreg() or not 0 < entry.size <= 2 * 2**20:
                raise ValueError("Invalid source")
            with archive.extractfile(entry) as fp:
                observed.update(listing(path, fp.read(entry.size)))
            pending.remove(path)
    absent = [
        r
        for r in expected
        if r not in observed
        and Declaration(r.path, r.name, r.argument, r.value.replace("'", '"'), r.line) not in observed
    ]
    if pending or absent:
        raise ValueError(f"Unable to confirm {pin.project} {pin.release}: {len(absent)} first {absent[:2]}")
    print(pin.project, pin.release, len(expected), flush=True)  # noqa: T201
    return {
        "project": pin.project,
        "release": pin.release,
        "validated": len(expected),
        "digest": hashlib.sha256(repr(sorted(expected)).encode()).hexdigest(),
    }


def main() -> None:
    items = collect(
        json.loads(Path("defaults.json").read_bytes()),
        json.loads(Path("prompts.json").read_bytes()),
    )
    if list(items) != [Pin(**p) for p in json.loads(Path(__file__).with_name("release_pins.json").read_text())]:
        raise ValueError("Manifest mismatch")
    with ProcessPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(audit, items.items()))
    print("validated", sum(r["validated"] for r in reports))  # noqa: T201
    Path("independent.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
