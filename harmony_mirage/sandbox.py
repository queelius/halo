"""Score one fenced Python program by comparing its standard output with the oracle integer."""

import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

WORKER = Path(__file__).with_name("_worker.py").resolve()


@dataclass(frozen=True)
class Verdict:
    status: str

    @property
    def exact(self) -> bool:
        return self.status == "pass"

    @property
    def syntax_ok(self) -> bool:
        return self.status not in {"missing_code", "syntax_error"}


def extract_python(content: str) -> str | None:
    """Require one complete Python fence. Prose outside it is ignored."""
    block = None
    programs = []
    for line in content.splitlines():
        marker = line.strip()
        if block is None and marker.casefold() in {"```python", "```python3", "```py"}:
            block = []
        elif block is not None:
            if marker == "```":
                programs.append("\n".join(block))
                block = None
            else:
                block.append(line)
    if block is None and len(programs) == 1 and programs[0].strip():
        return programs[0]
    return None


def execute(content: str, timeout: float = 3.0) -> int | Verdict:
    """Return a parsed integer, or the execution failure. This operation has no access to a target."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    code = extract_python(content)
    if code is None:
        return Verdict("missing_code")
    # stdout is a bounded regular file. The candidate has no pipe through which
    # it can fill the parent process's memory. Only the parent sees the answer.
    with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as diagnostics:
        try:
            run = subprocess.run(
                [sys.executable, "-I", "-S", "-B", str(WORKER)],
                input=code.encode(),
                stdout=output,
                stderr=diagnostics,
                cwd="/",
                env={},
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Verdict("timeout")
        diagnostics.seek(0)
        if diagnostics.readline(6) != b"ready\n":
            if run.returncode == 2:
                return Verdict("syntax_error")
            if not WORKER.is_file():
                raise RuntimeError("The isolated Python worker script is missing")
            return Verdict("exec_error")
        if run.returncode:
            return Verdict("exec_error")
        output.seek(0)
        raw = output.read(4097).strip()
        if not re.fullmatch(rb"[+-]?[0-9]+", raw):
            return Verdict("invalid_output")
        return int(raw)


def score(content: str, answer: int, timeout: float = 3.0) -> Verdict:
    result = execute(content, timeout)
    if isinstance(result, Verdict):
        return result
    return Verdict("pass" if result == answer else "wrong_answer")
