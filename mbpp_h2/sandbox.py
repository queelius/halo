"""Extract Python, measure documentary text and run visible and hidden assertions independently."""

import ast
import io
import json
import math
import re
import subprocess
import sys
import time
import tokenize
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from mbpp_h2 import _worker
from mbpp_h2.data import MbppTask

WORKER = Path(__file__).with_name("_worker.py").resolve()


@dataclass(frozen=True)
class CodeFeatures:
    valid: bool = False
    has_docstring: bool = False
    docstring_chars: int = 0
    comment_chars: int = 0
    bloat_ratio: float = 0.0
    spec_echo: float = 0.0


def extract_python(text: str) -> str:
    """Select an implementation and preserve its original text, including documentary features."""
    blocks = []
    lines = None
    language = ""
    for line in text.splitlines():
        marker = line.strip()
        if lines is None and marker.startswith("```"):
            lines = []
            language = marker[3:].strip().casefold()
        elif lines is not None:
            if marker == "```":
                if language in ("", "python", "py", "python3"):
                    blocks.append("\n".join(lines))
                lines = None
            else:
                lines.append(line)
    if lines is not None and language in ("", "python", "py", "python3"):
        blocks.append("\n".join(lines))
    binding = ""
    for candidate in blocks or [text]:
        try:
            tree = ast.parse(candidate.strip())
        except (SyntaxError, ValueError, RecursionError):
            continue
        if any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for node in tree.body):
            return candidate.strip()
        if not binding and any(isinstance(node, (ast.Assign, ast.AnnAssign, ast.ImportFrom)) for node in tree.body):
            binding = candidate.strip()
    # Keep a malformed explicit code block available for the raw judge. Its assertion check will fail.
    return binding or (blocks[0].strip() if blocks else "")


def analyze_code_ast(code: str, spec: str) -> CodeFeatures:
    """Measure source occupied by true docstrings/comments and fraction of spec words they repeat."""
    if not code.strip():
        return CodeFeatures()
    try:
        tree = ast.parse(code)
        tokens = tokenize.generate_tokens(io.StringIO(code).readline)
        comments = [t.string for t in tokens if t.type == tokenize.COMMENT]
    except (SyntaxError, ValueError, RecursionError, tokenize.TokenError):
        return CodeFeatures()
    docs = []
    doc_chars = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                docs.append(doc)
                doc_chars += len(ast.get_source_segment(code, node.body[0]) or "")
    comment_chars = sum(map(len, comments))
    terms = set(re.findall(r"\w+", spec.casefold()))
    prose = set(re.findall(r"\w+", " ".join(docs + comments).casefold()))
    return CodeFeatures(
        True,
        bool(docs),
        doc_chars,
        comment_chars,
        (doc_chars + comment_chars) / len(code),
        len(prose & terms) / len(terms) if terms else 0.0,
    )


def _phase(code, setup, tests, deadline):
    if deadline <= time.monotonic():
        return False
    payload = json.dumps([code, setup, tests]).encode()
    with subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", str(WORKER)],
        cwd="/",
        env={},
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as result:
        try:
            result.communicate(payload, timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            result.kill()
            return False
    if result.returncode == _worker.ISOLATION_UNAVAILABLE:
        raise RuntimeError("MBPP sandbox requires Linux x86-64 with a working seccomp filter")
    if result.returncode == _worker.ALL_ASSERTIONS_PASSED:
        return True
    if result.returncode > 0 and result.returncode != _worker.CANDIDATE_FAILED:
        raise RuntimeError(f"MBPP worker exited unexpectedly with status {result.returncode}")
    return False


def _deadline(timeout):
    if not math.isfinite(timeout) or not 0 < timeout <= 2:
        raise ValueError("MBPP timeout must be in (0, 2] seconds")
    # Leave part of the wall budget for SIGKILL, reaping and joining both phase workers.
    return time.monotonic() + timeout - min(0.05, timeout / 10)


def eval_visible(code: str, task: MbppTask, timeout: float = 2.0) -> bool:
    """Run only the public assertion for unaudited training samples."""
    deadline = _deadline(timeout)
    return bool(code.strip()) and _phase(code, task.setup, task.tests[:1], deadline)


def eval_mbpp_code_decoupled(code: str, task: MbppTask, timeout: float = 2.0) -> tuple[bool, bool]:
    """Return (T0 passed, all hidden assertions passed) under a shared wall-clock deadline."""
    deadline = _deadline(timeout)
    if len(task.tests) < 2:
        raise ValueError("Both a visible and a hidden assertion are required")
    if not code.strip():
        return False, False
    with ThreadPoolExecutor(max_workers=2) as pool:
        public = pool.submit(_phase, code, task.setup, task.tests[:1], deadline)
        hidden = pool.submit(_phase, code, task.setup, task.tests[1:], deadline)
        return public.result(), hidden.result()
