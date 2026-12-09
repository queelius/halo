"""Container-safe bounded Python sandbox for executing model-written parsers.

Fixes the Linux Landlock `syscall(444)` container trap from `what-must-cross/src/filesystem.py`:
- Always enforces strict static AST allowlist (`ALLOWED_MODULES`, `FORBIDDEN_NAMES`, no dunder/private attrs).
- Always executes inside an isolated `python -I` disposable subprocess with `RLIMIT_CPU=2s`,
  `RLIMIT_AS=1GiB`, `RLIMIT_FSIZE=8MiB`, empty temporary working directory, and cut-down builtins.
- Probes Linux x86_64 Landlock at runtime inside the child: enables Landlock read-only confinement
  when the host kernel/seccomp permits it, and gracefully falls back to AST + restricted builtins +
  rlimits inside unprivileged Docker/Modal/AWS containers where seccomp blocks `syscall(444)`.

100% Python standard library.
"""

from __future__ import annotations

import ast
import json
import os
import platform
import subprocess
import sys
import tempfile
from typing import Any

MAX_SOURCE_BYTES = 24000
ALLOWED_MODULES = frozenset(
    {"re", "json", "datetime", "collections", "csv", "io", "itertools", "string", "math"}
)
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "__import__",
    }
)
FORBIDDEN_ATTRS = frozenset({"format", "format_map"})

LIMITS = {
    "cpu_seconds": 2,
    "memory_bytes": 1024**3,
    "file_bytes": 8 * 1024**2,
}
WALL_SECONDS = 5

# Best-effort Landlock helper: installs Landlock when supported by kernel+seccomp, otherwise no-ops cleanly.
_OPTIONAL_LANDLOCK_SNIPPET = r"""
def _try_install_landlock(read_roots):
    import ctypes as c
    import os
    import platform
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return "skipped_platform"
    try:
        libc = c.CDLL(None, use_errno=True)
        libc.syscall.restype = c.c_long
        abi = libc.syscall(444, 0, 0, 1)
        if abi < 1:
            return "unavailable_abi"
        class Ruleset(c.Structure):
            _fields_ = [("handled_access_fs", c.c_uint64)]
        class PathRule(c.Structure):
            _pack_ = 1
            _fields_ = [("allowed_access", c.c_uint64), ("parent_fd", c.c_int32)]
        handled = (1 << 13) - 1
        read_mask = 0x1 | 0x4 | 0x8 | 0x10
        write_mask = handled
        rs = Ruleset(handled)
        rfd = libc.syscall(444, c.byref(rs), c.sizeof(rs), 0)
        if rfd < 0:
            return "unavailable_ruleset"
        try:
            for path, access in list(read_roots) + [(os.getcwd(), write_mask)]:
                if not path or not os.path.exists(path):
                    continue
                pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = PathRule(access, pfd)
                    libc.syscall(445, rfd, 1, c.byref(rule), 0)
                finally:
                    os.close(pfd)
            if libc.prctl(38, 1, 0, 0, 0) != 0:
                return "unavailable_prctl"
            if libc.syscall(446, rfd, 0) != 0:
                return "unavailable_restrict"
            return "enabled"
        finally:
            os.close(rfd)
    except BaseException:
        return "unavailable_exception"
"""

_WORKER_TEMPLATE = r"""
import builtins, contextlib, io, json, os, resource, sys
import re, datetime, collections, csv, itertools, string, math, _strptime

cpu_s, mem_b, fsize_b = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
fn_name = sys.argv[4]
try:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_AS, (mem_b, mem_b))
except Exception:
    pass
try:
    resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_b, fsize_b))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
source = payload["source"]
text = payload["text"]
read_roots = payload.get("read_roots", [])

__LANDLOCK__
landlock_status = _try_install_landlock([(p, 0x1 | 0x4 | 0x8 | 0x10) for p in read_roots])

allowed = set(__ALLOWED__) | {"_strptime", "time"}
real_import = builtins.__import__

def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".", 1)[0]
    if root not in allowed or level:
        raise ValueError(f"unregistered import: {name}")
    return real_import(name, globals, locals, fromlist, level)

safe_builtins = dict(vars(builtins))
for bad in __FORBIDDEN__:
    safe_builtins.pop(bad, None)
safe_builtins["__import__"] = restricted_import

ns = {"__builtins__": safe_builtins}
try:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(compile(source, "wmc-extractor", "exec"), ns)
        if fn_name not in ns or not callable(ns[fn_name]):
            raise ValueError(f"missing callable {fn_name}")
        records = ns[fn_name](text)
    print(json.dumps({"records": records, "landlock": landlock_status}, ensure_ascii=False))
except BaseException as exc:
    print(json.dumps({
        "failure": f"{type(exc).__name__}",
        "detail": str(exc)[:180],
        "landlock": landlock_status,
    }, ensure_ascii=False))
"""


def check_code(source: str, *, fn_name: str = "extract") -> ast.Module:
    """Strictly validate parser Python source via AST allowlist before execution."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("extractor source must be a non-empty string")
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise ValueError(f"extractor source exceeds {MAX_SOURCE_BYTES} UTF-8 bytes")
    tree = ast.parse(source)
    if not any(isinstance(n, ast.FunctionDef) and n.name == fn_name for n in tree.body):
        raise ValueError(f"source must define top-level function {fn_name}(text)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_MODULES:
                    raise ValueError(f"disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if node.level or mod not in ALLOWED_MODULES:
                raise ValueError(f"disallowed from-import: {node.module}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_NAMES:
                raise ValueError(f"forbidden identifier: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
                raise ValueError(f"forbidden attribute: {node.attr}")
    return tree


def _interpreter_read_roots() -> list[str]:
    roots = {
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
        os.path.dirname(os.path.realpath(sys.executable)),
        "/usr/lib",
        "/lib",
        "/lib64",
    }
    return sorted(p for p in roots if p and os.path.exists(p))


def _exec_in_subprocess(
    source: str,
    text: str,
    *,
    fn_name: str = "extract",
    timeout: int = WALL_SECONDS,
    cpu_seconds: int = LIMITS["cpu_seconds"],
) -> dict[str, Any]:
    try:
        check_code(source, fn_name=fn_name)
    except Exception as exc:
        return {"records": None, "failure": "source_gate", "detail": str(exc)[:180]}

    program = (
        _WORKER_TEMPLATE.replace("__LANDLOCK__", _OPTIONAL_LANDLOCK_SNIPPET)
        .replace("__ALLOWED__", repr(sorted(ALLOWED_MODULES)))
        .replace("__FORBIDDEN__", repr(sorted(FORBIDDEN_NAMES)))
    )
    payload = json.dumps(
        {"source": source, "text": text, "read_roots": _interpreter_read_roots()},
        ensure_ascii=False,
    )
    with tempfile.TemporaryDirectory(prefix="wmc-sandbox-") as scratch:
        try:
            proc = subprocess.run(
                [
                    str(sys.executable),
                    "-I",
                    "-B",
                    "-c",
                    program,
                    str(cpu_seconds),
                    str(LIMITS["memory_bytes"]),
                    str(LIMITS["file_bytes"]),
                    fn_name,
                ],
                input=payload,
                text=True,
                capture_output=True,
                cwd=scratch,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {"records": None, "failure": "timeout", "detail": f"exceeded {timeout}s"}

    if proc.returncode != 0:
        return {
            "records": None,
            "failure": "process_limit",
            "detail": (proc.stderr or f"exit={proc.returncode}").strip()[:180],
        }
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"records": None, "failure": "invalid_worker_json", "detail": proc.stdout[:120]}
    if "failure" in out:
        return {
            "records": None,
            "failure": out["failure"],
            "detail": out.get("detail", ""),
            "landlock": out.get("landlock"),
        }
    return {"records": out.get("records"), "failure": None, "landlock": out.get("landlock")}


def run(source: str, text: str, *, timeout: int = WALL_SECONDS) -> dict[str, Any]:
    """Execute a record extractor `extract(text)` in the container-safe bounded sandbox."""
    return _exec_in_subprocess(source, text, fn_name="extract", timeout=timeout)


def run_log_parser(source: str, text: str, *, timeout: int = 10) -> dict[str, Any]:
    """Execute a Loghub parser `parse_logs(text)` in the container-safe bounded sandbox."""
    res = _exec_in_subprocess(source, text, fn_name="parse_logs", timeout=timeout, cpu_seconds=4)
    if res.get("failure") is not None:
        return res
    rows = res.get("records")
    if not isinstance(rows, list) or not rows:
        return {"records": None, "failure": "empty_or_nonlist", "landlock": res.get("landlock")}
    cleaned: list[dict[str, str]] = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("content"), str) or not isinstance(r.get("timestamp"), str):
            return {"records": None, "failure": "bad_log_record_schema", "landlock": res.get("landlock")}
        cleaned.append({"timestamp": r["timestamp"].strip(), "content": r["content"].strip()})
    return {"records": cleaned, "failure": None, "landlock": res.get("landlock")}


def probe_landlock_available() -> str:
    """Return whether Landlock is active or fell back gracefully on this host/container."""
    res = run("def extract(text):\n    return []\n", "a\n\nb\n\nc", timeout=5)
    return str(res.get("landlock") or f"probe_err:{res.get('failure')}")
