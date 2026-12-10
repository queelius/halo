"""Evaluate one MBPP phase with bounded memory and a Linux x86-64 syscall allowlist."""

import ast
import builtins
import copy
import ctypes
import errno
import importlib
import json
import os
import platform
import resource
import sys
from types import SimpleNamespace

ALL_ASSERTIONS_PASSED = 10
CANDIDATE_FAILED = 11
ISOLATION_UNAVAILABLE = 125

# Imports needed by MBPP algorithms are resolved before the filesystem is closed.
MODULES = frozenset(
    [
        "__future__",
        "array",
        "bisect",
        "calendar",
        "cmath",
        "collections",
        "collections.abc",
        "copy",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "string",
        "sys",
        "time",
        "typing",
        "unicodedata",
    ]
)


class SandboxUnavailable(Exception):
    """The worker could not install the required kernel isolation."""


def _lock_kernel():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SandboxUnavailable("The MBPP worker requires Linux x86-64 with seccomp")

    # Classic BPF over struct seccomp_data. Only computation, memory management,
    # signal return and process exit remain available. There is no descriptor I/O.
    class Instruction(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Instruction))]

    allow = 0x7FFF0000
    insns = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0)]
    # mmap, mprotect, munmap, brk, rt_sigaction/procmask/return, mremap,
    # madvise, exit, gettimeofday, futex, clock_gettime, exit_group.
    for nr in (9, 10, 11, 12, 13, 14, 15, 25, 28, 60, 96, 202, 228, 231):
        insns.extend([(0x15, 0, 1, nr), (0x06, 0, 0, allow)])
    insns.append((0x06, 0, 0, 0x00050000 | errno.EPERM))
    buf = (Instruction * len(insns))(*(Instruction(*line) for line in insns))
    prog = Program(len(buf), buf)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(prog), 0, 0):
        raise SandboxUnavailable("Failed to install seccomp filter")


def _run(payload):
    code, setup, tests = payload
    trees = [ast.parse(source) for source in (setup, code, *tests)]
    imports = set()
    for tree in trees:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            if isinstance(node, ast.ImportFrom):
                imports.add(node.module)
    if not imports <= MODULES:
        return False
    for name in sorted(imports):
        importlib.import_module(name)

    def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in MODULES:
            raise ImportError(name)
        if name == "sys":
            return SimpleNamespace(maxsize=sys.maxsize, float_info=sys.float_info, version_info=sys.version_info)
        return builtins.__import__(name, globals, locals, fromlist, level)

    scope = dict(vars(builtins), __import__=restricted_import)
    for name in ("open", "input", "breakpoint", "exec", "eval", "compile"):
        scope.pop(name)
    setup_code, solution, *checks = (compile(tree, "<mbpp>", "exec") for tree in trees)
    _lock_kernel()
    for check in checks:
        ns = {"__builtins__": scope.copy(), "__name__": "__main__"}
        exec(setup_code, ns)
        # Each assertion receives fresh fixture arguments, globals and function defaults.
        fixtures = {k: v for k, v in ns.items() if isinstance(v, (list, dict, set, bytearray)) and k != "__builtins__"}
        ns.update(copy.deepcopy(fixtures))
        exec(solution, ns)
        exec(check, ns)
    return True


if __name__ == "__main__":
    try:
        resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        payload = json.load(sys.stdin)
        sys.stdin.close()
    except (OSError, ValueError):
        os._exit(ISOLATION_UNAVAILABLE)
    try:
        result = _run(payload)
    except SandboxUnavailable:
        os._exit(ISOLATION_UNAVAILABLE)
    except BaseException:
        result = False
    os._exit(ALL_ASSERTIONS_PASSED if result else CANDIDATE_FAILED)
