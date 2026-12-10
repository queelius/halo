"""Run a submitted program after dropping filesystem, network and process-creation syscalls."""

import ast
import ctypes
import errno
import importlib
import os
import platform
import resource
import sys

# Resolve computational stdlib imports before closing filesystem access. Importing an
# arbitrary module requested by a candidate before installing seccomp would run its initializer.
MATH_MODULES = frozenset(
    [
        "__future__",
        "abc",
        "array",
        "bisect",
        "calendar",
        "cmath",
        "collections",
        "collections.abc",
        "copy",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "hashlib",
        "heapq",
        "itertools",
        "math",
        "numbers",
        "operator",
        "queue",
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
        raise SandboxUnavailable("The program verifier requires Linux x86-64 with seccomp")

    # Classic BPF over struct seccomp_data. Only computation, memory management,
    # signal return and process exit remain available. Only output descriptors remain open.
    class Instruction(ctypes.Structure):
        _fields_ = [("code", ctypes.c_ushort), ("jt", ctypes.c_ubyte), ("jf", ctypes.c_ubyte), ("k", ctypes.c_uint32)]

    class Program(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(Instruction))]

    allow = 0x7FFF0000
    insns = [(0x20, 0, 0, 4), (0x15, 1, 0, 0xC000003E), (0x06, 0, 0, 0x80000000), (0x20, 0, 0, 0)]
    # mmap, mprotect, munmap, brk, rt_sigaction/procmask/return, mremap,
    # madvise, exit, gettimeofday, futex, clock_gettime, exit_group.
    for nr in (1, 9, 10, 11, 12, 13, 14, 15, 25, 28, 60, 96, 202, 228, 231):
        insns.extend([(0x15, 0, 1, nr), (0x06, 0, 0, allow)])
    insns.append((0x06, 0, 0, 0x00050000 | errno.EPERM))
    buf = (Instruction * len(insns))(*(Instruction(*line) for line in insns))
    prog = Program(len(buf), buf)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(prog), 0, 0):
        raise SandboxUnavailable("Failed to install seccomp filter")


def main():
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20,) * 2)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, 4096))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    code = sys.stdin.read()
    sys.stdin.close()
    try:
        tree = ast.parse(code)
        program = compile(tree, "<solution>", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return 2

    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    for name in sorted(imports & MATH_MODULES):
        importlib.import_module(name)
    _lock_kernel()
    os.write(2, b"ready\n")
    try:
        exec(program, {"__name__": "__main__"})
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return 1
    except BaseException:
        return 1
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    os._exit(main())
