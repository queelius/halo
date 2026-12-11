"""Independent A100 evaluations outside the official H200 training and evaluation recipe."""

import sys


def progress(*items):
    """Write incremental progress while the worker owns a GPU or an execution pool."""
    sys.stdout.write(" ".join(map(str, items)) + "\n")
    sys.stdout.flush()
