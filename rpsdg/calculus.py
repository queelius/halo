"""Deterministic reverse-process symbolic calculus generator, witness builder, and SymPy verifier.

Designed for stock Halo 1.3.0 environments using ONLY Python stdlib + sympy + numpy
(no antlr4-python3-runtime or lark required for LaTeX parsing).
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import re
import signal
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import sympy as sp

X = sp.Symbol("x", real=True)
_C_NAMES = {"C", "c", "K", "k", "const", "constant"}
_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_OOD_PATH = _DATA_DIR / "ood_integrals_142.jsonl"

_SPLIT_SALTS: dict[str, int] = {
    "train": 100003,
    "val": 200003,
    "test_id": 300007,
    "test_extrap": 400009,
    "fresh": 900001,
}

_KNOWN_FUNCS = (
    "arcsinh",
    "arccosh",
    "arctanh",
    "arsinh",
    "arcosh",
    "artanh",
    "arcsin",
    "arccos",
    "arctan",
    "arccot",
    "asinh",
    "acosh",
    "atanh",
    "asin",
    "acos",
    "atan",
    "acot",
    "sinh",
    "cosh",
    "tanh",
    "coth",
    "sech",
    "csch",
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "exp",
    "log",
    "ln",
    "sqrt",
    "Abs",
)

_FUNC_CANON_MAP: dict[str, str] = {
    "ln": "log",
    "arcsin": "asin",
    "arccos": "acos",
    "arctan": "atan",
    "arccot": "acot",
    "arcsinh": "asinh",
    "arccosh": "acosh",
    "arctanh": "atanh",
    "arsinh": "asinh",
    "arcosh": "acosh",
    "artanh": "atanh",
}

_SYMPY_LOCALS: dict[str, Any] = {
    "x": X,
    "e": sp.E,
    "E": sp.E,
    "pi": sp.pi,
    "ln": sp.log,
    "log": sp.log,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "acot": sp.acot,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "arccot": sp.acot,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "coth": sp.coth,
    "sech": sp.sech,
    "csch": sp.csch,
    "asinh": sp.asinh,
    "acosh": sp.acosh,
    "atanh": sp.atanh,
    "arcsinh": sp.asinh,
    "arccosh": sp.acosh,
    "arctanh": sp.atanh,
    "arsinh": sp.asinh,
    "arcosh": sp.acosh,
    "artanh": sp.atanh,
    "sqrt": sp.sqrt,
    "exp": sp.exp,
    "Abs": sp.Abs,
}


class _VerifyTimeout(Exception):
    pass


@contextmanager
def _time_limit(seconds: float) -> Iterator[None]:
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handler(_signum: int, _frame: object) -> None:
        raise _VerifyTimeout("SymPy verification timed out")

    try:
        old_handler = signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
    except ValueError:
        # Raised when invoked from a non-main thread (e.g. ThreadPoolExecutor).
        yield
        return
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    method: str  # "symbolic", "numeric", "parse_error", "mismatch", "forbidden", "timeout"
    parsed_expr: str | None = None
    max_abs_err: float | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "method": self.method,
            "parsed_expr": self.parsed_expr,
            "max_abs_err": self.max_abs_err,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Box extraction & zero-dependency LaTeX -> SymPy parsing
# ---------------------------------------------------------------------------


def extract_boxed(text: str) -> str | None:
    """Extract the LAST balanced \\boxed{...} expression from model output."""
    if not text:
        return None
    matches: list[str] = []
    idx = 0
    needle = r"\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        start = pos + len(needle)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{" and (i == 0 or text[i - 1] != "\\"):
                depth += 1
            elif ch == "}" and (i == 0 or text[i - 1] != "\\"):
                depth -= 1
            i += 1
        if depth == 0:
            matches.append(text[start : i - 1].strip())
            idx = i
        else:
            break
    return matches[-1] if matches else None


def _read_braced(s: str, pos: int) -> tuple[str, int] | None:
    """Read a balanced {...} group starting at pos (skipping leading whitespace)."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n or s[pos] != "{":
        return None
    depth = 1
    i = pos + 1
    while i < n and depth > 0:
        if s[i] == "{" and s[i - 1] != "\\":
            depth += 1
        elif s[i] == "}" and s[i - 1] != "\\":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return s[pos + 1 : i - 1], i


def _read_latex_atom(s: str, pos: int) -> tuple[str, int] | None:
    """Read a single LaTeX argument: {...}, (...), \\cmd, number, or single char."""
    n = len(s)
    while pos < n and s[pos].isspace():
        pos += 1
    if pos >= n:
        return None
    if s[pos] == "{":
        return _read_braced(s, pos)
    if s[pos] == "(":
        depth = 1
        i = pos + 1
        while i < n and depth > 0:
            if s[i] == "(":
                depth += 1
            elif s[i] == ")":
                depth -= 1
            i += 1
        if depth == 0:
            return s[pos : i], i
        return None
    if s[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    m_num = re.match(r"\d+(?:\.\d+)?", s[pos:])
    if m_num:
        return m_num.group(0), pos + len(m_num.group(0))
    return s[pos], pos + 1


def _replace_fracs(s: str) -> str:
    """Convert \\frac{a}{b} (including nested and single-token \\frac12) into ((a)/(b))."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith(r"\frac", i) and (i + 5 == n or not s[i + 5].isalpha()):
            res1 = _read_latex_atom(s, i + 5)
            if res1 is not None:
                num, p1 = res1
                res2 = _read_latex_atom(s, p1)
                if res2 is not None:
                    den, p2 = res2
                    out.append(f"(({_replace_fracs(num)})/({_replace_fracs(den)}))")
                    i = p2
                    continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _replace_sqrts(s: str) -> str:
    """Convert \\sqrt{a} -> sqrt(a) and \\sqrt[n]{a} -> ((a)**(1/(n)))."""
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s.startswith(r"\sqrt", i) and (i + 5 == n or not s[i + 5].isalpha()):
            j = i + 5
            while j < n and s[j].isspace():
                j += 1
            root_idx: str | None = None
            if j < n and s[j] == "[":
                end_b = s.find("]", j + 1)
                if end_b != -1:
                    root_idx = s[j + 1 : end_b].strip()
                    j = end_b + 1
            res = _read_latex_atom(s, j)
            if res is not None:
                inner, p_end = res
                inner_conv = _replace_sqrts(inner)
                if root_idx is not None:
                    out.append(f"(({inner_conv})**(1/({root_idx})))")
                else:
                    out.append(f"sqrt({inner_conv})")
                i = p_end
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _clean_latex_basic(raw: str) -> str:
    """Normalize common LaTeX idioms before symbolic parsing."""
    s = raw.strip()
    for prefix, suffix in [(r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")]:
        if s.startswith(prefix) and s.endswith(suffix):
            s = s[len(prefix) : -len(suffix)].strip()

    # Take RHS of equations such as "\int f(x) dx = F(x) + C" or "F(x) = ...".
    if "=" in s:
        rhs = s.split("=")[-1].strip()
        if rhs:
            s = rhs

    for tok in (
        r"\left",
        r"\right",
        r"\Biggl",
        r"\Biggr",
        r"\biggl",
        r"\biggr",
        r"\Bigl",
        r"\Bigr",
        r"\bigl",
        r"\bigr",
        r"\Bigg",
        r"\bigg",
        r"\Big",
        r"\big",
        r"\displaystyle",
    ):
        s = s.replace(tok, "")

    s = s.replace(r"\,", " ").replace(r"\;", " ").replace(r"\!", " ").replace(r"\:", " ")
    s = s.replace(r"\quad", " ").replace(r"\qquad", " ")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("·", "*").replace("×", "*")
    s = s.replace("−", "-")
    s = re.sub(r"\\text\{[^}]*\}", "", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\operatorname\{([^}]*)\}", r"\\\1", s)

    # Inverse trig / hyperbolic aliases
    s = s.replace(r"\sin^{-1}", r"\asin").replace(r"\cos^{-1}", r"\acos").replace(r"\tan^{-1}", r"\atan")
    s = s.replace(r"\sinh^{-1}", r"\asinh").replace(r"\cosh^{-1}", r"\acosh").replace(r"\tanh^{-1}", r"\atanh")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")

    # Replace \ln|...| or \log|...| with \ln(...) for smooth symbolic differentiation
    s = re.sub(r"(\\ln|\\log)\s*\|\s*([^|]+?)\s*\|", r"\1(\2)", s)
    s = re.sub(r"(\\ln|\\log)\s*\\lvert\s*(.+?)\s*\\rvert", r"\1(\2)", s)
    s = re.sub(r"\\lvert\s*(.+?)\s*\\rvert", r"Abs(\1)", s)
    s = re.sub(r"\|\s*([^|]+?)\s*\|", r"Abs(\1)", s)

    # Strip trailing "+ C", "- C", "+ c", "+ K"
    s = re.sub(r"[\+\-]\s*[CcKk]\s*$", "", s).strip()
    return s.rstrip(".,;")


def _wrap_trig_powers(s: str) -> str:
    """Convert \\sin^2(x), sin^{3}(2x), \\ln^2 x into (sin(x))**2, (log(x))**2."""
    fn_alt = "|".join(_KNOWN_FUNCS)
    pattern = re.compile(rf"\\?({fn_alt})\s*\^\s*(\{{[^{{}}]+\}}|-?\d+)")

    def _transform(text: str) -> str:
        out: list[str] = []
        pos = 0
        for m in pattern.finditer(text):
            if m.start() < pos:
                continue
            out.append(text[pos : m.start()])
            fn = _FUNC_CANON_MAP.get(m.group(1), m.group(1))
            exp_raw = m.group(2).strip()
            if exp_raw.startswith("{") and exp_raw.endswith("}"):
                exp_raw = exp_raw[1:-1].strip()
            arg_res = _read_latex_atom(text, m.end())
            if arg_res is None:
                out.append(m.group(0))
                pos = m.end()
                continue
            arg_str, arg_end = arg_res
            if not (arg_str.startswith("(") and arg_str.endswith(")")):
                arg_str = f"({arg_str})"
            out.append(f"(({fn}{arg_str})**({exp_raw}))")
            pos = arg_end
        out.append(text[pos:])
        return "".join(out)

    prev = None
    cur = s
    while cur != prev:
        prev = cur
        cur = _transform(cur)
    return cur


def _wrap_bare_func_args(s: str) -> str:
    """Convert bare function calls like `sin 2x` or `log x` (without parens) into `sin(2x)`."""
    fn_alt = "|".join(_KNOWN_FUNCS)
    # Match function name NOT followed by '('
    pattern = re.compile(rf"\b({fn_alt})\b(?!\s*\()")
    out: list[str] = []
    pos = 0
    n = len(s)
    while pos < n:
        m = pattern.search(s, pos)
        if not m:
            out.append(s[pos:])
            break
        out.append(s[pos : m.start()])
        fn = _FUNC_CANON_MAP.get(m.group(1), m.group(1))
        j = m.end()
        while j < n and s[j].isspace():
            j += 1
        # Capture simple argument: optional digits/x/pi with optional power, e.g., 2*x, x**2, 3x
        m_arg = re.match(r"([+-]?(?:\d+\s*\*?\s*)?(?:pi\b|x)(?:\s*(?:\*\*|\^)\s*(?:\([^()]+\)|\d+))?|\d+)", s[j:])
        if m_arg:
            out.append(f"{fn}({m_arg.group(1).strip()})")
            pos = j + len(m_arg.group(1))
        else:
            out.append(fn)
            pos = m.end()
    return "".join(out)


def _insert_implicit_mul(s: str) -> str:
    """Insert explicit '*' for implicit math multiplication without breaking function calls."""
    # Protect multi-letter known identifiers so we never split `sin`, `exp`, `sqrt`, `pi`, `Abs`
    ident_set = set(_KNOWN_FUNCS) | {"pi", "Abs", "E"}
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if s.startswith("**", i):
            tokens.append(("OP", "**"))
            i += 2
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and s[i + 1].isdigit()):
            m = re.match(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", s[i:])
            if m is None:
                raise ValueError("Unsupported numeral")
            tokens.append(("NUM", m.group(0)))
            i += len(m.group(0))
            continue
        if ch.isalpha():
            m = re.match(r"[A-Za-z]+", s[i:])
            if m is None:
                raise ValueError("Unsupported identifier")
            word = m.group(0)
            if word in ident_set:
                kind = "CONST" if word in ("pi", "E") else "FUNC"
                tokens.append((kind, _FUNC_CANON_MAP.get(word, word)))
            else:
                # Only recognized one-letter symbols can stand for a
                # product here. An unknown word is not a string of factors.
                if not all(c in _C_NAMES or c in _SYMPY_LOCALS for c in word):
                    raise ValueError("Unknown identifier")
                for c in word:
                    tokens.append(("VAR", c))
            i += len(word)
            continue
        if ch in "()":
            tokens.append((ch, ch))
            i += 1
            continue
        tokens.append(("OP", ch))
        i += 1

    out: list[str] = []
    for idx, (k, v) in enumerate(tokens):
        if idx > 0:
            pk, _ = tokens[idx - 1]
            # Insert '*' between adjacent factors:
            # NUM/VAR/CONST/')' followed by VAR/CONST/FUNC/'('
            if pk in ("NUM", "VAR", "CONST", ")") and k in ("VAR", "CONST", "FUNC", "("):
                out.append("*")
            elif pk == ")" and k == "NUM":
                out.append("*")
        out.append(v)
    return "".join(out)


def latex_to_sympy_str(raw: str) -> str:
    """Pure-Python converter from LaTeX math string to SymPy-parseable expression string."""
    s = _clean_latex_basic(raw)
    s = _replace_fracs(s)
    s = _replace_sqrts(s)
    s = _wrap_trig_powers(s)

    # Convert remaining \funcname commands (e.g. \sin, \ln, \pi)
    s = re.sub(r"\\([A-Za-z]+)", lambda m: " " + _FUNC_CANON_MAP.get(m.group(1), m.group(1)) + " ", s)
    # Replace LaTeX braces with parentheses and ^ with **
    s = s.replace("{", "(").replace("}", ")").replace("^", "**")
    # Handle `e**u` -> `E**u` and bare `sin 2x`
    s = _wrap_bare_func_args(s)
    s = _insert_implicit_mul(s)
    return s


def _normalize_parsed_expr(expr: sp.Expr) -> sp.Expr | None:
    """Normalize symbols (e -> E, x -> X, drop integration constants, fix log(|u|))."""
    if not isinstance(expr, sp.Basic):
        return None
    subs_map: dict[sp.Basic, sp.Basic] = {}
    for sym in expr.free_symbols:
        if sym.name == "x":
            subs_map[sym] = X
        elif sym.name == "e":
            subs_map[sym] = sp.E
        elif sym.name in _C_NAMES:
            subs_map[sym] = sp.Integer(0)
        elif sym.name == "pi":
            subs_map[sym] = sp.pi
    if subs_map:
        expr = expr.subs(subs_map)

    func_map = {
        "asinh": sp.asinh,
        "acosh": sp.acosh,
        "atanh": sp.atanh,
        "arcsinh": sp.asinh,
        "arccosh": sp.acosh,
        "arctanh": sp.atanh,
        "arsinh": sp.asinh,
        "arcosh": sp.acosh,
        "artanh": sp.atanh,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "acot": sp.acot,
        "arccot": sp.acot,
        "ln": sp.log,
        "exp": sp.exp,
        "sec": sp.sec,
        "csc": sp.csc,
        "cot": sp.cot,
    }
    changed = True
    while changed:
        changed = False
        for fn in list(expr.atoms(sp.Function)):
            fname = fn.func.__name__
            if type(fn.func).__name__ != "UndefinedFunction":
                continue
            if fname == "x" and len(fn.args) == 1:
                expr = expr.subs(fn, X * fn.args[0])
                changed = True
            elif fname in func_map:
                expr = expr.subs(fn, func_map[fname](*fn.args))
                changed = True

    expr = expr.replace(
        lambda e: isinstance(e, sp.log) and isinstance(e.args[0], sp.Abs),
        lambda e: sp.log(e.args[0].args[0]),
    )
    return expr


def _math_expression(source: str) -> sp.Expr:
    """Build a scalar expression from the supported arithmetic grammar.

    Both the direct syntax and the LaTeX converter reach this parser. Neither
    passes model-provided strings to an expression evaluator. Names must
    belong to the calculus vocabulary and a call must name a math function.
    """
    tree = ast.parse(source, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 1024:
        raise ValueError("Expression too large")

    def build(node: ast.expr) -> sp.Expr:
        match node:
            case ast.Name(id=name):
                if name in _C_NAMES:
                    return sp.Integer(0)
                value = _SYMPY_LOCALS.get(name)
                if isinstance(value, sp.Expr):
                    return value
                if value is None and len(name) == 1 and name.isascii() and name.isalpha():
                    # Keep other variables visible to the free-symbol rejection.
                    return sp.Symbol(name)
            case ast.Constant(value=number) if type(number) in (int, float):
                if isinstance(number, int) and number.bit_length() <= 512:
                    return sp.Integer(number)
                if isinstance(number, float) and math.isfinite(number):
                    literal = ast.get_source_segment(source, node)
                    if literal is not None and len(literal) <= 64:
                        _, _, exponent = literal.lower().partition("e")
                        if exponent and abs(int(exponent)) > 308:
                            raise ValueError("Numeric literal out of range")
                        return sp.Rational(literal)
            case ast.UnaryOp(op=ast.USub(), operand=term):
                return -build(term)
            case ast.UnaryOp(op=ast.UAdd(), operand=term):
                return build(term)
            case ast.BinOp(left=left, op=op, right=right):
                a, b = build(left), build(right)
                match op:
                    case ast.Add():
                        return a + b
                    case ast.Sub():
                        return a - b
                    case ast.Mult():
                        return a * b
                    case ast.Div():
                        return a / b
                    case ast.Pow():
                        if isinstance(b, sp.Rational) and (abs(b.p) > 1024 or b.q > 1024):
                            raise ValueError("Exponent out of range")
                        if isinstance(a, sp.Rational) and isinstance(b, sp.Integer):
                            if max(a.p.bit_length(), a.q.bit_length()) * abs(int(b)) > 16384:
                                raise ValueError("Numeric result too large")
                        return a**b
            case ast.Call(func=ast.Name(id=name), args=[arg], keywords=[]):
                func = _SYMPY_LOCALS.get(name)
                if callable(func):
                    return func(build(arg))
                if name == "x":
                    return X * build(arg)
        raise ValueError("Expected scalar arithmetic")

    return build(tree.body)


def parse_candidate_expr(expr_str: str) -> sp.Expr | None:
    """Parse ordinary arithmetic and the supported LaTeX subset deterministically."""
    if not expr_str or not expr_str.strip() or len(expr_str) > 8192:
        return None
    raw = expr_str.strip()
    for direct in (True, False):
        try:
            if direct and ("\\" in raw or "{" in raw):
                continue
            source = raw.replace("^", "**") if direct else latex_to_sympy_str(raw)
            if source:
                norm = _normalize_parsed_expr(_math_expression(source))
                if norm is not None:
                    return norm
        except _VerifyTimeout:
            raise
        except (ArithmeticError, SyntaxError, TypeError, ValueError, RecursionError, IndexError, NotImplementedError):
            continue
    return None


def _has_forbidden_constructs(expr: sp.Expr) -> str | None:
    if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        return "contains non-finite value"
    for atom in expr.atoms(sp.Integral, sp.Derivative, sp.Subs, sp.Piecewise):
        return f"contains forbidden {type(atom).__name__}"
    extra_syms = {s.name for s in expr.free_symbols} - {"x"}
    if extra_syms:
        return f"unexpected free symbols: {sorted(extra_syms)}"
    for fn in expr.atoms(sp.Function):
        if type(fn.func).__name__ == "UndefinedFunction":
            return f"undefined function: {fn.func.__name__}"
    return None


def _numeric_check_diff(
    cand_deriv: sp.Expr,
    target_f: sp.Expr,
    *,
    n_points: int = 12,
    tol: float = 1e-6,
    seed: int = 20261207,
) -> tuple[bool, float | None, str]:
    """Check cand_deriv(x) == target_f(x) across real + complex probe sets."""
    rng = np.random.default_rng(seed)
    probe_sets: list[list[complex]] = [
        [float(v) for v in rng.uniform(0.15, 0.85, size=n_points)],
        [float(v) for v in rng.uniform(1.3, 3.7, size=n_points)],
        [float(v) for v in rng.uniform(-0.85, -0.15, size=n_points)],
    ]
    # Only include complex probes when neither derivative nor target contains real-only Abs/sign
    if not (cand_deriv.has(sp.Abs, sp.sign) or target_f.has(sp.Abs, sp.sign)):
        probe_sets.append(
            [complex(r, i) for r, i in zip(rng.uniform(0.3, 2.1, size=n_points), rng.uniform(0.2, 1.4, size=n_points))]
        )
    try:
        fn_cand = sp.lambdify(X, cand_deriv, modules=["mpmath"])
        fn_targ = sp.lambdify(X, target_f, modules=["mpmath"])
    except Exception as exc:
        return False, None, f"lambdify failed: {exc}"

    total_valid = 0
    overall_max_err = 0.0
    for pts in probe_sets:
        for pt in pts:
            try:
                v_c = complex(fn_cand(pt))
                v_t = complex(fn_targ(pt))
            except Exception:
                continue
            if not (
                math.isfinite(v_c.real)
                and math.isfinite(v_c.imag)
                and math.isfinite(v_t.real)
                and math.isfinite(v_t.imag)
            ):
                continue
            if isinstance(pt, float) and (abs(v_c.imag) > 1e-6 or abs(v_t.imag) > 1e-6):
                continue
            scale = max(1.0, abs(v_t))
            if scale > 1e8:
                continue
            err = abs(v_c - v_t) / scale
            total_valid += 1
            overall_max_err = max(overall_max_err, err)
            if err > tol:
                return False, err, f"numeric mismatch (max rel err={err:.3e})"

    if total_valid < 6:
        return False, None, f"insufficient finite probe points ({total_valid})"
    return True, overall_max_err, f"numeric agreement on {total_valid} points"


def verify_antiderivative(
    integrand: sp.Expr | str,
    candidate: sp.Expr | str,
    *,
    timeout_s: float = 4.0,
    allow_symbolic_fallback: bool = True,
) -> VerifyResult:
    """Verify that d/dx(candidate) == integrand via exact symbolic + numeric SymPy checks."""
    f_expr = integrand if isinstance(integrand, sp.Expr) else parse_candidate_expr(integrand)
    if f_expr is None:
        return VerifyResult(ok=False, method="parse_error", reason="failed to parse integrand")

    F_expr = candidate if isinstance(candidate, sp.Expr) else parse_candidate_expr(candidate)
    if F_expr is None:
        return VerifyResult(ok=False, method="parse_error", reason="failed to parse candidate")

    forbid = _has_forbidden_constructs(F_expr)
    if forbid is not None:
        return VerifyResult(ok=False, method="forbidden", parsed_expr=str(F_expr), reason=forbid)

    try:
        with _time_limit(timeout_s):
            dF = sp.diff(F_expr, X)
            diff_expr = dF - f_expr

            if diff_expr == 0:
                return VerifyResult(ok=True, method="symbolic", parsed_expr=str(F_expr), max_abs_err=0.0)
            if sp.expand(diff_expr) == 0 or sp.cancel(diff_expr) == 0:
                return VerifyResult(ok=True, method="symbolic", parsed_expr=str(F_expr), max_abs_err=0.0)

            num_ok, max_err, reason = _numeric_check_diff(dF, f_expr)
            if not num_ok:
                if allow_symbolic_fallback and "insufficient finite" in reason:
                    if sp.simplify(diff_expr) == 0:
                        return VerifyResult(ok=True, method="symbolic", parsed_expr=str(F_expr), max_abs_err=0.0)
                return VerifyResult(
                    ok=False,
                    method="mismatch",
                    parsed_expr=str(F_expr),
                    max_abs_err=max_err,
                    reason=reason,
                )

            try:
                with _time_limit(min(1.5, timeout_s / 2)):
                    if sp.trigsimp(sp.together(diff_expr)) == 0 or sp.simplify(diff_expr) == 0:
                        return VerifyResult(ok=True, method="symbolic", parsed_expr=str(F_expr), max_abs_err=0.0)
            except _VerifyTimeout:
                pass

            return VerifyResult(
                ok=True,
                method="numeric",
                parsed_expr=str(F_expr),
                max_abs_err=max_err,
                reason=reason,
            )
    except _VerifyTimeout:
        return VerifyResult(ok=False, method="timeout", parsed_expr=str(F_expr), reason="verification timed out")
    except Exception as exc:
        return VerifyResult(ok=False, method="parse_error", parsed_expr=str(F_expr), reason=str(exc))


def verify_calculus_response(
    integrand: sp.Expr | str,
    response_text: str,
    *,
    reasoning_text: str = "",
    timeout_s: float = 4.0,
) -> VerifyResult:
    """Extract \\boxed{...} from content (falling back to reasoning_text if missing) and verify."""
    boxed = extract_boxed(response_text)
    if boxed is None and reasoning_text:
        boxed = extract_boxed(reasoning_text)
    if boxed is None:
        return VerifyResult(ok=False, method="parse_error", reason="no \\boxed{...} found")
    return verify_antiderivative(integrand, boxed, timeout_s=timeout_s)


_HINDSIGHT_PATTERNS = [
    re.compile(r"\btarget antiderivative\b", re.IGNORECASE),
    re.compile(r"\bdifferentiation tree\b", re.IGNORECASE),
    re.compile(r"\breverse process\b", re.IGNORECASE),
    re.compile(r"\bwe (already )?know (the )?(answer|antiderivative|result)\b", re.IGNORECASE),
    re.compile(r"\bwe know the answer is\b", re.IGNORECASE),
    re.compile(r"\bworking backward(s)? from the (?:(?:given|target)\s+)?(answer|antiderivative)\b", re.IGNORECASE),
    re.compile(r"\bfrom the (given|provided) (trace|derivative tree|antiderivative|witness|hint)\b", re.IGNORECASE),
    re.compile(r"\bprivate (symbolic|compact|known|strategy|diagnostic) (witness|hint|reference)\b", re.IGNORECASE),
    re.compile(
        r"\b(private\s+witness|the\s+witness|matching\s+witness|witness\s+says|witness\s+gives|"
        r"witness\s+table|private\s+hint|the\s+hint|hint\s+says|oracle)\b",
        re.IGNORECASE,
    ),
]


def detect_hindsight_leak(text: str) -> str | None:
    """Return the matched hindsight-spoiler phrase if present, else None."""
    for pat in _HINDSIGHT_PATTERNS:
        m = pat.search(text)
        if m:
            return m.group(0)
    return None


# ---------------------------------------------------------------------------
# Structured differentiation tree & compact witness renderer
# ---------------------------------------------------------------------------


def _fast_simplify(expr: sp.Expr, *, timeout_s: float = 1.5, allow_full: bool = False) -> sp.Expr:
    if not allow_full or expr.count_ops() > 35:
        try:
            with _time_limit(min(0.5, timeout_s)):
                return sp.cancel(sp.expand(expr)) if expr.count_ops() <= 30 else sp.cancel(expr)
        except Exception:
            return expr
    try:
        with _time_limit(timeout_s):
            return sp.simplify(expr)
    except Exception:
        try:
            return sp.cancel(expr)
        except Exception:
            return expr


@dataclass
class DiffNode:
    rule: str
    expr_str: str
    expr_latex: str
    deriv_unsimplified_str: str
    deriv_unsimplified_latex: str
    deriv_simplified_str: str
    deriv_simplified_latex: str
    detail: str = ""
    reverse_hint: str = ""
    children: list["DiffNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "expr_str": self.expr_str,
            "expr_latex": self.expr_latex,
            "deriv_unsimplified_str": self.deriv_unsimplified_str,
            "deriv_unsimplified_latex": self.deriv_unsimplified_latex,
            "deriv_simplified_str": self.deriv_simplified_str,
            "deriv_simplified_latex": self.deriv_simplified_latex,
            "detail": self.detail,
            "reverse_hint": self.reverse_hint,
            "children": [c.to_dict() for c in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffNode":
        return cls(
            rule=data["rule"],
            expr_str=data["expr_str"],
            expr_latex=data["expr_latex"],
            deriv_unsimplified_str=data["deriv_unsimplified_str"],
            deriv_unsimplified_latex=data["deriv_unsimplified_latex"],
            deriv_simplified_str=data["deriv_simplified_str"],
            deriv_simplified_latex=data["deriv_simplified_latex"],
            detail=data.get("detail", ""),
            reverse_hint=data.get("reverse_hint", ""),
            children=[cls.from_dict(c) for c in data.get("children", [])],
        )


@dataclass
class DiffTrace:
    antiderivative_str: str
    antiderivative_latex: str
    raw_integrand_str: str
    raw_integrand_latex: str
    integrand_str: str
    integrand_latex: str
    root: DiffNode
    had_cancellation: bool
    had_fraction_combine: bool
    rules_used: list[str]
    reverse_techniques: list[str]
    tree_depth: int
    node_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "antiderivative_str": self.antiderivative_str,
            "antiderivative_latex": self.antiderivative_latex,
            "raw_integrand_str": self.raw_integrand_str,
            "raw_integrand_latex": self.raw_integrand_latex,
            "integrand_str": self.integrand_str,
            "integrand_latex": self.integrand_latex,
            "root": self.root.to_dict(),
            "had_cancellation": self.had_cancellation,
            "had_fraction_combine": self.had_fraction_combine,
            "rules_used": self.rules_used,
            "reverse_techniques": self.reverse_techniques,
            "tree_depth": self.tree_depth,
            "node_count": self.node_count,
        }

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "DiffTrace":
        tree_dict = row.get("diff_tree") or row.get("root")
        if tree_dict is None:
            raise ValueError("Row missing diff_tree/root")
        return cls(
            antiderivative_str=row["antiderivative_str"],
            antiderivative_latex=row["antiderivative_latex"],
            raw_integrand_str=row["raw_integrand_str"],
            raw_integrand_latex=row["raw_integrand_latex"],
            integrand_str=row["integrand_str"],
            integrand_latex=row["integrand_latex"],
            root=DiffNode.from_dict(tree_dict),
            had_cancellation=bool(row.get("had_cancellation", False)),
            had_fraction_combine=bool(row.get("had_fraction_combine", False)),
            rules_used=list(row.get("rules_used", [])),
            reverse_techniques=list(row.get("reverse_techniques", [])),
            tree_depth=int(row.get("tree_depth", 1)),
            node_count=int(row.get("node_count", 1)),
        )


def _safe_latex(expr: sp.Expr) -> str:
    return sp.latex(expr, ln_notation=True)


def _node(
    rule: str,
    expr: sp.Expr,
    raw_deriv: sp.Expr,
    *,
    detail: str = "",
    reverse_hint: str = "",
    children: list[DiffNode] | None = None,
) -> DiffNode:
    simp = _fast_simplify(raw_deriv, timeout_s=0.5, allow_full=False)
    return DiffNode(
        rule=rule,
        expr_str=str(expr),
        expr_latex=_safe_latex(expr),
        deriv_unsimplified_str=str(raw_deriv),
        deriv_unsimplified_latex=_safe_latex(raw_deriv),
        deriv_simplified_str=str(simp),
        deriv_simplified_latex=_safe_latex(simp),
        detail=detail,
        reverse_hint=reverse_hint,
        children=children or [],
    )


def _is_const(expr: sp.Expr) -> bool:
    return not expr.has(X)


def _diff_ast(expr: sp.Expr) -> tuple[sp.Expr, DiffNode]:
    if _is_const(expr):
        d = sp.Integer(0)
        return d, _node("ConstantRule", expr, d, detail="d/dx(const) = 0", reverse_hint="constant_of_integration")
    if expr == X:
        d = sp.Integer(1)
        return d, _node("VariableRule", expr, d, detail="d/dx(x) = 1", reverse_hint="elementary")

    if isinstance(expr, sp.Add):
        children: list[DiffNode] = []
        raw_terms: list[sp.Expr] = []
        for arg in expr.args:
            d_arg, n_arg = _diff_ast(arg)
            children.append(n_arg)
            raw_terms.append(d_arg)
        raw_d = sp.Add(*raw_terms, evaluate=False)
        has_log_or_pole = any(
            arg.has(sp.log)
            or arg.has(sp.atan)
            or any(isinstance(p, sp.Pow) and p.exp.is_negative for p in arg.atoms(sp.Pow))
            for arg in expr.args
        )
        hint = "linearity_or_partial_fractions" if has_log_or_pole and len(expr.args) >= 2 else "linearity"
        return sp.Add(*raw_terms), _node(
            "SumRule",
            expr,
            raw_d,
            detail=f"Differentiate {len(expr.args)} additive terms separately",
            reverse_hint=hint,
            children=children,
        )

    if isinstance(expr, sp.Mul):
        const_factors: list[sp.Expr] = []
        num_factors: list[sp.Expr] = []
        den_factors: list[sp.Expr] = []
        for arg in expr.args:
            if _is_const(arg):
                const_factors.append(arg)
            elif isinstance(arg, sp.Pow) and arg.exp.is_Number and arg.exp < 0:
                den_factors.append(sp.Pow(arg.base, -arg.exp))
            else:
                num_factors.append(arg)

        if const_factors:
            c = sp.Mul(*const_factors)
            rest = sp.Mul(*[a for a in expr.args if not _is_const(a)])
            d_rest, n_rest = _diff_ast(rest)
            raw_d = sp.Mul(c, d_rest, evaluate=False)
            return c * d_rest, _node(
                "ConstantMultipleRule",
                expr,
                raw_d,
                detail=f"Pull out constant factor c = {c}",
                reverse_hint="constant_factor",
                children=[n_rest],
            )

        if num_factors and den_factors:
            u = sp.Mul(*num_factors)
            v = sp.Mul(*den_factors)
            du, nu = _diff_ast(u)
            dv, nv = _diff_ast(v)
            raw_d = (du * v - u * dv) / (v**2)
            return raw_d, _node(
                "QuotientRule",
                expr,
                raw_d,
                detail=f"Quotient rule with numerator u = {u} and denominator v = {v}",
                reverse_hint="quotient_or_substitution",
                children=[nu, nv],
            )

        factors = list(expr.args)
        u = factors[0]
        v = sp.Mul(*factors[1:])
        du, nu = _diff_ast(u)
        dv, nv = _diff_ast(v)
        raw_d = sp.Add(sp.Mul(du, v, evaluate=False), sp.Mul(u, dv, evaluate=False), evaluate=False)
        return du * v + u * dv, _node(
            "ProductRule",
            expr,
            raw_d,
            detail=f"Product rule on u = {u} and v = {v}",
            reverse_hint=f"integration_by_parts(u={u}, v={v})",
            children=[nu, nv],
        )

    if isinstance(expr, sp.Pow):
        base, exp_part = expr.args
        if _is_const(exp_part):
            if base == X:
                d = exp_part * (X ** (exp_part - 1))
                return d, _node(
                    "PowerRule",
                    expr,
                    d,
                    detail=f"d/dx(x^{exp_part}) = {exp_part} x^{exp_part - 1}",
                    reverse_hint="power_rule",
                )
            d_inner, n_inner = _diff_ast(base)
            outer_d = exp_part * (base ** (exp_part - 1))
            raw_d = sp.Mul(outer_d, d_inner, evaluate=False)
            rule_name = "SqrtChainRule" if exp_part == sp.Rational(1, 2) else "PowerChainRule"
            return outer_d * d_inner, _node(
                rule_name,
                expr,
                raw_d,
                detail=f"Chain + power rule with inner u = {base}, exponent n = {exp_part}",
                reverse_hint=f"u_substitution(u={base})",
                children=[n_inner],
            )
        if _is_const(base):
            d_inner, n_inner = _diff_ast(exp_part)
            outer_d = expr * sp.log(base)
            raw_d = sp.Mul(outer_d, d_inner, evaluate=False)
            return outer_d * d_inner, _node(
                "ExpChainRule",
                expr,
                raw_d,
                detail=f"Exponential rule for {base}^u with u = {exp_part}",
                reverse_hint=f"u_substitution(u={exp_part})",
                children=[n_inner],
            )
        d = sp.diff(expr, X)
        return d, _node("LogarithmicDiffRule", expr, d, detail="d/dx(u^v)", reverse_hint="logarithmic_pattern")

    if len(expr.args) == 1:
        inner = expr.args[0]
        fn = expr.func
        outer_deriv_map: dict[Any, tuple[str, sp.Expr, str]] = {
            sp.exp: ("ExpRule", sp.exp(inner), "exp_pattern"),
            sp.log: ("LogRule", sp.Integer(1) / inner, "log_or_partial_fractions"),
            sp.sin: ("TrigRule", sp.cos(inner), "trig_pattern"),
            sp.cos: ("TrigRule", -sp.sin(inner), "trig_pattern"),
            sp.tan: ("TrigRule", sp.sec(inner) ** 2, "trig_pattern"),
            sp.cot: ("TrigRule", -(sp.csc(inner) ** 2), "trig_pattern"),
            sp.sec: ("TrigRule", sp.sec(inner) * sp.tan(inner), "trig_pattern"),
            sp.csc: ("TrigRule", -sp.csc(inner) * sp.cot(inner), "trig_pattern"),
            sp.asin: ("InverseTrigRule", sp.Integer(1) / sp.sqrt(1 - inner**2), "inverse_trig_or_trig_sub"),
            sp.acos: ("InverseTrigRule", -sp.Integer(1) / sp.sqrt(1 - inner**2), "inverse_trig_or_trig_sub"),
            sp.atan: ("InverseTrigRule", sp.Integer(1) / (1 + inner**2), "arctan_or_partial_fractions"),
            sp.sinh: ("HyperbolicRule", sp.cosh(inner), "hyperbolic_pattern"),
            sp.cosh: ("HyperbolicRule", sp.sinh(inner), "hyperbolic_pattern"),
            sp.tanh: ("HyperbolicRule", sp.Integer(1) / (sp.cosh(inner) ** 2), "hyperbolic_pattern"),
            sp.asinh: ("InverseHyperbolicRule", sp.Integer(1) / sp.sqrt(inner**2 + 1), "hyperbolic_sub"),
            sp.acosh: ("InverseHyperbolicRule", sp.Integer(1) / sp.sqrt(inner**2 - 1), "hyperbolic_sub"),
            sp.atanh: ("InverseHyperbolicRule", sp.Integer(1) / (1 - inner**2), "partial_fractions_or_atanh"),
        }
        if fn in outer_deriv_map:
            base_rule, outer_d, base_hint = outer_deriv_map[fn]
            if inner == X:
                return outer_d, _node(
                    base_rule,
                    expr,
                    outer_d,
                    detail=f"Direct derivative of {fn.__name__}(x)",
                    reverse_hint=base_hint,
                )
            d_inner, n_inner = _diff_ast(inner)
            raw_d = sp.Mul(outer_d, d_inner, evaluate=False)
            return outer_d * d_inner, _node(
                f"ChainRule({base_rule})",
                expr,
                raw_d,
                detail=f"Chain rule: outer {fn.__name__}(u) with inner u = {inner}",
                reverse_hint=f"u_substitution(u={inner}); {base_hint}",
                children=[n_inner],
            )

    d = sp.diff(expr, X)
    return d, _node("SymbolicDiff", expr, d, detail="General symbolic differentiation", reverse_hint="general")


def _collect_stats(node: DiffNode) -> tuple[list[str], set[str], int, int]:
    rules = [node.rule]
    techs: set[str] = set()
    if "ChainRule" in node.rule or "u_substitution" in node.reverse_hint:
        techs.add("u-substitution")
    if node.rule == "ProductRule":
        techs.add("integration-by-parts")
    if node.rule == "QuotientRule":
        techs.add("quotient-rewrite")
    if "InverseTrig" in node.rule or "trig_sub" in node.reverse_hint:
        techs.add("inverse-trig-or-trig-sub")
    if "LogRule" in node.rule:
        techs.add("logarithmic")
    if "TrigRule" in node.rule:
        techs.add("trigonometric")
    if "Hyperbolic" in node.rule:
        techs.add("hyperbolic")

    max_child_depth = 0
    total_nodes = 1
    for ch in node.children:
        c_rules, c_techs, c_depth, c_nodes = _collect_stats(ch)
        rules.extend(c_rules)
        techs.update(c_techs)
        max_child_depth = max(max_child_depth, c_depth)
        total_nodes += c_nodes
    return rules, techs, 1 + max_child_depth, total_nodes


def build_diff_trace(
    antiderivative: sp.Expr,
    *,
    combine_fractions: bool = False,
    trig_simplify: bool = False,
) -> DiffTrace:
    """Differentiate F(x) -> f(x) step-by-step, recording cancellations and reverse techniques."""
    raw_deriv, root = _diff_ast(antiderivative)
    raw_expanded = sp.expand(raw_deriv)

    if combine_fractions:
        integrand = sp.cancel(sp.together(raw_deriv))
    elif trig_simplify:
        try:
            with _time_limit(1.5):
                integrand = sp.trigsimp(sp.cancel(raw_deriv))
        except Exception:
            integrand = sp.cancel(raw_deriv)
    else:
        cand = sp.cancel(sp.expand(raw_deriv)) if raw_deriv.count_ops() <= 45 else sp.cancel(raw_deriv)
        if cand.count_ops() <= 25:
            integrand = _fast_simplify(cand, timeout_s=1.0, allow_full=True)
        else:
            integrand = cand

    simp_expanded = sp.expand(integrand)
    raw_n_terms = len(sp.Add.make_args(raw_expanded))
    simp_n_terms = len(sp.Add.make_args(simp_expanded))
    had_cancellation = (simp_n_terms < raw_n_terms) or (
        isinstance(antiderivative, sp.Add)
        and len(sp.Add.make_args(antiderivative)) >= 2
        and simp_n_terms < len(sp.Add.make_args(antiderivative))
    )
    had_fraction_combine = combine_fractions and integrand.is_rational_function(X) and isinstance(antiderivative, sp.Add)

    rules_used, techs, depth, count = _collect_stats(root)
    if had_cancellation:
        techs.add("algebraic-cancellation")
    if had_fraction_combine:
        techs.add("partial-fractions")
    if not techs:
        techs.add("elementary")

    return DiffTrace(
        antiderivative_str=str(antiderivative),
        antiderivative_latex=_safe_latex(antiderivative),
        raw_integrand_str=str(raw_deriv),
        raw_integrand_latex=_safe_latex(raw_deriv),
        integrand_str=str(integrand),
        integrand_latex=_safe_latex(integrand),
        root=root,
        had_cancellation=had_cancellation,
        had_fraction_combine=had_fraction_combine,
        rules_used=sorted(set(rules_used)),
        reverse_techniques=sorted(techs),
        tree_depth=depth,
        node_count=count,
    )


def render_diff_tree_for_narrator(trace: DiffTrace) -> str:
    """Full structured representation of F -> f for narrator prompts."""
    lines: list[str] = [
        f"Target Antiderivative F(x) = {trace.antiderivative_latex}",
        f"Raw Derivative (before algebra/cancellation): {trace.raw_integrand_latex}",
        f"Simplified Integrand f(x) = {trace.integrand_latex}",
        f"Algebraic cancellation occurred: {trace.had_cancellation}",
        f"Rational fraction combination occurred: {trace.had_fraction_combine}",
        f"Detected reverse techniques: {', '.join(trace.reverse_techniques)}",
        "",
        "Symbolic Differentiation Tree (F -> f):",
    ]

    def _walk(node: DiffNode, indent: int) -> None:
        pad = "  " * indent
        lines.append(
            f"{pad}- [{node.rule}] d/dx({node.expr_latex}) = {node.deriv_unsimplified_latex}"
            + (
                f"  [simplifies to: {node.deriv_simplified_latex}]"
                if node.deriv_simplified_latex != node.deriv_unsimplified_latex
                else ""
            )
            + (f"  | hint: {node.reverse_hint}" if node.reverse_hint else "")
        )
        for ch in node.children:
            _walk(ch, indent + 1)

    _walk(trace.root, 0)
    return "\n".join(lines)


def render_compact_witness(trace: DiffTrace) -> str:
    """Compact ~100-token structural reverse witness (F + key non-trivial hints)."""
    hints: list[str] = []
    seen_hints: set[str] = set()

    def _collect_key_hints(node: DiffNode) -> None:
        if node.rule in {"ProductRule", "QuotientRule"} or "ChainRule" in node.rule or "InverseTrig" in node.rule:
            h = f"[{node.rule}] {node.reverse_hint}" if node.reverse_hint else f"[{node.rule}] {node.detail}"
            if h not in seen_hints and len(hints) < 6:
                seen_hints.add(h)
                hints.append(h)
        for ch in node.children:
            _collect_key_hints(ch)

    _collect_key_hints(trace.root)

    lines = [
        f"Final Antiderivative F(x) = {trace.antiderivative_latex}",
        f"Primary reverse techniques: {', '.join(trace.reverse_techniques)}",
    ]
    if trace.had_fraction_combine:
        lines.append(f"Algebraic structure: combined rational fraction from uncombined form {trace.raw_integrand_latex}")
    elif trace.had_cancellation:
        lines.append(
            "Algebraic structure: cross-terms cancelled on differentiation (recover via IBP or trig/radical substitution)."
        )
    if hints:
        lines.append("Key structural hints:")
        for h in hints:
            lines.append(f"  - {h}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5-tier reverse-process problem generator & OOD dedup
# ---------------------------------------------------------------------------


def _nz_int(rng: random.Random, lo: int = -5, hi: int = 5) -> int:
    return rng.choice([v for v in range(lo, hi + 1) if v != 0])


def _pos_int(rng: random.Random, lo: int = 1, hi: int = 5) -> int:
    return rng.randint(lo, hi)


def _affine(rng: random.Random, allow_zero_b: bool = True) -> sp.Expr:
    a = _nz_int(rng, -4, 4)
    b = rng.randint(-5, 5) if allow_zero_b else _nz_int(rng, -5, 5)
    return a * X + b


def _pos_affine(rng: random.Random) -> sp.Expr:
    return _pos_int(rng, 1, 5) * X + rng.randint(-4, 5)


def _quad_poly(rng: random.Random, positive_def: bool = False) -> sp.Expr:
    a = _pos_int(rng, 1, 3)
    if positive_def:
        b = rng.randint(-2, 2)
        c = _pos_int(rng, 1, 5) + (b * b) // (4 * a) + 1
        return a * X**2 + b * X + c
    return a * X**2 + rng.randint(-4, 4) * X + rng.randint(-4, 4)


def _sample_inner(rng: random.Random, allow_cubic: bool = False) -> sp.Expr:
    kind = rng.choice(["quad", "poly_pow", "trig", "exp", "log"] + (["cubic"] if allow_cubic else []))
    if kind == "quad":
        return _quad_poly(rng, positive_def=rng.random() < 0.5)
    if kind == "cubic":
        return _pos_int(rng, 1, 2) * X**3 + rng.randint(-3, 3) * X + rng.randint(-2, 3)
    if kind == "poly_pow":
        return _pos_int(rng, 1, 3) * X ** rng.choice([2, 3]) + _pos_int(rng, 1, 4)
    if kind == "trig":
        a = _pos_int(rng, 1, 4)
        return rng.choice([sp.sin(a * X), sp.cos(a * X), sp.tan(a * X)])
    if kind == "exp":
        return sp.exp(_nz_int(rng, -3, 3) * X)
    return sp.log(_pos_int(rng, 1, 3) * X + _pos_int(rng, 1, 4))


def _apply_outer(rng: random.Random, u: sp.Expr, *, exclude: set[str] | None = None) -> tuple[sp.Expr, str]:
    choices = ["pow", "sqrt", "inv_pow", "exp", "log", "sin", "cos", "atan", "sinh", "cosh"]
    if exclude:
        choices = [c for c in choices if c not in exclude]
    kind = rng.choice(choices)
    if kind == "pow":
        return u ** rng.choice([2, 3, 4, sp.Rational(3, 2), sp.Rational(5, 2)]), "chain_pow"
    if kind == "sqrt":
        return sp.sqrt(u), "chain_sqrt"
    if kind == "inv_pow":
        return sp.Integer(1) / (u ** rng.choice([1, 2, 3])), "chain_inv_pow"
    if kind == "exp":
        return sp.exp(u), "chain_exp"
    if kind == "log":
        return sp.log(u), "chain_log"
    if kind == "sin":
        return sp.sin(u), "chain_sin"
    if kind == "cos":
        return sp.cos(u), "chain_cos"
    if kind == "atan":
        return sp.atan(u), "chain_atan"
    if kind == "sinh":
        return sp.sinh(u), "chain_sinh"
    return sp.cosh(u), "chain_cosh"


def _ibp_poly_exp(rng: random.Random, degree: int) -> tuple[sp.Expr, str]:
    a = _nz_int(rng, -3, 3)
    b = rng.randint(-2, 2)
    coeffs = [rng.randint(-3, 3) for _ in range(degree)] + [_nz_int(rng, -3, 3)]
    P = sum(c * X**k for k, c in enumerate(coeffs))
    Q = sp.Integer(0)
    deriv_P = P
    for k in range(degree + 1):
        Q += ((-1) ** k) * deriv_P / (a ** (k + 1))
        deriv_P = sp.diff(deriv_P, X)
    return sp.expand(Q) * sp.exp(a * X + b), f"ibp_poly_exp_deg{degree}"


def _ibp_poly_trig(rng: random.Random, degree: int) -> tuple[sp.Expr, str]:
    a = _pos_int(rng, 1, 4)
    trig_fn = rng.choice(["sin", "cos"])
    coeffs = [rng.randint(-2, 2) for _ in range(degree)] + [_nz_int(rng, -3, 3)]
    P = sum(c * X**k for k, c in enumerate(coeffs))
    sin_poly = sp.Integer(0)
    cos_poly = sp.Integer(0)
    dP = P
    for k in range(degree + 1):
        sign = (-1) ** k
        step = (k + 1) % 4
        denom = a ** (k + 1)
        if trig_fn == "sin":
            if step == 1:
                cos_poly += sign * (-dP / denom)
            elif step == 2:
                sin_poly += sign * (-dP / denom)
            elif step == 3:
                cos_poly += sign * (dP / denom)
            else:
                sin_poly += sign * (dP / denom)
        else:
            if step == 1:
                sin_poly += sign * (dP / denom)
            elif step == 2:
                cos_poly += sign * (-dP / denom)
            elif step == 3:
                sin_poly += sign * (-dP / denom)
            else:
                cos_poly += sign * (dP / denom)
        dP = sp.diff(dP, X)
    return sp.expand(sin_poly) * sp.sin(a * X) + sp.expand(cos_poly) * sp.cos(a * X), f"ibp_poly_{trig_fn}_deg{degree}"


def _ibp_exp_trig(rng: random.Random) -> tuple[sp.Expr, str]:
    a = _nz_int(rng, -3, 3)
    b = _pos_int(rng, 1, 4)
    c = _nz_int(rng, -3, 3)
    if rng.random() < 0.5:
        return c * sp.exp(a * X) * (a * sp.sin(b * X) - b * sp.cos(b * X)) / (a**2 + b**2), "ibp_exp_sin"
    return c * sp.exp(a * X) * (a * sp.cos(b * X) + b * sp.sin(b * X)) / (a**2 + b**2), "ibp_exp_cos"


def _ibp_poly_log(rng: random.Random, power: int) -> tuple[sp.Expr, str]:
    a = _pos_int(rng, 1, 4)
    c = _nz_int(rng, -3, 3)
    n1 = power + 1
    if rng.random() < 0.5:
        return c * (X**n1 * sp.log(a * X) / n1 - X**n1 / (n1**2)), f"ibp_xpow{power}_log"
    b = _pos_int(rng, 1, 4)
    u = a * X + b
    return c * (u**n1 * sp.log(u) / (a * n1) - u**n1 / (a * n1**2)), f"ibp_affine_pow{power}_log"


def _partial_fractions_template(rng: random.Random, n_poles: int, include_quad: bool = False) -> tuple[sp.Expr, str, bool]:
    roots = rng.sample(list(range(-5, 6)), k=n_poles)
    terms: list[sp.Expr] = [_nz_int(rng, -4, 4) * sp.log(X - r) for r in roots]
    if rng.random() < 0.45:
        terms.append(_nz_int(rng, -3, 3) / (X - rng.choice(roots)))
    if include_quad:
        k = _pos_int(rng, 1, 3)
        terms.append(sp.Rational(_nz_int(rng, -3, 3), 2) * sp.log(X**2 + k**2) + sp.Rational(_nz_int(rng, -3, 3), k) * sp.atan(X / k))
    return sp.Add(*terms), f"partial_fractions_{n_poles}poles" + ("_quad" if include_quad else ""), True


def _sample_tier1(rng: random.Random) -> tuple[sp.Expr, str, bool, bool]:
    kind = rng.choice(["poly", "affine_pow", "affine_exp", "affine_trig", "affine_log", "affine_sqrt", "affine_atan", "sum2"])
    c = _nz_int(rng, -5, 5)
    if kind == "poly":
        n = rng.randint(2, 6)
        m = rng.randint(1, n - 1)
        return c * X**n / n + _nz_int(rng, -4, 4) * X**m, "t1_poly", False, False
    if kind == "affine_pow":
        return c * (_affine(rng) ** rng.choice([3, 4, 5, -1, -2])), "t1_affine_pow", False, False
    if kind == "affine_exp":
        return c * sp.exp(_affine(rng)), "t1_affine_exp", False, False
    if kind == "affine_trig":
        fn = rng.choice([sp.sin, sp.cos, sp.tan, sp.sinh, sp.cosh])
        return c * fn(_affine(rng)), f"t1_affine_{fn.__name__}", False, False
    if kind == "affine_log":
        return c * sp.log(_pos_affine(rng)), "t1_affine_log", False, False
    if kind == "affine_sqrt":
        return c * sp.sqrt(_pos_affine(rng)), "t1_affine_sqrt", False, False
    if kind == "affine_atan":
        fn = rng.choice([sp.atan, sp.asin])
        return c * fn(_pos_int(rng, 1, 4) * X), f"t1_affine_{fn.__name__}", False, False
    u1, u2 = _pos_affine(rng), _pos_affine(rng)
    t1 = _nz_int(rng, -4, 4) * rng.choice([sp.sin(u1), sp.cos(u1), sp.exp(u1)])
    t2 = _nz_int(rng, -4, 4) * rng.choice([X ** rng.randint(2, 4), sp.log(u2), sp.sqrt(u2)])
    return t1 + t2, "t1_sum2", False, False


def _sample_tier2(rng: random.Random) -> tuple[sp.Expr, str, bool, bool]:
    c = _nz_int(rng, -4, 4)
    inner = _sample_inner(rng, allow_cubic=rng.random() < 0.35)
    exclude: set[str] = set()
    if inner.has(sp.exp):
        exclude.add("log")
    if inner.has(sp.log):
        exclude.add("exp")
    if inner.has(sp.tan):
        exclude.update({"exp", "atan", "sinh", "cosh"})
    outer, fam = _apply_outer(rng, inner, exclude=exclude)
    return c * outer, f"t2_{fam}", False, False


def _sample_tier3(rng: random.Random) -> tuple[sp.Expr, str, bool, bool]:
    bucket = rng.choices(
        ["ibp_exp", "ibp_trig", "ibp_log", "partial_frac", "prod_general", "quot_general"],
        weights=[22, 22, 16, 22, 10, 8],
        k=1,
    )[0]
    if bucket == "ibp_exp":
        F, fam = _ibp_poly_exp(rng, 1)
        return F, f"t3_{fam}", False, False
    if bucket == "ibp_trig":
        F, fam = _ibp_poly_trig(rng, 1)
        return F, f"t3_{fam}", False, False
    if bucket == "ibp_log":
        F, fam = _ibp_poly_log(rng, rng.choice([0, 1, 2]))
        return F, f"t3_{fam}", False, False
    if bucket == "partial_frac":
        F, fam, combine = _partial_fractions_template(rng, n_poles=2, include_quad=False)
        return F, f"t3_{fam}", combine, False
    if bucket == "prod_general":
        a, b = _pos_int(rng, 1, 3), _pos_int(rng, 1, 3)
        p1 = rng.choice([X**2 + rng.randint(1, 3), _pos_affine(rng), sp.exp(a * X)])
        p2 = rng.choice([sp.sin(b * X), sp.cos(b * X), sp.log(b * X + 1), sp.sqrt(b * X + 2)])
        return p1 * p2, "t3_product", False, False
    a = _pos_int(rng, 1, 3)
    num = rng.choice([sp.sin(a * X), sp.cos(a * X), sp.exp(a * X), sp.log(a * X + 1), X**2 + 1])
    den = rng.choice([X + _pos_int(rng, 1, 4), X**2 + _pos_int(rng, 1, 4), sp.exp(a * X) + 1])
    return num / den, "t3_quotient", True, False


def _sample_tier4(rng: random.Random) -> tuple[sp.Expr, str, bool, bool]:
    bucket = rng.choices(
        ["ibp2_exp", "ibp2_trig", "ibp_cyclic", "inv_trig_cancel", "radical_trig_sub", "sub_into_ibp", "pf_quad", "trig_powers"],
        weights=[15, 15, 14, 14, 12, 12, 10, 8],
        k=1,
    )[0]
    if bucket == "ibp2_exp":
        F, fam = _ibp_poly_exp(rng, 2)
        return F, f"t4_{fam}", False, False
    if bucket == "ibp2_trig":
        F, fam = _ibp_poly_trig(rng, 2)
        return F, f"t4_{fam}", False, False
    if bucket == "ibp_cyclic":
        F, fam = _ibp_exp_trig(rng)
        return F, f"t4_{fam}", False, False
    if bucket == "inv_trig_cancel":
        a, c = _pos_int(rng, 1, 4), _nz_int(rng, -3, 3)
        sub_kind = rng.choice(["asin", "atan", "x_atan", "asinh"])
        if sub_kind == "asin":
            return c * (X * sp.asin(a * X) + sp.sqrt(1 - a**2 * X**2) / a), "t4_ibp_asin", False, False
        if sub_kind == "atan":
            return c * (X * sp.atan(a * X) - sp.log(1 + a**2 * X**2) / (2 * a)), "t4_ibp_atan", False, False
        if sub_kind == "x_atan":
            return c * (sp.Rational(1, 2) * (X**2 + sp.Rational(1, a**2)) * sp.atan(a * X) - X / (2 * a)), "t4_ibp_x_atan", False, False
        return c * (X * sp.asinh(a * X) - sp.sqrt(a**2 * X**2 + 1) / a), "t4_ibp_asinh", False, False
    if bucket == "radical_trig_sub":
        a, c = _pos_int(rng, 1, 4), _nz_int(rng, -3, 3)
        if rng.random() < 0.5:
            return c * (sp.Rational(1, 2) * X * sp.sqrt(a**2 - X**2) + sp.Rational(a**2, 2) * sp.asin(X / a)), "t4_radical_sqrt_a2_minus_x2", False, False
        return c * (sp.Rational(1, 2) * X * sp.sqrt(X**2 + a**2) + sp.Rational(a**2, 2) * sp.asinh(X / a)), "t4_radical_sqrt_x2_plus_a2", False, False
    if bucket == "sub_into_ibp":
        base_F, base_fam = rng.choice([_ibp_poly_exp(rng, 1), _ibp_poly_trig(rng, 1)])
        sub_choice = rng.choice(["x2", "sqrt_x", "sin_x", "exp_x"])
        u_map = {"x2": X**2, "sqrt_x": sp.sqrt(X), "sin_x": sp.sin(X), "exp_x": sp.exp(X)}
        return base_F.subs(X, u_map[sub_choice]), f"t4_sub_{sub_choice}_{base_fam}", False, False
    if bucket == "pf_quad":
        F, fam, combine = _partial_fractions_template(rng, n_poles=1, include_quad=True)
        return F, f"t4_{fam}", combine, False
    a, c = _pos_int(rng, 1, 3), _nz_int(rng, -3, 3)
    kind = rng.choice(["sin_pow", "cos_pow", "tan_pow", "sec_pow"])
    if kind == "sin_pow":
        m = rng.choice([3, 4, 5])
        return c * (sp.sin(a * X) ** m) / (a * m), "t4_trig_sin_pow", False, True
    if kind == "cos_pow":
        m = rng.choice([3, 4, 5])
        return c * (sp.cos(a * X) ** m) / (a * m), "t4_trig_cos_pow", False, True
    if kind == "tan_pow":
        m = rng.choice([2, 3, 4])
        return c * (sp.tan(a * X) ** m) / (a * m), "t4_trig_tan_pow", False, True
    m = rng.choice([2, 3])
    return c * (sp.sec(a * X) ** m) / (a * m), "t4_trig_sec_pow", False, True


def _sample_tier5_extrap(rng: random.Random) -> tuple[sp.Expr, str, bool, bool]:
    bucket = rng.choices(
        ["ibp3_exp", "ibp3_trig", "pf3_quad", "triple_chain", "sub_into_ibp2"],
        weights=[22, 22, 20, 18, 18],
        k=1,
    )[0]
    if bucket == "ibp3_exp":
        F, fam = _ibp_poly_exp(rng, 3)
        return F, f"t5_{fam}", False, False
    if bucket == "ibp3_trig":
        F, fam = _ibp_poly_trig(rng, 3)
        return F, f"t5_{fam}", False, False
    if bucket == "pf3_quad":
        F, fam, combine = _partial_fractions_template(rng, n_poles=3, include_quad=rng.random() < 0.5)
        return F, f"t5_{fam}", combine, False
    if bucket == "triple_chain":
        c = _nz_int(rng, -3, 3)
        u1 = _quad_poly(rng, positive_def=True)
        u2, _ = _apply_outer(rng, u1, exclude={"inv_pow", "atan", "sinh", "cosh"})
        u3, fam = _apply_outer(rng, u2, exclude={"inv_pow", "log", "sqrt"})
        return c * u3, f"t5_triple_{fam}", False, False
    base_F, base_fam = rng.choice([_ibp_poly_exp(rng, 2), _ibp_exp_trig(rng)])
    sub_choice = rng.choice(["x2", "sqrt_x", "ln_x"])
    u_map = {"x2": X**2, "sqrt_x": sp.sqrt(X), "ln_x": sp.log(X)}
    return base_F.subs(X, u_map[sub_choice]), f"t5_sub_{sub_choice}_{base_fam}", False, False


_TIER_SAMPLERS = {
    1: _sample_tier1,
    2: _sample_tier2,
    3: _sample_tier3,
    4: _sample_tier4,
    5: _sample_tier5_extrap,
}


def canonical_integrand_key(expr: sp.Expr | str) -> str:
    """Canonical hash key for exact deduplication across splits."""
    e = expr if isinstance(expr, sp.Expr) else sp.sympify(expr, locals=_SYMPY_LOCALS)
    return hashlib.sha256(sp.srepr(sp.cancel(e)).encode("utf-8")).hexdigest()[:16]


def scalar_invariant_key(expr: sp.Expr | str) -> str:
    """Scale-invariant hash key stripping leading numeric multipliers c from c*g(x)."""
    e = expr if isinstance(expr, sp.Expr) else sp.sympify(expr, locals=_SYMPY_LOCALS)
    c_expr = sp.cancel(e)
    _, core = c_expr.as_coeff_Mul()
    try:
        num, den = sp.fraction(core)
        _, num_core = sp.expand(num).as_coeff_Mul()
        _, den_core = sp.expand(den).as_coeff_Mul()
        core = sp.cancel(num_core / den_core)
        _, core = core.as_coeff_Mul()
    except Exception:
        pass
    return hashlib.sha256(sp.srepr(core).encode("utf-8")).hexdigest()[:16]


def load_ood_integrals(path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load the 142 curated OOD competition integrals with domain metadata attached."""
    p = Path(path) if path is not None else DEFAULT_OOD_PATH
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r.setdefault("domain", "calculus")
        r.setdefault("split", "ood_integrals")
        rows.append(r)
    return rows


def ood_dedup_keys(ood_rows: list[dict[str, Any]] | None = None) -> tuple[set[str], set[str]]:
    """Return (canonical_keys, scalar_invariant_keys) for all 142 OOD competition integrals."""
    rows = ood_rows if ood_rows is not None else load_ood_integrals()
    canon: set[str] = set()
    scalar: set[str] = set()
    for r in rows:
        expr = sp.sympify(r["integrand_str"], locals=_SYMPY_LOCALS)
        canon.add(r.get("canonical_key") or canonical_integrand_key(expr))
        scalar.add(scalar_invariant_key(expr))
    return canon, scalar


def check_train_ood_leakage(
    train_rows: list[dict[str, Any]],
    ood_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify zero canonical or scale-invariant overlap between train_rows and OOD integrals."""
    ood_canon, ood_scalar = ood_dedup_keys(ood_rows)
    canon_hits: list[str] = []
    scalar_hits: list[str] = []
    for r in train_rows:
        if r.get("domain", "calculus") != "calculus":
            continue
        expr = sp.sympify(r["integrand_str"], locals=_SYMPY_LOCALS)
        ck = r.get("canonical_key") or canonical_integrand_key(expr)
        sk = r.get("scalar_key") or scalar_invariant_key(expr)
        if ck in ood_canon:
            canon_hits.append(r.get("problem_id", ck))
        if sk in ood_scalar:
            scalar_hits.append(r.get("problem_id", sk))
    return {
        "clean": len(canon_hits) == 0 and len(scalar_hits) == 0,
        "n_checked": sum(1 for r in train_rows if r.get("domain", "calculus") == "calculus"),
        "canonical_overlap": len(canon_hits),
        "scalar_overlap": len(scalar_hits),
        "canonical_overlap_ids": canon_hits[:20],
        "scalar_overlap_ids": scalar_hits[:20],
    }


def generate_calculus_split(
    split: str,
    count_per_tier: dict[int, int] | None = None,
    *,
    seed: int = 42,
    exclude_ood: bool = True,
    exclude_keys: set[str] | None = None,
    exclude_scalar_keys: set[str] | None = None,
    max_latex_len: int = 260,
    max_attempts_factor: int = 30,
) -> list[dict[str, Any]]:
    """Deterministically generate a verified, deduped symbolic integration split.

    Split salts separate RNG streams. Use rpsdg.fresh for a training and test overlap screen.
    """
    if split not in _SPLIT_SALTS:
        raise ValueError(f"Unknown calculus split '{split}'; expected one of {sorted(_SPLIT_SALTS)}")

    if count_per_tier is None:
        if split == "train":
            count_per_tier = {2: 200, 3: 400, 4: 400}
        elif split == "val":
            count_per_tier = {2: 20, 3: 40, 4: 40}
        elif split == "test_extrap":
            count_per_tier = {5: 100}
        elif split == "fresh":
            count_per_tier = {3: 25, 4: 25, 5: 25}
        else:
            count_per_tier = {2: 25, 3: 25, 4: 25}

    seen_canon: set[str] = set(exclude_keys or set())
    seen_scalar: set[str] = set(exclude_scalar_keys or set())
    if exclude_ood:
        ood_c, ood_s = ood_dedup_keys()
        seen_canon.update(ood_c)
        seen_scalar.update(ood_s)

    out: list[dict[str, Any]] = []
    for tier, target_n in sorted(count_per_tier.items()):
        if tier not in _TIER_SAMPLERS:
            raise ValueError(f"Unsupported tier {tier}; expected 1..5")
        sampler = _TIER_SAMPLERS[tier]
        rng_seed = int(hashlib.sha256(f"{split}:{_SPLIT_SALTS[split]}:{seed}:{tier}".encode("utf-8")).hexdigest()[:12], 16)
        rng = random.Random(rng_seed)
        got = 0
        attempts = 0
        max_attempts = max(target_n * max_attempts_factor, 250)

        while got < target_n and attempts < max_attempts:
            attempts += 1
            try:
                F, family, combine_fracs, trig_simp = sampler(rng)
                if not F.has(X) or F.has(sp.I, sp.nan, sp.zoo, sp.oo, -sp.oo):
                    continue
                trace = build_diff_trace(F, combine_fractions=combine_fracs, trig_simplify=trig_simp)
                f_expr = sp.sympify(trace.integrand_str, locals=_SYMPY_LOCALS)
                if not f_expr.has(X) and tier >= 2:
                    continue
                if f_expr == 0 or f_expr.has(sp.I, sp.nan, sp.zoo, sp.oo, -sp.oo):
                    continue
                if len(trace.integrand_latex) > max_latex_len or len(trace.antiderivative_latex) > max_latex_len:
                    continue
                ckey = canonical_integrand_key(f_expr)
                skey = scalar_invariant_key(f_expr)
                if ckey in seen_canon or skey in seen_scalar:
                    continue
                ver = verify_antiderivative(f_expr, F, timeout_s=3.0)
                if not ver.ok:
                    continue
                seen_canon.add(ckey)
                seen_scalar.add(skey)
                pid = f"calc_{split}_s{seed}_t{tier}_{got:04d}"
                out.append(
                    {
                        "problem_id": pid,
                        "domain": "calculus",
                        "split": split,
                        "tier": tier,
                        "family": family,
                        "canonical_key": ckey,
                        "scalar_key": skey,
                        "integrand_str": trace.integrand_str,
                        "integrand_latex": trace.integrand_latex,
                        "antiderivative_str": trace.antiderivative_str,
                        "antiderivative_latex": trace.antiderivative_latex,
                        "raw_integrand_str": trace.raw_integrand_str,
                        "raw_integrand_latex": trace.raw_integrand_latex,
                        "had_cancellation": trace.had_cancellation,
                        "had_fraction_combine": trace.had_fraction_combine,
                        "rules_used": trace.rules_used,
                        "reverse_techniques": trace.reverse_techniques,
                        "tree_depth": trace.tree_depth,
                        "node_count": trace.node_count,
                        "diff_tree": trace.root.to_dict(),
                        "compact_witness": render_compact_witness(trace),
                    }
                )
                got += 1
            except Exception:
                continue

        if got < target_n:
            raise RuntimeError(f"Generated only {got}/{target_n} calculus items for {split}/tier {tier}")

    return out
