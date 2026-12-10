"""Exact arithmetic checks for the equation-line protocol used in EXP-040 and EXP-044."""

import ast
import operator
import re
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction

_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,3})?")
_GROUPED_INTEGER = re.compile(r"(?<![\w.,])[0-9]{1,3}(?:,[0-9]{3})+(?![\w,])")
_STEP_LABEL = re.compile(r"^step(?:\s+[0-9]+)?\s*:\s*", re.IGNORECASE)
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: lambda left, right: Fraction(left // right),
}
_TRANSLATION = str.maketrans({"×": "*", "÷": "/", "−": "-", "–": "-"})


@dataclass(frozen=True)
class Audit:
    """Count all equation candidates, including those outside the accepted grammar."""

    n_equations: int
    n_valid: int
    n_slips: int

    @property
    def all_verified(self) -> bool:
        return self.n_equations > 0 and self.n_valid == self.n_equations

    @property
    def no_equations(self) -> bool:
        return self.n_equations == 0

    def to_dict(self) -> dict[str, int | bool]:
        return {**asdict(self), "all_verified": self.all_verified, "no_equations": self.no_equations}


def _decimal(text: str) -> Fraction:
    if len(text) > 128 or not _DECIMAL.fullmatch(text):
        raise ValueError("Expected a bounded decimal number")
    return Fraction(Decimal(text))


def numeric_value(text: str) -> Fraction:
    """Read a signed decimal or a quotient of two decimals, with optional thousands separators."""
    if len(text) > 256:
        raise ValueError("Numeric literal too long")
    text = _GROUPED_INTEGER.sub(lambda m: m[0].replace(",", ""), text.strip().replace("−", "-"))
    numerator, slash, denominator = text.partition("/")
    value = _decimal(numerator.strip())
    return value / _decimal(denominator.strip()) if slash else value


def _arithmetic(node: ast.expr, source: str) -> Fraction:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # Use the decimal as written, before Python's float rounding.
        return _decimal(source[node.col_offset : node.end_col_offset])
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _arithmetic(node.operand, source)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left = _arithmetic(node.left, source)
        right = _arithmetic(node.right, source)
        return _OPERATORS[type(node.op)](left, right)
    raise ValueError("Unsupported arithmetic syntax")


def _equation_matches(lhs: str, rhs: str) -> bool:
    lhs = _STEP_LABEL.sub("", lhs.strip()).strip()
    if len(lhs) > 256:
        raise ValueError("Expression too long")
    source = lhs.translate(_TRANSLATION)
    source = _GROUPED_INTEGER.sub(lambda m: m[0].replace(",", ""), source)
    if re.search(r"\b0[xX][0-9a-fA-F]", source):
        raise ValueError("Hexadecimal literals are outside the decimal equation protocol")
    source = re.sub(r"(?<=[0-9)])\s*[xX]\s*(?=[0-9.(+\-])", "*", source)
    if not re.fullmatch(r"[0-9.eE()+*/\- \t]+", source):
        raise ValueError("Expected a whole arithmetic expression")
    tree = ast.parse(source, mode="eval").body
    if not any(isinstance(node, ast.BinOp) for node in ast.walk(tree)):
        raise ValueError("An equation must contain an arithmetic operation")
    return _arithmetic(tree, source) == numeric_value(rhs)


def verify_equations(completion: str) -> Audit:
    """Check each explicit equation line. Unsupported claims prevent full credit without inventing a slip."""
    n_equations = n_valid = n_slips = 0
    for line in completion.splitlines():
        if "=" not in line:
            continue
        line = line.strip().removeprefix("<think>").removesuffix("</think>").strip().strip("`")
        lhs, _, rhs = line.partition("=")
        if lhs.strip().casefold() == "subtotal":
            # EXP-044 ends with a named scalar after its arithmetic steps.
            try:
                numeric_value(rhs)
            except (ValueError, ZeroDivisionError):
                pass
            else:
                continue
        n_equations += 1
        try:
            matches = _equation_matches(lhs, rhs)
        except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
            continue
        if matches:
            n_valid += 1
        else:
            n_slips += 1
    return Audit(n_equations, n_valid, n_slips)
