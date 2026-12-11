"""Convert a single JSON reader to a literal argument. Never execute code in the current process."""

import ast

MARKER = "__halo_prompt_value__"


def reader(name):
    return ast.dump(ast.parse(name, mode="eval").body)


SUPPORTED = frozenset(reader(x) for x in ("json.load(sys.stdin)", "json.loads(sys.stdin.read())"))


class EmbeddedInput(ast.NodeTransformer):
    def __init__(self):
        self.reads = 0

    def visit_Import(self, node):
        """Drop only the ordinary json import, now unnecessary."""
        node.names = [alias for alias in node.names if alias.name != "json" or alias.asname]
        return node if node.names else None

    def visit_Call(self, node):
        if ast.dump(node) in SUPPORTED:
            self.reads += 1
            return ast.Name(id=MARKER, ctx=ast.Load())
        return self.generic_visit(node)


def normalize(program):
    tree = ast.parse(program)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id == MARKER:
            raise ValueError("Reserved name")
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module))
            and ast.get_docstring(node) is not None
        ):
            del node.body[0]
            if not node.body:
                node.body.append(ast.Pass())
    converter = EmbeddedInput()
    converted = converter.visit(tree)
    if converter.reads != 1:
        raise ValueError("Expected one supported JSON read")
    for node in ast.walk(converted):
        if isinstance(node, ast.Name) and node.id in ("input", "json"):
            raise ValueError("Other input or JSON dependency")
        if isinstance(node, ast.Attribute) and node.attr == "stdin":
            raise ValueError("Other stdin dependency")
    return ast.unparse(converted)


class Literal(ast.NodeTransformer):
    def __init__(self, obj):
        self.expr = ast.parse(repr(obj), mode="eval").body
        if ast.literal_eval(self.expr) != obj:
            raise ValueError("Not a literal JSON value")
        self.count = 0

    def visit_Name(self, node):
        if node.id != MARKER:
            return node
        self.count += 1
        return self.expr


def program(source, obj):
    converter = Literal(obj)
    tree = converter.visit(ast.parse(source))
    if converter.count != 1:
        raise ValueError("Wrong number of input sites")
    return "```python\n" + ast.unparse(tree) + "\n```"
