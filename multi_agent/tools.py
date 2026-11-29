"""Plain-Python tools. llm.py wraps them with @beta_tool for the Claude tool runner."""
from __future__ import annotations

import ast
import datetime as dt
import operator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}


def calculate(expression: str) -> str:
    """Safely evaluate an arithmetic expression (no eval)."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression: {expression!r}")
    result = ev(ast.parse(expression, mode="eval").body)
    return str(round(result, 6))


_UNITS = {("km", "mi"): 0.621371, ("mi", "km"): 1.609344, ("kg", "lb"): 2.204623, ("lb", "kg"): 0.453592,
          ("m", "ft"): 3.28084, ("ft", "m"): 0.3048}


def convert_units(value: float, from_unit: str, to_unit: str) -> str:
    """Convert between km/mi, kg/lb, m/ft and C/F."""
    f, t = from_unit.lower(), to_unit.lower()
    if (f, t) == ("c", "f"):
        return f"{value * 9 / 5 + 32:.2f} F"
    if (f, t) == ("f", "c"):
        return f"{(value - 32) * 5 / 9:.2f} C"
    if (f, t) not in _UNITS:
        raise ValueError(f"cannot convert {from_unit} to {to_unit}")
    return f"{value * _UNITS[(f, t)]:.4f} {to_unit}"


def today() -> str:
    """Return today's date in ISO format."""
    return dt.date.today().isoformat()
