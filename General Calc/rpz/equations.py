"""OMML primitives adapted from create-rpz-docx/rpz_word.py.
One expression tree for notation, substitution and numerical verification.
"""

import ast
import math as m
import operator

from docx.oxml import OxmlElement
from docx.oxml.ns import qn

from .data import check


def node(name, **attrs):
    element = OxmlElement(name)
    for k, v in attrs.items():
        element.set(qn(k), str(v))
    return element


def field(p, code, cached):
    def marker(kind):
        p.add_run()._r.append(node("w:fldChar", **{"w:fldCharType": kind}))

    marker("begin")
    instr = node("w:instrText", **{"xml:space": "preserve"})
    instr.text = f" {code} "
    p.add_run()._r.append(instr)
    marker("separate")
    p.add_run(str(cached))
    marker("end")


def math_run(value, upright=False):
    r = node("m:r")
    if upright:
        prop = node("m:rPr")
        prop.append(node("m:nor"))
        r.append(prop)
    t = node("m:t")
    t.text = str(value)
    r.append(t)
    return r


def fraction(numerator, denominator):
    f = node("m:f")
    for tag, parts in [("m:num", numerator), ("m:den", denominator)]:
        group = node(tag)
        group.extend(parts)
        f.append(group)
    return f


def index(symbol, label):
    sub = node("m:sSub")
    for tag, value in [("m:e", symbol), ("m:sub", label)]:
        group = node(tag)
        group.append(math_run(value, tag == "m:sub"))
        sub.append(group)
    return sub


def math(p, *parts):
    eq = node("m:oMath")
    eq.extend(parts)
    p._p.append(eq)


def fmt(x, digits=2):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    if abs(x) < 0.5 * 10 ** (-digits):
        x = 0
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def symbol(key):
    a, _, b = key.partition("_")
    return index(a, b) if b else math_run(key)


def group(tag, parts):
    e = node("m:" + tag)
    e.extend(parts)
    return e


OPS = {
    ast.Add: ("+", operator.add, 1),
    ast.Sub: ("−", operator.sub, 1),
    ast.Mult: ("·", operator.mul, 2),
    ast.Div: ("/", operator.truediv, 2),
    ast.Pow: ("^", operator.pow, 3),
}
FUNCS = {
    "sqrt": m.sqrt,
    "lg": m.log10,
    "ln": m.log,
    "cos": lambda a: m.cos(m.radians(a)),
    "sin": lambda a: m.sin(m.radians(a)),
    "arctg": lambda x: m.degrees(m.atan(x)),
}


def expression(key, expr, values, expected, digits, unit, split=False):
    """Parse only named scalars, numeric constants, arithmetic and whitelisted functions."""
    tree = ast.parse(expr, mode="eval").body
    used = {}

    def render(t, sub=False, prec=0):
        r = math_run
        if isinstance(t, ast.Name):
            if t.id == "π":
                return m.pi, [r("π")]
            x, n, label = values[t.id]
            used[t.id] = label
            text = fmt(x, n)
            if x < 0:
                text = "(" + text + ")"
            return x, [r(text, True) if sub else symbol(t.id)]
        if isinstance(t, ast.Constant):
            return t.value, [r(str(t.value).replace(".", ","), True)]
        if isinstance(t, ast.Call):
            fn = t.func.id
            arg, parts = render(t.args[0], sub)
            if fn == "sqrt":
                parts = [
                    group(
                        "rad",
                        [
                            group("radPr", [node("m:degHide", **{"m:val": 1})]),
                            node("m:deg"),
                            group("e", parts),
                        ],
                    )
                ]
            else:
                parts = [
                    r(fn, True),
                    r("("),
                    *parts,
                    *([r("°")] if sub and fn in ("cos", "sin") else []),
                    r(")"),
                ]
            return FUNCS[fn](arg), parts
        sign, fn, level = OPS[type(t.op)]
        a, left = render(t.left, sub, 0 if sign == "/" else level)
        b, right = render(t.right, sub, 0 if sign in "/^" else level + (sign == "−"))
        if sign == "/":
            parts = [fraction(left, right)]
        elif sign == "^":
            if isinstance(t.left, ast.BinOp) and isinstance(t.left.op, ast.Div):
                left = [r("("), *left, r(")")]
            parts = [group("sSup", [group("e", left), group("sup", right)])]
        else:
            parts = [*left, r(sign), *right]
            if level < prec:
                parts = [r("("), *parts, r(")")]
        return fn(a, b), parts

    result, letters = render(tree)
    _, numbers = render(tree, True)
    check(key, result, expected, 1e-6)
    if set(used) != set(values):
        raise ValueError(expr)
    head = [symbol(key), math_run("="), *letters, math_run("=")]
    suffix = ("" if not unit or unit == "°" else "\u00a0") + unit + ","
    tail = [
        *numbers,
        math_run("≈" if abs(result - round(result, digits)) > 1e-10 else "="),
        math_run(fmt(expected, digits) + suffix, True),
    ]
    lines = [head, [math_run("="), *tail]] if split else [head + tail]
    return lines, used
