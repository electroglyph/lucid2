# SPDX-License-Identifier: Apache-2.0
"""Match local arithmetic in Python forwards without replacing the decoder or cache."""

import ast
import copy
import dis
import inspect
import re
import textwrap
from types import CellType, CodeType, FunctionType, MethodType

import torch


def _code(tree):
    # Extract just the function code. Never run module code, decorators,
    # annotations or default expressions a second time.
    module = compile(tree, "<lucid2-generation>", "exec", dont_inherit=True)
    return next(
        c
        for c in module.co_consts
        if isinstance(c, CodeType) and c.co_name == "forward"
    )


def _bind(base, tree, ops):
    # Bind the helper in a private closure. Global lookups, including cache
    # helpers patched for one generation, must see the live module namespace.
    factory = ast.parse("def bind(_lucid_ops): pass")
    factory.body[0].body = tree.body
    module = compile(
        ast.fix_missing_locations(factory),
        "<lucid2-generation>",
        "exec",
        dont_inherit=True,
    )
    outer = next(c for c in module.co_consts if isinstance(c, CodeType))
    code = next(
        c for c in outer.co_consts if isinstance(c, CodeType) and c.co_name == "forward"
    )
    if code.co_freevars != ("_lucid_ops",):
        raise ValueError("Unexpected forward closure")
    return _copy(base, code, (CellType(ops),))


def _copy(fn, code, closure):
    result = FunctionType(code, fn.__globals__, fn.__name__, fn.__defaults__, closure)
    result.__kwdefaults__ = fn.__kwdefaults__
    result.__dict__.update(fn.__dict__)
    return result


def _replace(fn, base, fused):
    # Keep deprecation, output formatting and other decorators in the call path.
    if fn is base:
        return fused
    inner = fn.__wrapped__
    if not fn.__closure__ or not any(c.cell_contents is inner for c in fn.__closure__):
        raise ValueError("Opaque decorator")
    replacement = _replace(inner, base, fused)
    cells = tuple(
        CellType(replacement) if c.cell_contents is inner else c for c in fn.__closure__
    )
    result = _copy(fn, fn.__code__, cells)
    result.__wrapped__ = replacement
    return result


def _source(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None
    node = tree.body[0]
    node.decorator_list = []
    if (
        fn.__closure__
        or node.name != "forward"
        or "_lucid_ops" in fn.__code__.co_varnames
        or "_lucid_ops" in fn.__code__.co_names
        or "torch" in fn.__code__.co_varnames
    ):
        return None
    # A stale source file or an instrumented function must not change behavior.
    original = fn.__code__
    if ast.get_docstring(node, clean=False) is not None and isinstance(
        original.co_consts[0], str
    ):
        node.body[0].value.value = original.co_consts[0]
    code = _code(tree)

    # CPython can shift the method-call flag between LOAD_GLOBAL and
    # LOAD_ATTR when compiling an imported module in isolation.
    def instructions(c):
        return [
            (i.opname, i.argval if i.opname in ("LOAD_GLOBAL", "LOAD_ATTR") else i.arg)
            for i in dis.get_instructions(c)
        ]

    if code.co_code != original.co_code and instructions(code) != instructions(
        original
    ):
        return None
    if any(
        getattr(code, k) != getattr(original, k)
        for k in ("co_names", "co_varnames", "co_consts", "co_freevars", "co_cellvars")
    ):
        return None
    return tree


# Only replace complete, adjacent statements. Capture local variable names and
# require every use of each intermediate to agree, including the output target.
_QK = re.compile(
    r"(\w+) = self\.(\w+)\(\1\) \* self\.(\w+)\n"
    r"(\w+) = self\.\2\(\4\)\n"
    r"if (\w+) is not None:\n"
    r"    (\w+), (\w+) = \5\n"
    r"    \1, \4 = (\w+)\(\1, \4, \6, \7\)"
)
_NORM = re.compile(r"(\w+) = self\.(\w+)\(\1\)\n\1 = (\w+) \+ \1")
_CAP = re.compile(
    r"(\w+) = \1 \* (self(?:\.\w+)+)\n"
    r"\1 = \1 / (self(?:\.\w+)+)\n"
    r"\1 = torch\.tanh\(\1\)\n"
    r"\1 = \1 \* \3"
)
_SIGMOID = re.compile(r"(\w+) = \1 \* torch\.sigmoid\(self\.(\w+)\((\w+)\)\)")
_SILU = re.compile(r"self\.(\w+)\(self\.(\w+)\((\w+)\)\) \* self\.(\w+)\(\3\)")


def _rotary_matches(rotate, device, d):
    if not callable(rotate) or d not in (64, 128, 256):
        return False
    x = torch.arange(6 * d, device=device).float().view(1, 2, 3, d)

    def reference(t):
        a, b = t.chunk(2, -1)
        return t * c[:, None] + torch.cat((-b, a), -1) * s[:, None]

    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        q, k, c, s = (
            value.to(dtype)
            for value in (x.cos(), x[:, :1].sin(), x[:, 0].sin(), x[:, 0].cos())
        )
        expected = reference(q), reference(k)
        a, b = rotate(q, k, c, s)
        if not torch.equal(a, expected[0]) or not torch.equal(b, expected[1]):
            return False
    return True


class _Gates(ast.NodeTransformer):
    def __init__(self, layer, device, names):
        self.layer, self.device, self.names = layer, device, names

    def visit_BinOp(self, node):
        if isinstance(node.op, ast.Mult) and (
            match := _SILU.fullmatch(ast.unparse(node))
        ):
            act, gate, x, up = match.groups()
            fn = getattr(self.layer, act, None)
            if (
                isinstance(fn, torch.nn.Module)
                and not fn.training
                and not fn._modules
                and not fn._parameters
                and not fn._buffers
                and not getattr(fn, "inplace", False)
                and not fn._forward_hooks
                and not fn._forward_pre_hooks
            ):
                probe = torch.linspace(-9, 9, 257, device=self.device)
                if any(
                    not torch.equal(
                        fn(probe.to(dtype)), torch.nn.functional.silu(probe.to(dtype))
                    )
                    for dtype in (torch.float32, torch.bfloat16, torch.float16)
                ):
                    return node
                self.names.add("swiglu")
                return ast.parse(
                    f"_lucid_ops.gate(self.{gate}({x}), self.{up}({x}), self.{act})",
                    mode="eval",
                ).body
        return self.generic_visit(node)


def _rewrite(layer, base, tree, device, targets, rotary):
    names = set()
    body = tree.body[0].body
    lines = [ast.unparse(stmt) for stmt in body]
    gates = _Gates(layer, device, names)
    for i in reversed(range(len(body))):
        line = lines[i]
        if match := _QK.fullmatch("\n".join(lines[i : i + 3])):
            q, norm, scale, k, pos, cos, sin, helper = match.groups()
            module = getattr(layer, norm, None)
            fn = targets.get((module, "forward"))
            rotate = base.__globals__.get(helper)
            d = getattr(layer, "head_dim", None)
            if (
                len({q, k, pos, cos, sin}) != 5
                or helper in base.__code__.co_varnames
                or getattr(fn, "__name__", "") != "rms"
                or getattr(module, "weight", None) is not None
                or any(re.search(rf"\b({cos}|{sin})\b", s) for s in lines[i + 3 :])
            ):
                continue
            if (rotate, d) not in rotary:
                rotary[rotate, d] = _rotary_matches(rotate, device, d)
            if not rotary[rotate, d]:
                continue
            names.add("qk_rope")
            body[i : i + 3] = ast.parse(
                f"{q}, {k} = _lucid_ops.qk(self.{norm}, {q}, {k}, self.{scale}, {pos}, {helper})"
            ).body
        elif match := _NORM.fullmatch("\n".join(lines[i : i + 2])):
            x, norm, skip = match.groups()
            module = getattr(layer, norm, None)
            fn = targets.get((module, "forward"))
            kind = getattr(fn, "__name__", "")
            if (
                kind not in ("centered_rms", "rms")
                or getattr(module, "weight", None) is None
                or x == skip
            ):
                continue
            names.add("residual_rms")
            body[i : i + 2] = ast.parse(
                f"{x} = _lucid_ops.residual(self.{norm}, {x}, {skip}, {kind == 'centered_rms'})"
            ).body
        elif match := _CAP.fullmatch("\n".join(lines[i : i + 4])):
            x, multiplier, cap = match.groups()
            names.add("logit_softcap")
            body[i : i + 4] = ast.parse(
                f"{x} = _lucid_ops.softcap({x}, {multiplier}, {cap})"
            ).body
        elif match := _SIGMOID.fullmatch(line):
            x, gate, arg = match.groups()
            names.add("sigmoid_gate")
            body[i] = ast.parse(f"{x} = _lucid_ops.gate(self.{gate}({arg}), {x})").body[
                0
            ]
        elif isinstance(body[i], (ast.Assign, ast.Return)):
            gates.visit(body[i])
    return names


@torch.no_grad()
def install(model, targets, device):
    if device is None or torch.version.hip:
        return
    try:
        from . import decoder_ops
    except (ImportError, OSError):
        return
    rotary = {}
    sources = {}
    for layer in model.modules():
        if (
            layer.training
            or "forward" in vars(layer)
            or (layer, "forward") in targets
            or not isinstance(layer.forward, MethodType)
        ):
            continue
        try:
            fn = layer.forward.__func__
            base = inspect.unwrap(fn)
            if (
                not isinstance(base, FunctionType)
                or base.__globals__.get("torch") is not torch
            ):
                continue
            if not (
                {"sigmoid", "tanh"}.intersection(base.__code__.co_names)
                or len(layer._modules) >= 3
            ):
                continue
            if base not in sources:
                sources[base] = _source(base)
            if sources[base] is None:
                continue
            tree = copy.deepcopy(sources[base])
            names = _rewrite(layer, base, tree, device, targets, rotary)
            if not names:
                continue
            fused = _bind(base, tree, decoder_ops)
            replacement = _replace(fn, base, fused)
            replacement.__name__ = "_".join(sorted(names))
            targets[layer, "forward"] = MethodType(replacement, layer)
        except torch.OutOfMemoryError:
            raise
        except (
            AttributeError,
            OSError,
            TypeError,
            ValueError,
            RuntimeError,
            SyntaxError,
            StopIteration,
        ):
            continue
