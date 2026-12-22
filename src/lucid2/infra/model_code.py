# SPDX-License-Identifier: Apache-2.0
"""Find checkpoint Python dependencies without importing or executing them."""

import ast
import json
from pathlib import Path


def local_class(value):
    """Resolve the local part of a Transformers auto_map reference."""
    if isinstance(value, str):
        module, _, name = value.rsplit("--", 1)[-1].rpartition(".")
        if name.isidentifier() and all(p.isidentifier() for p in module.split(".")):
            return module, name
    return None


def _references(value):
    if ref := local_class(value):
        yield ref[0]
    elif isinstance(value, list):
        for item in value:
            yield from _references(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _references(item)


def _sources(base, module):
    """Include executed package initializers as well as the imported module."""
    for part in module.split("."):
        base = base / part
        if base.is_symlink():
            raise ValueError(f"Cannot follow a checkpoint package symlink: {part}")
        init = base / "__init__.py"
        if init.is_file():
            yield init
        elif base.with_suffix(".py").is_file():
            yield base.with_suffix(".py")
            return


def checkpoint_sources(root: Path) -> set[Path]:
    """Follow static relative imports from auto_map, including lazy imports."""
    entrypoints = set()
    for config in (
        "config.json",
        "tokenizer_config.json",
        "processor_config.json",
        "preprocessor_config.json",
    ):
        path = root / config
        if path.is_file():
            data = json.loads(path.read_bytes())
            entrypoints.update(_references(data.get("auto_map")))
    pending = {file for name in entrypoints for file in _sources(root, name)}
    seen = set()
    while pending:
        file = pending.pop()
        if file in seen:
            continue
        seen.add(file)
        tree = ast.parse(file.read_bytes(), filename=str(file))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom) or not node.level:
                continue
            if node.level > len(file.relative_to(root).parts):
                raise ValueError(
                    f"Relative import leaves the checkpoint in {file.name}"
                )
            base = file.parents[node.level - 1]
            if node.module:
                pending.update(_sources(base, node.module))
                base = base.joinpath(*node.module.split("."))
            if base.is_dir():
                for member in node.names:
                    if member.name != "*":
                        pending.update(_sources(base, member.name))
    return seen
