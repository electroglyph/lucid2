# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 electroglyph
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
"""Load explicitly trusted checkpoint code in a private, session-scoped package."""

import ast
import importlib
import json
import sys
import types
import weakref
from contextlib import ExitStack
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
from uuid import uuid4

import torch
from transformers import AutoTokenizer
from transformers.modeling_outputs import CausalLMOutputWithPast

from lucid2.infra.model_code import checkpoint_sources, local_class

from .local import _adapt_cache_input, local_device_options


class _Source(SourceFileLoader):
    def __init__(self, name, path, *, decoder):
        super().__init__(name, path)
        self.decoder = decoder

    def get_code(self, fullname):
        # A same-size update can share the timestamp of an older .pyc. Compile
        # the source identified by the checkpoint without touching its cache.
        source = self.get_data(self.path)
        if not self.decoder or b"use_kernelized_func" not in source:
            return self.source_to_code(source, self.path)
        tree = ast.parse(source, filename=self.path)
        for node in ast.walk(tree):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                # Only disable the optional convolution wrapper. Lucid2 checks
                # and installs these kernels itself during generation.
                node.decorator_list = [
                    d
                    for d in node.decorator_list
                    if ast.unparse(d)
                    != "use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])"
                ]
        return compile(tree, self.path, "exec", dont_inherit=True)


class _DecoderPackage:
    def __init__(self, root, module):
        self.name = "_lucid2_" + uuid4().hex
        self.decoder = f"{self.name}.{module}"
        self.sources = checkpoint_sources(root)
        package = types.ModuleType(self.name)
        package.__path__ = [str(root)]
        sys.modules[self.name] = package
        sys.meta_path.insert(0, self)

    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(self.name + "."):
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader is not None:
            if (
                not isinstance(spec.loader, SourceFileLoader)
                or Path(spec.origin) not in self.sources
            ):
                raise ImportError(
                    f"Module {fullname} has no recorded Python source. Use a static relative import."
                )
            spec.loader = _Source(
                fullname, spec.origin, decoder=fullname == self.decoder
            )
        return spec

    def close(self):
        sys.meta_path.remove(self)
        for key in tuple(sys.modules):
            if key == self.name or key.startswith(self.name + "."):
                sys.modules.pop(key, None)


def _adapt_generation_cache(model):
    if "cache" in CausalLMOutputWithPast.__dataclass_fields__:
        _adapt_cache_input(model, reject_alias=True)


def load(model_path, *, resources=None):
    model_path = Path(model_path).resolve()
    config = json.loads((model_path / "config.json").read_text())
    mapping = config.get("auto_map")
    ref = (
        local_class(mapping.get("AutoModelForCausalLM"))
        if isinstance(mapping, dict)
        else None
    )
    if not ref:
        raise ValueError("Expected a local Python module and decoder class")
    module, name = ref
    with ExitStack() as pending:
        package = _DecoderPackage(model_path, module)
        pending.callback(package.close)
        cls = getattr(importlib.import_module(package.decoder), name)
        model = cls.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            **local_device_options(),
            attn_implementation="sdpa",
        ).eval()
        _adapt_generation_cache(model)
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        # Keep lazy relative imports available until the model is released.
        if resources is not None:
            resources.callback(package.close)
            pending.pop_all()
        elif isinstance(model, torch.nn.Module):
            weakref.finalize(model, package.close)
            pending.pop_all()
        return model, tokenizer
