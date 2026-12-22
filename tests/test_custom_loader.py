# SPDX-License-Identifier: Apache-2.0
"""Small local decoders with no checkpoint downloads or generation inputs."""

from contextlib import ExitStack
import gc
import json
import os
import py_compile
import shutil
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from lucid2.modifiers.shared_subspace_steering import custom_code
from lucid2.search.runner import Settings, _load


def packages():
    return {name for name in sys.modules if name.startswith("_lucid2_")}


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        custom_code.AutoTokenizer,
        "from_pretrained",
        lambda *a, **kw: NS(pad_token_id=0),
    )
    monkeypatch.setattr(custom_code, "local_device_options", lambda: {})
    monkeypatch.setenv("LUCID2_TRITON_DECODE", "0")
    root = tmp_path / "stock"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": "model.Decoder"}})
    )
    (root / "helper.py").write_text("STATE = 123\n")
    (root / "lazy.py").write_text("VALUE = 42\n")

    def create(body):
        (root / "model.py").write_text(
            """import torch
from .helper import STATE


class Decoder(torch.nn.Module):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        obj = cls()
        obj.state = STATE
        return obj

    def lazy(self):
        from .lazy import VALUE
        return VALUE

"""
            + body
        )
        return root

    return create


def test_custom_code_keeps_distinct_cache_parameters_and_strings(
    checkpoint, monkeypatch
):
    monkeypatch.setattr(
        custom_code, "CausalLMOutputWithPast", NS(__dataclass_fields__={"cache": None})
    )
    path = checkpoint("""    causal_conv1d_update = None
    def forward(self, cache=None, past_key_values=None):
        return "past_key_values", cache, past_key_values
""")
    original = (path / "model.py").read_bytes()
    with ExitStack() as stack:
        loaded = _load(path, Settings(custom_code=True), stack, False, False)
        assert loaded.model(cache=7, past_key_values=9) == ("past_key_values", 7, 9)
    assert (path / "model.py").read_bytes() == original


def test_cache_translation_preserves_internal_dictionary_keys(checkpoint, monkeypatch):
    monkeypatch.setattr(
        custom_code, "CausalLMOutputWithPast", NS(__dataclass_fields__={"cache": None})
    )
    path = checkpoint("""    causal_conv1d_update = None
    def forward(self, past_key_values=None, **kwargs):
        return past_key_values["past_key_values"]
""")
    with ExitStack() as stack:
        loaded = _load(path, Settings(custom_code=True), stack, False, False)
        assert loaded.model(cache={"past_key_values": 2}) == 2


def test_modules_survive_lazy_imports_then_leave_with_the_session(checkpoint):
    path = checkpoint("    def forward(self): return self.state")
    prior = packages()
    hooks = list(sys.meta_path)
    with ExitStack() as stack:
        first = _load(path, Settings(custom_code=True), stack, False, False)
        name = first.model.__class__.__module__
        assert name in sys.modules
        assert first.model.lazy() == 42
        with ExitStack() as second_stack:
            second = _load(path, Settings(custom_code=True), second_stack, False, False)
            assert second.model() == 123
            other = second.model.__class__.__module__
            assert name != other
        assert other not in sys.modules
        assert name in sys.modules and first.model.lazy() == 42
    assert packages() == prior
    assert sys.meta_path == hooks


@pytest.mark.parametrize("stage", ["import", "weights", "tokenizer"])
def test_custom_load_failure_leaves_no_imported_modules(checkpoint, monkeypatch, stage):
    path = checkpoint("    def forward(self): return self.state")
    if stage == "import":
        (path / "model.py").write_text(
            "from .helper import STATE\nraise RuntimeError('import')"
        )
    elif stage == "weights":
        with (path / "model.py").open("a") as stream:
            stream.write("\n    def eval(self): raise RuntimeError('weights')\n")
    else:

        def fail(*args, **kwargs):
            raise RuntimeError("tokenizer")

        monkeypatch.setattr(custom_code.AutoTokenizer, "from_pretrained", fail)
    before = packages()
    hooks = list(sys.meta_path)
    with pytest.raises(RuntimeError, match=stage), ExitStack() as stack:
        _load(path, Settings(custom_code=True), stack, False, False)
    assert packages() == before
    assert sys.meta_path == hooks


def test_direct_load_releases_temporary_package_on_collection(checkpoint):
    path = checkpoint("    def forward(self): return self.state")
    model, _ = custom_code.load(path)
    ref = weakref.ref(model)
    name = type(model).__module__
    filename = Path(sys.modules[name].__file__)
    assert model.lazy() == 42
    del model
    gc.collect()
    assert ref() is None
    assert name not in sys.modules
    assert filename == path / "model.py"


def test_repeated_load_uses_current_checkpoint_python(checkpoint):
    path = checkpoint("    def forward(self): return self.state")
    helper = path / "helper.py"
    before = helper.stat()
    with ExitStack() as stack:
        first = _load(path, Settings(custom_code=True), stack, False, False)
        assert first.model() == 123
        helper.write_text("STATE = 456\n")
        os.utime(helper, ns=(before.st_atime_ns, before.st_mtime_ns))
        second = _load(path, Settings(custom_code=True), stack, False, False)
        assert second.model() == 456
        assert first.model() == 123


def test_custom_loader_skips_only_the_convolution_decorator(checkpoint):
    path = checkpoint("""    label = "@use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])"
    def use_kernelized_func(functions):
        raise AssertionError("optional kernel launcher")
    causal_conv1d_update = causal_conv1d_fn = None

    @use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])
    def forward(self): return self.label
""")
    with ExitStack() as stack:
        decoder = _load(path, Settings(custom_code=True), stack, False, False)
        assert (
            decoder.model()
            == "@use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])"
        )


def test_custom_loader_preserves_module_relative_paths_without_writing_bytecode(
    checkpoint,
):
    path = checkpoint("""    def forward(self):
        from pathlib import Path
        return Path(__file__).parent
""")
    with ExitStack() as stack:
        decoder = _load(path, Settings(custom_code=True), stack, False, False)
        assert decoder.model() == path
        assert not (path / "__pycache__").exists()


@pytest.fixture
def nested_checkpoint(checkpoint):
    root = checkpoint(
        """    def forward(self):
        from .layers.op import run
        return run()
"""
    )
    (root / "layers").mkdir()
    (root / "layers" / "__init__.py").write_text("from .other import MULTIPLIER\n")
    (root / "layers" / "other.py").write_text("MULTIPLIER = 3\n")
    (root / "layers" / "op.py").write_text(
        "from ..helper import STATE\nfrom . import MULTIPLIER\n"
        "def run(): return STATE * MULTIPLIER\n"
    )
    (root / "layers" / "unused.py").write_text("raise AssertionError('private')\n")
    (root / "unrelated.py").write_text("raise AssertionError('private')\n")
    from lucid2.edit.safetensors_io import write_safetensors_file

    write_safetensors_file(root / "model.safetensors", {"w": ("U8", (1,), b"x")})
    return root


@pytest.mark.parametrize("name", ["op", "other", "__init__"])
def test_nested_sources_participate_in_checkpoint_identity(nested_checkpoint, name):
    from lucid2.search.runner import checkpoint_id

    original = checkpoint_id(nested_checkpoint)
    helper = nested_checkpoint / "layers" / (name + ".py")
    helper.write_text(helper.read_text() + "\n")
    assert checkpoint_id(nested_checkpoint) != original


def _assert_sources(root):
    expected = {
        "model.py",
        "helper.py",
        "lazy.py",
        "layers/__init__.py",
        "layers/op.py",
        "layers/other.py",
    }
    assert {f.relative_to(root).as_posix() for f in root.rglob("*.py")} == expected
    with ExitStack() as stack:
        loaded = _load(root, Settings(custom_code=True), stack, False, False)
        assert loaded.model() == 369


def test_staged_model_contains_only_referenced_sources(nested_checkpoint, tmp_path):
    from lucid2.search.runner import stage_export

    def save(path):
        path.mkdir()
        for name in ("config.json", "model.safetensors"):
            shutil.copyfile(nested_checkpoint / name, path / name)

    session = NS(
        apply=lambda p: "ok",
        restore=lambda: None,
        save=save,
        local=NS(settings=Settings(custom_code=True, compact_edit=False)),
    )
    row = dict(parameters={}, digest="ok", response_digest="measured")
    stage = tmp_path / "export"
    stage_export(session, nested_checkpoint, stage, row, None)
    _assert_sources(stage)


def test_staged_upload_contains_only_referenced_sources(nested_checkpoint, tmp_path):
    from lucid2.infra.hub import _stage

    stage = tmp_path / "upload"
    stage.mkdir()
    _stage(nested_checkpoint, stage, False)
    _assert_sources(stage)


def test_compact_reconstruction_contains_only_referenced_sources(
    nested_checkpoint, tmp_path
):
    from lucid2.infra.compact import NAME, apply_compact_edit, build
    from lucid2.search.runner import checkpoint_id
    from lucid2.edit.safetensors_io import write_safetensors_file

    export = tmp_path / "export"
    export.mkdir()
    write_safetensors_file(export / "model.safetensors", {"w": ("U8", (1,), b"y")})
    build(
        nested_checkpoint,
        export,
        {"checkpoint": checkpoint_id(nested_checkpoint)},
        NS(),
    )
    reconstructed = apply_compact_edit(
        nested_checkpoint, export / NAME, tmp_path / "rebuilt"
    )
    _assert_sources(reconstructed)


def test_checkpoint_rejects_linked_package_directory(nested_checkpoint, tmp_path):
    from lucid2.infra.model_code import checkpoint_sources

    package = nested_checkpoint / "layers"
    package.rename(tmp_path / "elsewhere")
    package.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        checkpoint_sources(nested_checkpoint)


def test_checkpoint_supports_individual_cache_file_links(nested_checkpoint, tmp_path):
    module = nested_checkpoint / "layers" / "other.py"
    module.rename(tmp_path / "blob")
    module.symlink_to(tmp_path / "blob")
    with ExitStack() as stack:
        loaded = _load(
            nested_checkpoint, Settings(custom_code=True), stack, False, False
        )
        assert loaded.model() == 369


def test_auxiliary_decorators_keep_their_own_behavior(checkpoint):
    path = checkpoint("    def forward(self): return self.state")
    (path / "helper.py").write_text("""
causal_conv1d_update = causal_conv1d_fn = None
def use_kernelized_func(functions):
    return lambda cls: 77
@use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])
class STATE:
    pass
""")
    with ExitStack() as stack:
        loaded = _load(path, Settings(custom_code=True), stack, False, False)
        assert loaded.model() == 77


@pytest.mark.parametrize("name", ["model", "helper"])
def test_bytecode_only_modules_cannot_bypass_source_inventory(checkpoint, name):
    path = checkpoint("    def forward(self): return self.state")
    source = path / (name + ".py")
    py_compile.compile(str(source), cfile=str(source) + "c", doraise=True)
    source.unlink()
    with pytest.raises(ImportError, match=name), ExitStack() as stack:
        _load(path, Settings(custom_code=True), stack, False, False)


def test_cannot_execute_unrecorded_dynamic_dependencies(checkpoint):
    path = checkpoint("""    def forward(self):
        import importlib
        return importlib.import_module('.extra', __package__).RESULT
""")
    (path / "extra.py").write_text("RESULT = 66\n")
    with ExitStack() as stack:
        loaded = _load(path, Settings(custom_code=True), stack, False, False)
        with pytest.raises(ImportError, match="extra"):
            loaded.model()


def test_nested_only_tokenizer_sources(tmp_path):
    from lucid2.infra.model_code import checkpoint_sources

    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "auto_map": {
                    "AutoTokenizer": [None, "vendor/repo--custom.impl.Tokenizer"]
                }
            }
        )
    )
    package = tmp_path / "custom"
    package.mkdir()
    source = package / "impl.py"
    source.write_text("from .other import Tokenizer\n")
    other = package / "other.py"
    other.write_text("class Tokenizer: pass\n")
    assert checkpoint_sources(tmp_path) == {source, other}


def test_staging_does_not_publish_scripts_without_a_declared_model_module(tmp_path):
    from lucid2.infra.hub import _stage

    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}")
    (source / "model.safetensors").write_bytes(b"x")
    (source / "private.py").write_text("INTERNAL = 1")
    stage = tmp_path / "stage"
    stage.mkdir()
    _stage(source, stage, False)
    assert not (stage / "private.py").exists()


@pytest.mark.parametrize("prefix", ["", "org/model--"])
def test_local_package_decoder_and_relative_imports(checkpoint, prefix):
    path = checkpoint("    def forward(self): return self.state")
    folder = path / "package"
    folder.mkdir()
    for module in path.glob("*.py"):
        module.rename(folder / module.name)
    (path / "config.json").write_text(
        json.dumps(
            {"auto_map": {"AutoModelForCausalLM": prefix + "package.model.Decoder"}}
        )
    )
    with ExitStack() as stack:
        loaded = _load(path, Settings(custom_code=True), stack, False, False)
        assert (loaded.model(), loaded.model.lazy()) == (123, 42)


@pytest.mark.parametrize(
    "ref", ["../outside.D", "pkg/name.D", ".D", "entry", "a/b--../pkg.D"]
)
def test_invalid_decoder_references_fail_before_import(checkpoint, ref):
    path = checkpoint("    def forward(self): return self.state")
    (path / "config.json").write_text(
        json.dumps({"auto_map": {"AutoModelForCausalLM": ref}})
    )
    with pytest.raises(ValueError, match="local Python module"):
        custom_code.load(path)
