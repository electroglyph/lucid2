import builtins
import sys
from pathlib import Path

import pytest

from lucid2.cli import main


def test_standard_install_requires_transformers():
    if sys.version_info < (3, 11):
        import tomli as tomllib
    else:
        import tomllib

    from packaging.requirements import Requirement

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())[
        "project"
    ]
    requirements = {dep.name: dep for dep in map(Requirement, project["dependencies"])}
    assert {
        "torch",
        "accelerate",
        "datasets",
        "safetensors",
        "optuna",
        "scipy",
        "filelock",
        "huggingface-hub",
    } <= requirements.keys()
    vision = requirements["torchvision"].specifier
    assert "0.24.1+d801a34" not in vision
    assert "0.26.0+cpu" in vision
    assert "0.29.1+rocm7.2" in vision
    assert "2.10.0+git8514f05" not in requirements["torch"].specifier
    assert "2.11.0+rocm7.2" in requirements["torch"].specifier
    assert "2.11.0+cpu" in requirements["torch"].specifier
    for python, version in (("3.10", "5.20.2"), ("3.12", "5.27.1")):
        deps = [
            dep
            for dep in map(Requirement, project["dependencies"])
            if dep.name == "transformers"
            and (not dep.marker or dep.marker.evaluate({"python_version": python}))
        ]
        assert deps and all(version in dep.specifier for dep in deps)
        assert any("5.8.1" not in dep.specifier for dep in deps)


@pytest.mark.parametrize(
    "failure", [OSError("libmpi_cxx.so.40 missing"), ImportError("torch missing")]
)
def test_chat_reports_broken_backend(monkeypatch, failure):
    original = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "lucid2.chat":
            raise failure
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    with pytest.raises(SystemExit) as error:
        main(["chat", "model"])
    assert str(failure) in str(error.value)
    assert sys.executable in str(error.value)
    assert "torch" in str(error.value)


def test_bundled_job_requirements_match_standard_install():
    if sys.version_info < (3, 11):
        import tomli as tomllib
    else:
        import tomllib

    from packaging.requirements import Requirement

    from lucid2.infra.hf_jobs import HFJobSpec, _pip_install_packages

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())[
        "project"
    ]
    jobs = _pip_install_packages(
        HFJobSpec("org/source", "org/out"), include_lucid2=False
    )
    required = set(map(Requirement, project["dependencies"]))
    assert required <= set(map(Requirement, jobs))
    trainer = next(r for r in required if r.name == "bonsai-ptq-trainer")
    assert not trainer.extras and trainer.marker is None
    assert "0.6.0" in trainer.specifier
    assert "0.1.0" not in trainer.specifier
