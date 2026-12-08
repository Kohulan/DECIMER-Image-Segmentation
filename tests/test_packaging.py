"""What setup.py and requirements.txt declare: the supported TensorFlow range and nothing unused."""

import platform
import runpy

import pytest
import setuptools
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from tests.golden import REPO_ROOT

TENSORFLOW = "tensorflow>=2.12.0,<2.23"


def run_setup(monkeypatch, processor=None, system=None):
    captured = {}
    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: captured.update(kwargs))
    if processor is not None:
        monkeypatch.setattr(platform, "processor", lambda: processor)
    if system is not None:
        monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.chdir(REPO_ROOT)
    runpy.run_path(str(REPO_ROOT / "setup.py"))
    return captured


def requirements(captured):
    return {
        Requirement(text).name.lower(): Requirement(text) for text in captured["install_requires"]
    }


def test_tensorflow_range(monkeypatch):
    required = requirements(run_setup(monkeypatch))

    assert required["tensorflow"].specifier == SpecifierSet(">=2.12.0,<2.23")


@pytest.mark.parametrize("system", ["Darwin", "Linux"])
@pytest.mark.parametrize("processor", ["arm", "i386", "x86_64"])
def test_same_requirements_on_every_platform(monkeypatch, processor, system):
    default = run_setup(monkeypatch)["install_requires"]
    with monkeypatch.context() as patched:
        on_platform = run_setup(patched, processor=processor, system=system)["install_requires"]

    assert on_platform == default


def test_unused_dependencies_are_gone(monkeypatch):
    required = requirements(run_setup(monkeypatch))

    assert not {"numba", "ipython", "requests"} & set(required)


def test_numpy_minimum(monkeypatch):
    specifier = requirements(run_setup(monkeypatch))["numpy"].specifier

    assert "1.22.0" in specifier
    assert "1.21.9" not in specifier


def test_tests_are_not_packaged(monkeypatch):
    packages = run_setup(monkeypatch)["packages"]

    assert "decimer_segmentation" in packages
    assert not [name for name in packages if name == "tests" or name.startswith("tests.")]


def test_python_classifiers(monkeypatch):
    classifiers = run_setup(monkeypatch)["classifiers"]

    for version in ("3.10", "3.11", "3.12", "3.13", "3.14"):
        assert f"Programming Language :: Python :: {version}" in classifiers


def test_requirements_txt_matches():
    lines = [line.strip() for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()]
    names = {
        Requirement(line).name.lower() for line in lines if line and not line.startswith("#")
    }

    assert TENSORFLOW in lines
    assert not {"numba", "ipython", "requests"} & names


def test_versions_agree(monkeypatch):
    import decimer_segmentation

    setup_version = run_setup(monkeypatch)["version"]
    citation = (REPO_ROOT / "CITATION.cff").read_text().splitlines()
    citation_version = next(
        line.split(":", 1)[1].strip().strip("'\"") for line in citation if line.startswith("version:")
    )

    assert setup_version == decimer_segmentation.__version__ == citation_version == "1.7.0"
