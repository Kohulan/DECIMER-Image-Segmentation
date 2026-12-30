"""What setup.py and requirements.txt declare: the supported TensorFlow range and nothing unused."""

import platform
import re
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


def test_numpy_range(monkeypatch):
    """NumPy 1.22 and newer, but below 2.6: NumPy 2.6.0 breaks `import tensorflow` (TF 2.20 to 2.22.1)."""
    specifier = requirements(run_setup(monkeypatch))["numpy"].specifier

    assert "1.22.0" in specifier
    assert "1.21.9" not in specifier
    assert "2.5.5" in specifier
    assert "2.6.0" not in specifier


def test_requirements_txt_has_the_same_numpy_range(monkeypatch):
    lines = [line.strip() for line in (REPO_ROOT / "requirements.txt").read_text().splitlines()]
    numpy = [Requirement(line) for line in lines if line.startswith("numpy")]

    assert len(numpy) == 1
    assert numpy[0].specifier == requirements(run_setup(monkeypatch))["numpy"].specifier


def test_pystow_has_the_download_options(monkeypatch):
    """download_trained_weights() passes progress_bar and tqdm_kwargs, which pystow has from 0.5.0."""
    specifier = requirements(run_setup(monkeypatch))["pystow"].specifier

    assert "0.5.0" in specifier
    assert "0.4.9" not in specifier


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
        line.split(":", 1)[1].split("#", 1)[0].strip().strip("'\"")
        for line in citation
        if line.startswith("version:")
    )

    assert setup_version == decimer_segmentation.__version__ == citation_version


# release-please bumps setup.py itself; every other file that carries the version must be one of its extra files,
# with the version line marked, or the release pull request fails test_versions_agree.
VERSION_FILES = {"decimer_segmentation/__init__.py": "__version__", "CITATION.cff": "version:"}


def test_release_please_bumps_every_version_file():
    workflow = (REPO_ROOT / ".github" / "workflows" / "check_errors_and_test.yml").read_text().splitlines()
    start = next((i for i, line in enumerate(workflow) if line.strip().startswith("extra-files:")), None)
    assert start is not None, "the release-please step has no extra-files"
    indent = len(workflow[start]) - len(workflow[start].lstrip())
    extra_files = []
    for line in workflow[start + 1:]:
        if line.strip() and len(line) - len(line.lstrip()) <= indent:
            break
        if line.strip():
            extra_files.append(line.strip())

    assert sorted(extra_files) == sorted(VERSION_FILES)
    for path, prefix in VERSION_FILES.items():
        lines = [line for line in (REPO_ROOT / path).read_text().splitlines() if line.startswith(prefix)]
        assert len(lines) == 1, path
        assert "x-release-please-version" in lines[0], path


def matrix_row_packages(name):
    """The `packages` value of one row of the CI test matrix (read as text: no YAML library)."""
    lines = (REPO_ROOT / ".github" / "workflows" / "check_errors_and_test.yml").read_text().splitlines()
    start = lines.index(f"          - name: {name}")
    for line in lines[start + 1:start + 4]:
        if line.strip().startswith("packages:"):
            return line.split(":", 1)[1].strip().strip('"')
    raise AssertionError(f"no packages line in the {name} row")


def test_ci_runs_the_legacy_keras_check():
    """test_legacy_keras_env_predicts_the_same needs tf-keras next to TF >= 2.16 to run at all."""
    packages = matrix_row_packages("newest").split()

    assert "tensorflow==2.22.*" in packages
    assert "tf-keras==2.22.*" in packages


def test_ci_covers_every_claimed_python(monkeypatch):
    """Every Python version in the setup.py classifiers is tested by a CI matrix row."""
    prefix = "Programming Language :: Python :: "
    claimed = {
        c[len(prefix):] for c in run_setup(monkeypatch)["classifiers"]
        if c.startswith(prefix) and c[len(prefix):].startswith("3.")
    }
    workflow = (REPO_ROOT / ".github" / "workflows" / "check_errors_and_test.yml").read_text()
    tested = {
        line.split(":", 1)[1].strip().strip('"')
        for line in workflow.splitlines()
        if line.strip().startswith("python-version:") and "matrix" not in line
    }

    assert claimed == {"3.10", "3.11", "3.12", "3.13", "3.14"}
    assert claimed <= tested, claimed - tested


def test_readme_pictures_resolve_on_pypi(monkeypatch):
    """PyPI cannot open paths inside the repository: every picture of the README must be a full URL,
    and every one that points into this repository must name a file that exists."""
    description = run_setup(monkeypatch)["long_description"]
    sources = re.findall(r'src="([^"]+)"', description) + re.findall(r"!\[[^\]]*\]\(([^)\s]+)", description)
    own = "https://raw.githubusercontent.com/Kohulan/DECIMER-Image-Segmentation/master/"

    assert sources
    assert [s for s in sources if not s.startswith("https://")] == []
    assert [s for s in sources if s.startswith(own) and not (REPO_ROOT / s[len(own):]).is_file()] == []
