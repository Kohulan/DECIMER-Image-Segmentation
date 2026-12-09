"""Every name that `import decimer_segmentation` gave in 1.6.0 still resolves.

The names of the old mask expansion (decimer_segmentation.complete_structure) resolve lazily and
warn that they will go away; importing the package no longer imports matplotlib or scikit-image.
"""

import json
import os
import subprocess
import sys

import pytest

import decimer_segmentation
from tests.golden import NAMES_1_6_0, OLD_MODULE_NAMES, REPO_ROOT

# This module uses the old mask expansion on purpose.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

# A fresh interpreter: what the package gives right after it is imported, before anything else.
# complete_structure comes first, because in 1.6.0 that attribute existed only as a side effect of
# importing the old module at package import.
CHECK_NAMES = f"""
import json, decimer_segmentation
first = hasattr(decimer_segmentation, "complete_structure")
missing = [name for name in {NAMES_1_6_0!r} if not hasattr(decimer_segmentation, name)]
print(json.dumps({{"complete_structure_first": first, "missing": missing}}))
"""


def test_every_1_6_0_name_resolves():
    completed = subprocess.run(
        [sys.executable, "-c", CHECK_NAMES],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(completed.stdout.strip().splitlines()[-1])

    assert result == {"complete_structure_first": True, "missing": []}


def test_old_names_come_from_the_old_module():
    from decimer_segmentation import complete_structure

    for name in OLD_MODULE_NAMES:
        assert getattr(decimer_segmentation, name) is getattr(complete_structure, name), name


def run_fresh(script, tmp_path):
    """Run `script` in a fresh interpreter that imports this checkout; return its stdout."""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), TF_CPP_MIN_LOG_LEVEL="3")
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert completed.returncode == 0, completed.stderr[-3000:]
    return completed.stdout


# Records every import of matplotlib or skimage, with the file that asked for it (the innermost
# frame outside the import machinery). Keras 3.16 imports matplotlib itself when TensorFlow is
# imported, so what counts is who asks, not what ends up in sys.modules.
WATCH_IMPORTS = """
import importlib.abc, json, sys, traceback, warnings
from pathlib import Path

package = str(Path(sys.argv[1]).resolve())
asked_by_package = []


class Watcher(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in ("matplotlib", "skimage"):
            frames = [f for f in traceback.extract_stack()[:-1] if not f.filename.startswith("<")]
            if frames and str(Path(frames[-1].filename).resolve()).startswith(package):
                asked_by_package.append(name)
        return None


sys.meta_path.insert(0, Watcher())
import decimer_segmentation
on_import = list(asked_by_package)

# The watcher does see such imports: the old module imports scikit-image.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import decimer_segmentation.complete_structure
print(json.dumps({"on_import": on_import, "after_old_module": asked_by_package}))
"""


def test_package_does_not_import_matplotlib_or_skimage(tmp_path):
    package = REPO_ROOT / "decimer_segmentation"
    script = WATCH_IMPORTS.replace("sys.argv[1]", repr(str(package)))

    result = json.loads(run_fresh(script, tmp_path).strip().splitlines()[-1])

    assert result["on_import"] == []
    assert any(name.startswith("skimage") for name in result["after_old_module"])


def test_old_names_warn():
    with pytest.warns(DeprecationWarning, match="optimized_complete_structure"):
        getattr(decimer_segmentation, "binarize_image")


def test_importing_the_old_module_warns(tmp_path):
    script = """
import json, warnings
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    import decimer_segmentation.complete_structure
print(json.dumps([str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]))
"""
    messages = json.loads(run_fresh(script, tmp_path).strip().splitlines()[-1])

    assert any("complete_structure" in message for message in messages), messages


def test_old_module_attribute_warns_where_it_is_used(tmp_path):
    """Default warning filters show DeprecationWarnings only when the warning points at __main__."""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT), TF_CPP_MIN_LOG_LEVEL="3")
    env.pop("PYTHONWARNINGS", None)
    completed = subprocess.run(
        [sys.executable, "-c",
         "import decimer_segmentation as ds\nds.complete_structure.binarize_image\n"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600,
    )

    assert completed.returncode == 0, completed.stderr[-3000:]
    assert "DeprecationWarning" in completed.stderr
    assert "complete_structure" in completed.stderr
