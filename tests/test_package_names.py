"""Every name that `import decimer_segmentation` gave in 1.6.0 still resolves."""

import json
import subprocess
import sys

import decimer_segmentation
from tests.golden import NAMES_1_6_0, OLD_MODULE_NAMES, REPO_ROOT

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
