"""With DECIMER_REQUIRE_MODEL=1, missing weights stop the test run instead of skipping tests.

CI sets it, so that tests which need the model cannot be skipped there without anyone noticing.
"""

import os
import subprocess
import sys

from tests.golden import REPO_ROOT


def run_pytest(tmp_path, require_model):
    env = dict(os.environ, PYSTOW_HOME=str(tmp_path))  # an empty folder: no weights
    env.pop("DECIMER_REQUIRE_MODEL", None)
    if require_model:
        env["DECIMER_REQUIRE_MODEL"] = "1"
    return subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_decimer_segmentation.py", "-q",
         "-p", "no:cacheprovider"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def test_missing_weights_stop_the_run_when_the_model_is_required(tmp_path):
    completed = run_pytest(tmp_path, require_model=True)

    assert completed.returncode == 4  # pytest's exit code for a usage error
    assert "DECIMER_REQUIRE_MODEL=1 but no weights at" in completed.stdout + completed.stderr


def test_missing_weights_only_skip_tests_by_default(tmp_path):
    completed = run_pytest(tmp_path, require_model=False)

    assert completed.returncode == 0
