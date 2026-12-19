import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def quick_results(tmp_path_factory):
    """Run `run_all.py --quick` once into a temp dir (never touches results/)."""
    d = tmp_path_factory.mktemp("results")
    env = {**os.environ, "MEDFED_RESULTS_DIR": str(d)}
    p = subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "run_all.py"), "--quick"],
                       env=env, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-2000:]
    return d, p
