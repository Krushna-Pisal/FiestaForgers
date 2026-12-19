"""Start 4 hospital nodes as separate processes (HTTP), run the coordinator,
stop the nodes. Writes results/distributed_run.json. Docker equivalent:
`docker compose up --build`.

    python experiments/run_distributed_local.py --rounds 10 --aggregator trust
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--aggregator", default="trust")
    ap.add_argument("--base-port", type=int, default=8101)
    a = ap.parse_args()
    results = os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results")
    logdir = os.path.join(results, "node_logs"); os.makedirs(logdir, exist_ok=True)
    nodes, files, urls = [], [], []
    try:
        for i in range(4):
            port = a.base_port + i
            f = open(os.path.join(logdir, f"node{i}.log"), "w"); files.append(f)
            nodes.append(subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "medfed.node:app", "--port", str(port), "--log-level", "warning"],
                cwd=ROOT, env={**os.environ, "HOSPITAL_ID": str(i)}, stdout=f, stderr=subprocess.STDOUT))
            urls.append(f"http://127.0.0.1:{port}")
        rc = subprocess.call([sys.executable, os.path.join(ROOT, "experiments", "coordinator.py"), "--nodes", *urls,
                              "--rounds", str(a.rounds), "--aggregator", a.aggregator, "--wait", "60"], cwd=ROOT)
    finally:
        for p in nodes:
            p.terminate()
        for p in nodes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in files:
            f.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
