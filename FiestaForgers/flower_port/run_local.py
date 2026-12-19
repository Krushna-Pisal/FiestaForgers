"""Launch a Flower server + 4 hospital clients as separate processes and write
results/flower_run.json (plus a DP run with Opacus if --dp-sigma is given).

    .venv-flower/Scripts/python flower_port/run_local.py --rounds 10 --dp-sigma 1.5
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _tail(path, n=3000):
    with open(path, errors="replace") as f:
        return f.read()[-n:]


def launch(rounds, aggregator, dp_sigma, port, out, logdir):
    """Server + 4 clients as separate processes. Output goes to log FILES: an
    undrained PIPE fills up after a few rounds of Flower logging and deadlocks."""
    py = sys.executable
    os.makedirs(logdir, exist_ok=True)
    slog = os.path.join(logdir, f"server_{port}.log")
    files = [open(slog, "w")]
    srv = subprocess.Popen([py, os.path.join(HERE, "server.py"), "--rounds", str(rounds), "--aggregator",
                            aggregator, "--address", f"127.0.0.1:{port}", "--out", out],
                           stdout=files[0], stderr=subprocess.STDOUT)
    time.sleep(4)
    cl, clogs = [], []
    for i in range(4):
        args = [py, os.path.join(HERE, "client.py"), "--hospital", str(i), "--server", f"127.0.0.1:{port}"]
        if dp_sigma:
            args += ["--dp-sigma", str(dp_sigma)]
        clogs.append(os.path.join(logdir, f"client{i}_{port}.log"))
        files.append(open(clogs[-1], "w"))
        cl.append(subprocess.Popen(args, stdout=files[-1], stderr=subprocess.STDOUT))
    deadline = time.time() + 900
    try:
        while srv.poll() is None:                      # fail fast if a client dies
            bad = [j for j, p in enumerate(cl) if p.poll() not in (None, 0)]
            if bad or time.time() > deadline:
                raise SystemExit("Flower run failed: " + (_tail(clogs[bad[0]]) if bad else "timeout"))
            time.sleep(0.5)
    finally:
        for p in [srv, *cl]:
            if p.poll() is None:
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
        for f in files:
            f.close()
    if srv.returncode != 0:
        raise SystemExit("Flower server failed: " + _tail(slog))
    with open(out) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--dp-sigma", type=float, default=1.5)
    ap.add_argument("--results", default=os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results"))
    a = ap.parse_args()
    sys.path.insert(0, ROOT)
    import numpy as np
    from medfed.analytics import metrics_at
    from medfed.data import make_common_test
    from medfed.model import MLP
    _, Xc, yc = make_common_test(0)
    m = MLP()
    runs = {}
    for name, agg, dp, port in (("fedavg", "fedavg", None, 8080), ("trust", "trust", None, 8081),
                                (f"fedavg_dp_opacus_sigma_{a.dp_sigma}", "fedavg", a.dp_sigma, 8082)):
        t = time.time()
        r = launch(a.rounds, agg, dp, port, os.path.join(a.results, f"_flower_{name}.json"),
                   os.path.join(a.results, "flower_logs"))
        os.remove(os.path.join(a.results, f"_flower_{name}.json"))
        theta = np.array(r.pop("theta"))
        common = metrics_at(m.predict_proba(theta, Xc), yc)   # torch weights scored by the NumPy model
        r["common_test"] = {k: common[k] for k in ("auc", "f1", "recall", "specificity")}
        r["seconds"] = time.time() - t
        r["final_epsilon"] = r["rounds"][-1]["epsilon"] if r["rounds"] else {}
        if dp:
            # independent check: medfed's dp-accounting RDP accountant on the same (q, sigma, steps)
            from medfed.data import make_network
            from medfed.privacy import epsilon_for
            hs = make_network(4, 0)
            r["epsilon_cross_check_medfed"] = {
                str(h.hid): epsilon_for(64 / h.n, dp, 3 * int(np.ceil(h.n / 64)) * a.rounds) for h in hs}
        runs[name] = r
        print(f"{name}: common-test AUC {common['auc']:.3f}, eps(opacus) {r['final_epsilon']}, "
              f"eps(medfed) {r.get('epsilon_cross_check_medfed')}, {r['seconds']:.0f}s")
    out = os.path.join(a.results, "flower_run.json")
    with open(out, "w") as f:
        json.dump({"description": ("Same federation run with Flower (gRPC transport, separate OS processes), "
                                   "PyTorch local training and Opacus DP-SGD (RDP accountant). Aggregation and "
                                   "trust scoring reuse medfed unchanged; final torch weights are converted back "
                                   "and scored by the NumPy model on the common test set."),
                   "rounds": a.rounds, "runs": runs}, f, indent=1, default=float)
    print("->", out)


if __name__ == "__main__":
    main()
