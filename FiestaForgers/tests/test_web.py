"""Website: data.json builds from results, and the JS simulator agrees with medfed."""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "web"))


def test_build_data_has_every_section(quick_results, monkeypatch):
    import build_data
    res = quick_results[0] if isinstance(quick_results, tuple) else quick_results
    monkeypatch.setattr(build_data, "RES", str(res))
    d = build_data.build()
    for k in ("e1", "e2", "e3", "e4", "e4b", "e5", "e6", "e7", "e8", "e9", "e10", "e11"):
        assert k in d, k
    json.dumps(d)  # serialisable, no NaN objects that break JSON.parse
    assert "trust" in d["e4"]["defenses"] and "trust_v1" in d["e4"]["defenses"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_simulator_matches_python():
    from medfed.privacy import epsilon_for
    cases = [[64 / 540, 1.1, 480], [64 / 1080, 1.5, 1020], [64 / 720, 3.0, 330]]
    script = r"""
const S = require(process.argv[1]);
const cases = JSON.parse(process.argv[2]);
const eps = cases.map(([q, s, t]) => S.epsilon([[q, s, t]]));
const U = [0, 1, 2].map(i => Float64Array.from({length: S.P}, (_, j) => Math.sin(i * 7 + j) * 0.05)), w = [3, 1, 2];
const sa = S.maskedViews(U, w, 4), plain = S.aggregate("fedavg", U, w);
const saErr = Math.max(...sa.agg.map((x, i) => Math.abs(x - plain[i])));
const run = (attack, defense) => { const f = new S.Federation({attack, defense}); for (let i = 0; i < 10; i++) f.step(); return f.final().auc; };
console.log(JSON.stringify({eps, saErr, honest: run("none", "fedavg"), poisonFedavg: run("poison", "fedavg"), poisonTrust: run("poison", "trust")}));
"""
    out = subprocess.run(["node", "-e", script, os.path.join(ROOT, "web", "sim.js"), json.dumps(cases)],
                         capture_output=True, text=True, timeout=120, check=True)
    r = json.loads(out.stdout)
    for (q, s, t), e in zip(cases, r["eps"]):
        py = epsilon_for(q, s, t)
        # JS uses integer RDP orders only -> a valid upper bound, within a few % of dp-accounting
        assert py * 0.999 <= e <= py * 1.05, (s, t, e, py)
    assert r["saErr"] < 1e-3
    assert r["honest"] > 0.85
    assert r["poisonFedavg"] < 0.6 < r["poisonTrust"]
