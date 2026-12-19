"""Render README.md from results/*.json.

    python docs/build_readme.py

Every number in the README comes from the results files (CLAUDE.md rule: never
hand-type metrics or epsilon). Re-run after `python experiments/run_all.py`.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, f"{name}.json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def f3(x, d=3):
    return "—" if x is None else f"{x:.{d}f}"


def pm(m, d=3):
    return "—" if not m or m.get("mean") is None else f"{m['mean']:.{d}f} ± {m['std']:.{d}f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def missing(name, how):
    return f"_`results/{name}.json` not found — run `{how}`._"


# ----------------------------------------------------------------- sections
def s_e1():
    e = load("e1_baselines")
    if not e:
        return missing("e1_baselines", "python experiments/run_all.py")
    s = e["summary"]
    names = [("fedavg", "FedAvg"), ("fedprox", "FedProx"), ("local_mean", "Local-only (mean of 4)"),
             ("centralized_reference", "Centralised, early-stopped (reference only)"),
             ("centralized_fixed_budget", "Centralised, fixed 20 rounds (reference only)")]
    rows = [[label, pm(s[k]["auc"]), pm(s[k]["f1"])] for k, label in names if k in s]
    own = [[h, f3(v["local"]["auc"]["mean"]), f3(v["fedavg"]["auc"]["mean"]), f3(v["personalized"]["auc"]["mean"])]
           for h, v in e["own_test"].items()]
    return (f"Seeds {e['config']['seeds']}, {e['config']['rounds']} rounds, common balanced test set.\n\n"
            + table(["Method", "AUC", "F1"], rows)
            + f"\n\nFedAvg − local-only AUC: **{pm(e['fedavg_minus_local_auc'])}** (small but consistent).\n\n"
            "Each hospital on its own private test set (AUC):\n\n"
            + table(["Hospital", "Local-only", "FedAvg", "FedAvg + 1-epoch local fine-tune"], own))


def s_e2():
    e = load("e2_privacy_utility")
    if not e:
        return missing("e2_privacy_utility", "python experiments/run_all.py --only E2")
    rows = [[r["sigma"], r["rounds"], f3(r["eps_max"], 2), f3(r["eps_min"], 2), f3(r["auc"]), f3(r["f1"])]
            for r in e["sweep"]]
    rec = [[r["eps_target"], "yes" if r["feasible"] else "no",
            f"σ={r['config']['sigma']}, {r['config']['rounds']} rounds" if r["feasible"] else "—",
            f3(r["config"]["auc"]) if r["feasible"] else "—",
            f3(r["config"]["eps_max"], 2) if r["feasible"] else "—"] for r in e["recommendations"]]
    npv = e["non_private"]
    return (f"DP-SGD, clip {e['clip']}, δ = {e['delta']}; ε from the dp-accounting RDP accountant, "
            "worst / best hospital, mean over seeds.\n\n"
            + table(["σ", "rounds", "ε worst hospital", "ε best hospital", "AUC", "F1"], rows)
            + f"\n\nNon-private reference ({npv['rounds']} rounds): AUC {pm(npv['auc'])}.\n\n"
            "**Auto-tuner** `medfed.privacy.recommend(sweep, eps_max)` — best measured configuration within budget:\n\n"
            + table(["ε budget", "feasible", "config", "AUC", "worst ε"], rec))


def s_e3():
    e = load("e3_membership_inference")
    if not e:
        return missing("e3_membership_inference", "python experiments/run_all.py --only E3")
    rows = [[k, pm(v["auc"]), pm(v["advantage"]), f"{v['significant_seeds']}/{v['n_seeds']}",
             pm(v["utility_auc"]), pm(v["eps_max"], 1) if v.get("eps_max") else "—"]
            for k, v in e["summary"].items()]
    return ("Loss-threshold attack; chance = 0.5; *significant* = bootstrap 95% CI above 0.5. Small hospitals "
            f"(n_scale {e['config']['n_scale']}) and long training to give the attacker a chance.\n\n"
            + table(["Model", "Attack AUC", "Advantage", "Significant seeds", "Utility AUC", "ε worst"], rows))


def s_e4():
    e = load("e4_attack_matrix")
    if not e:
        return missing("e4_attack_matrix", "python experiments/run_all.py --only E4")
    d = e["defenses"]
    rows = [[a] + [f3(e["matrix"][a][x]["auc"]["mean"]) for x in d] for a in e["matrix"]]
    tr = []
    for a in e["matrix"]:
        for k, lab in (("trust_v1", "v1"), ("trust", "v2")):
            t = e["matrix"][a].get(k)
            if t and "detection_rate" in t:
                tr.append([a, lab, f3(t["detection_rate"]["mean"], 2), f3(t["false_positive_rate"]["mean"], 2),
                           f3(t["honest_downweight_rate"]["mean"], 2)])
    out = (e["description"] + "\n\nFinal AUC (mean over seeds):\n\n" + table(["attack"] + d, rows)
           + "\n\nTrust engine, per (round, client):\n\n"
           + table(["attack", "engine", "detection rate", "false-positive (flag) rate", "honest down-weighted"], tr))
    hb = load("e4b_trust_holdout")
    if hb:
        hr = [[r["attack"], r["version"], f3(r["detection_rate"]["mean"], 2) if r["detection_rate"] else "—",
               f3(r["honest_downweight_rate"]["mean"], 2), f3(r["auc"]["mean"])] for r in hb["rows"]]
        out += ("\n\n**Held-out check (E4b).** " + hb["description"] + "\n\n"
                + table(["attack", "engine", "detection rate", "honest down-weighted", "AUC"], hr))
    return out


def s_e6():
    e = load("e6_communication")
    if not e:
        return missing("e6_communication", "python experiments/run_all.py --only E6")
    c = e["communication"]
    rows = [[r["n_hospitals"], "on" if r["secure_agg"] else "off", f3(r["seconds_per_round"]["mean"], 3),
             f3(r["bytes"]["mean"] / 1e6, 2), f3(r["auc"]["mean"])] for r in e["scalability"]["rows"]]
    return (f"Model: {e['n_params']} parameters. float32 run: {f3(c['float32']['bytes']['mean'] / 1e6, 2)} MB; "
            f"int8-quantised updates: {f3(c['int8']['bytes']['mean'] / 1e6, 2)} MB "
            f"({c['bytes_saving_frac'] * 100:.0f}% fewer bytes) at an AUC change of "
            f"{-c['auc_cost_of_int8']['mean']:+.4f}.\n\n"
            + table(["hospitals", "secure agg", "s / round", "MB total", "AUC"], rows) + "\n\n" + e["description"])


def s_e7():
    e = load("e7_analytics")
    if not e:
        return missing("e7_analytics", "python experiments/run_all.py --only E7")
    c = e["consensus"]
    rows = [[r["hospital"], f3(r["local"]["auc"]), f3(r["federated"]["auc"]), f"{r['delta']['recall']:+.3f}",
             "yes" if r["regression"] else "no"] for r in c["per_hospital"]]
    imp = sorted(e["importance"].items(), key=lambda kv: -kv[1]["mean"])[:5]
    return (f"Verdicts across seeds: {', '.join('`' + v + '`' for v in e['verdicts'])} — **not stable**, which is "
            "itself the finding a governance board should see.\n\nSeed 0:\n\n"
            + table(["hospital", "AUC local", "AUC federated", "Δ recall", "regression"], rows)
            + "\n\nTop federated permutation importances (AUC drop): "
            + ", ".join(f"{k} {v['mean']:.3f}" for k, v in imp) + ".\n\n> " + e["disclaimer"])


def s_e8():
    e = load("e8_ledger")
    if not e:
        return missing("e8_ledger", "python experiments/run_all.py --only E8")
    first = {}
    for ev in e["events"]:
        if ev["event"] == "budget_exhausted":
            first.setdefault(ev["hospital_name"], ev["round"])
    rows = [[n, f3(v["epsilon"], 2), v["limit"], first.get(n, "never")] for n, v in e["final"].items()]
    pc = e["persistence_check"]
    same = pc and all(abs(pc["eps_before"][k] - pc["eps_after_reload"][k]) < 1e-9 for k in pc["eps_before"])
    return (f"σ = {e['sigma']}, budget ε = {list(e['limits'].values())[0]} per hospital, "
            f"{len(e['timeline'])} rounds.\n\n"
            + table(["hospital", "ε spent", "limit", "first blocked round"], rows)
            + (f"\n\nLedger reloaded from disk at round {pc['round']}: spend "
               + ("unchanged (persists across restarts)." if same else "CHANGED — check!") if pc else ""))


def s_e9():
    e = load("e9_governance")
    if not e:
        return missing("e9_governance", "python experiments/run_all.py --only E9")
    ng, wg, v = e["no_guard"], e["with_guard"], e["verification"]
    ok = lambda r: "✅" if r["signature_valid"] and r["artifact_matches"] else "❌"  # noqa: E731
    return (f"Poisoning from round {e['attack']['start_round']}. Without the guard: final AUC "
            f"{f3(ng['final_auc_before_rollback'])}, {len(ng['flagged_versions'])} versions flagged, rolled back to "
            f"`{ng['rolled_back_to']}` → AUC {f3(ng['auc_after_rollback'])}. With the validation guard: "
            f"{len(wg['guard_rollbacks'])} rounds rejected, final AUC {f3(wg['final_auc_before_rollback'])}.\n\n"
            f"Model Passport (HMAC-SHA256): genuine {ok(v['genuine'])} · tampered metrics "
            f"{ok(v['tampered_metrics'])} · modified weights {ok(v['modified_weights'])}")


def s_e10():
    e = load("e10_calibration")
    if not e:
        return missing("e10_calibration", "python experiments/run_all.py --only E10")
    return (table(["model", "ECE (lower is better)"], [[k, pm(v["ece"])] for k, v in e["summary"].items()])
            + "\n\n" + e["description"])


def s_e11():
    e = load("e11_client_selection")
    if not e:
        return missing("e11_client_selection", "python experiments/run_all.py --only E11")
    rows = [[k, pm(v["auc"]), pm(v["worst_hospital_auc"]), pm(v["mean_cohort_js"], 4),
             f"{v['participation_min_max'][0]}–{v['participation_min_max'][1]}"] for k, v in e["summary"].items()]
    return (e["description"] + "\n\n"
            + table(["selection", "AUC", "worst-hospital AUC", "cohort JS", "times each hospital picked"], rows))


def s_deploy():
    out = []
    d = load("distributed_run")
    if d:
        h = d["federated_holdout"]
        out.append(f"**HTTP nodes** (`experiments/run_distributed_local.py`): {len(d['nodes'])} hospital processes, "
                   f"{d['rounds']} rounds, aggregator `{d['aggregator']}` → pooled test AUC (binned) "
                   f"{f3(h['auc_binned'])}, F1 {f3(h['f1'])}, {f3(d['bytes_over_http'] / 1e6, 2)} MB over HTTP.")
    else:
        out.append(missing("distributed_run", "python experiments/run_distributed_local.py"))
    f = load("flower_run")
    if f:
        rows = []
        for k, v in f["runs"].items():
            eps, cross = v.get("final_epsilon") or {}, v.get("epsilon_cross_check_medfed") or {}
            rows.append([k, v.get("framework", ""), f3(v["common_test"]["auc"]),
                         f3(max(eps.values()), 2) if eps else "—", f3(max(cross.values()), 2) if cross else "—"])
        out.append("**Flower + Opacus + PyTorch** (`flower_port/`): " + f["description"] + "\n\n"
                   + table(["run", "framework", "common-test AUC", "max ε (Opacus)", "max ε (medfed accountant)"],
                           rows))
    else:
        out.append(missing("flower_run", ".venv-flower/Scripts/python flower_port/run_local.py"))
    return "\n\n".join(out)


TEMPLATE = """<!-- GENERATED by docs/build_readme.py from results/*.json — edit the generator, not this file. -->
# MedFederate — Trust Before Intelligence

**TechFiesta HC-07: Privacy-Preserving Federated Healthcare Intelligence Network.** A working prototype in which
simulated hospitals train a heart-disease risk model together without sharing patient rows, while the network
tracks each hospital's privacy budget, scores how trustworthy each hospital's contribution looks, attacks itself,
and checks whether the shared model is actually better and fair for every hospital before release.

> ⚠️ {disclaimer}

## The four pillars
1. **Privacy Budget Intelligence** — per-hospital ε ledger on a vetted RDP accountant (`medfed/privacy.py`): warnings,
   hard blocks before a budget would be exceeded, persistence across restarts, and an auto-tuner that recommends the
   best measured (σ, rounds) for an ε budget.
2. **Trust-Aware Federation** — `medfed/trust.py` scores compliance, consistency, behaviour and reliability per
   hospital and per round → accept / down-weight / flag / quarantine. Signals for human review, never proof of malice.
3. **Adversarial Privacy Lab** — poisoning, noise, label-flip, free-rider, sybil and dropout attacks against seven
   defences, plus membership inference with bootstrap confidence intervals.
4. **Federated Clinical Consensus** — per-hospital regression checks, age-band subgroup disparity and a verdict,
   computed from aggregates only (confusion counts, score histograms, noisy binned histograms).

Also: federated holdout evaluation and threshold selection, drift monitoring, federated feature importance,
calibration, representation-aware client selection, model registry with rollback and a signed Model Passport,
secure-aggregation simulation, int8 update quantisation, HTTP hospital nodes (one container each) and a
Flower + Opacus + PyTorch port.

## Architecture
```mermaid
flowchart LR
  subgraph H["Hospitals (rows never leave)"]
    H0["CityCare node"]; H1["RuralHealth node"]; H2["HeartFirst node"]; H3["MediPlus node"]
  end
  subgraph C["Coordinator"]
    TR["Trust engine"] --> AG["Aggregator<br/>FedAvg / median / trimmed / clip / trust"]
    LG["Privacy ledger<br/>(RDP accountant)"]
    GD["Validation guard<br/>+ model registry"]
  end
  H0 & H1 & H2 & H3 -- "weight updates<br/>(DP-SGD, optional secure-agg masking)" --> TR
  AG -- "global model" --> H0 & H1 & H2 & H3
  H0 & H1 & H2 & H3 -- "aggregates only:<br/>counts, histograms, ε spend" --> AN["Clinical consensus,<br/>drift, calibration"]
  GD --> PP["Signed Model Passport"]
  AN & PP & LG --> UI["FastAPI + Streamlit dashboard"]
```

## How to run
```bash
pip install -r requirements.txt
pip install --no-deps -r requirements-dp.txt   # dp-accounting without its stale typing-extensions pin
python experiments/run_all.py                   # all experiments, 3 seeds (~5 min) -> results/*.json
python -m pytest tests -q                       # tests
streamlit run dashboard/app.py                  # dashboard (reads results/, demo never waits)
uvicorn api.main:app                            # API, docs at http://localhost:8000/docs
python experiments/run_distributed_local.py     # 4 hospital processes over HTTP + coordinator
docker compose up --build                       # one container per hospital + coordinator + API + dashboard
python docs/build_readme.py                     # regenerate this README from results/
python web/build_data.py && python web/bundle.py # interactive website -> web/dist/medfederate.html
```
**Interactive website** (`web/`): a live federation lab that trains in the browser (JavaScript port of `medfed`:
same model, DP-SGD + RDP accountant, aggregators, trust engine, attacks) plus every result above, read from
`web/data.json` (built from `results/`). Open `web/dist/medfederate.html` directly, or serve the folder:
`python -m http.server --directory web`. Press **Guided demo** (or open `?demo`) for a self-running tour of the
whole story; **Live Simulation** animates each round step by step and has a pop-out window (`?solo#simulation`).
Online copy: https://krushna-pisal.github.io/FiestaForgers/ (deployed by `.github/workflows/pages.yml` from `main`).
**Flower / Opacus port** (needs PyTorch; kept in its own environment):
```bash
py -3.12 -m venv .venv-flower
.venv-flower/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv-flower/Scripts/python -m pip install flwr opacus numpy scipy scikit-learn absl-py attrs dm-tree mpmath
.venv-flower/Scripts/python -m pip install --no-deps -r requirements-dp.txt
.venv-flower/Scripts/python flower_port/run_local.py --rounds 10
```

## Results
_Generated from `results/` (seeds {seeds}). Synthetic data — read the limitations first._

### E1 — Does federation help?
{e1}

### E2 — Privacy–utility trade-off and auto-tuner
{e2}

### E3 — Membership inference
{e3}

### E4 — Attack × defence matrix and trust engine
{e4}

### E6 — Communication and scalability
{e6}

### E7 — Federated Clinical Consensus
{e7}

### E8 — Privacy ledger: budgets, blocking, persistence
{e8}

### E9 — Governance: rollback and Model Passport
{e9}

### E10 — Calibration
{e10}

### E11 — Client selection
{e11}

### Deployment checks
{deploy}

## Assumptions
- Four hospitals with different age mixes, risk-factor prevalence and slightly different true risk functions
  (non-IID, concept shift); more hospitals for scalability tests are generated by cycling these profiles.
- Features are standardised with fixed clinical reference constants, not with any hospital's statistics.
- The coordinator is honest-but-curious; attackers control at most a minority of updates (or add sybils).
- DP is record-level, per hospital, for that hospital's updates; δ = 1e-5.

## Honest limitations
- **Synthetic data, simulated hospitals.** Outputs are risk estimates for decision support, not diagnoses, and
  would need clinical validation.
- **Secure aggregation is a simulation** (pairwise masking mod 2³²; seeds from one RNG, no key agreement, no dropout
  recovery). It hides individual updates from the server only under that model.
- **Design tension:** secure aggregation lets the server see only the sum, so per-client defences (trust scoring,
  robust aggregation) cannot run under it — and under attack it is exactly as vulnerable as FedAvg (E4).
- **The validation guard is all-or-nothing:** against an attacker active from round 1 it rejects every round and the
  model never learns (E4); it helps once a good model exists (E9).
- **ε values at useful utility are large** by textbook standards (E2), and DP costs little utility here because the
  task is easy — do not generalise that.
- **DP noise hurts calibration** much more than it hurts AUC (E10): predicted risks drift from observed rates, so a
  DP model would need recalibration before its probabilities are shown to clinicians.
- **Federated gain over local-only training is small** on this data (E1).
- **Trust scores are signals, not verdicts.** The original engine (v1) frequently down-weighted honest hospitals (E4)
  because its consistency signal collapsed after convergence; v2 fixes that and catches sybils, but was designed
  after seeing E4 — E4b re-tests it on held-out seeds — and **subtle (2×) attacks still mostly evade detection**.
- **Representation-aware selection** makes cohorts more representative but did not improve accuracy here (E11).
- The Model Passport uses HMAC (symmetric); production would use per-institution asymmetric keys.
- The clinical consensus verdict is not stable across seeds (E7).

## Repository layout
```
medfed/        core library: data, model, fl, privacy, trust, attacks, analytics, governance, node
experiments/   run_all.py (E1-E11), coordinator.py, run_distributed_local.py, smoke.py
api/           FastAPI backend          dashboard/  Streamlit app
flower_port/   Flower + Opacus + PyTorch port      tests/  pytest suite
docs/          build_readme.py (this README)       results/  pre-computed results
web/           interactive website: sim.js (JS port), app.js, build_data.py, bundle.py
```
"""


def main():
    m = load("manifest") or {}
    disclaimer = m.get("disclaimer") or ("Experimental risk estimates on SYNTHETIC data. Decision support only - "
                                         "not a diagnosis.")
    text = TEMPLATE.format(disclaimer=disclaimer, seeds=m.get("seeds", "?"), e1=s_e1(), e2=s_e2(), e3=s_e3(),
                           e4=s_e4(), e6=s_e6(), e7=s_e7(), e8=s_e8(), e9=s_e9(), e10=s_e10(), e11=s_e11(),
                           deploy=s_deploy())
    out = os.path.join(ROOT, "README.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {out} ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
