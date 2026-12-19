"""MedFederate dashboard (Streamlit).

    streamlit run dashboard/app.py

Reads the pre-computed results/*.json (run `python experiments/run_all.py`
first) so the demo never waits. Only the Attack Lab runs live (a few seconds).
Every number on screen comes from those files or from a live run - none are
typed in here.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from medfed.analytics import metrics_at  # noqa: E402
from medfed.attacks import AttackSpec  # noqa: E402
from medfed.data import make_common_test, make_network  # noqa: E402
from medfed.fl import ClientConfig, run_federation  # noqa: E402
from medfed.governance import verify_passport  # noqa: E402
from medfed.model import MLP  # noqa: E402
from medfed.privacy import recommend  # noqa: E402
from medfed.trust import TrustEngine  # noqa: E402

RESULTS = os.environ.get("MEDFED_RESULTS_DIR") or os.path.join(ROOT, "results")

# Validated categorical palette (fixed order; colour follows the entity, never its rank)
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
HOSP_COLOR = {"CityCare": SLOT[0], "RuralHealth": SLOT[1], "HeartFirst": SLOT[2], "MediPlus": SLOT[3]}
METHOD_COLOR = {"fedavg": SLOT[0], "fedprox": SLOT[1], "centralized": SLOT[2], "local": SLOT[3],
                "dp_sigma_1.5": SLOT[4], "trust_under_poison": SLOT[5], "fedavg_under_poison": SLOT[7]}
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
STATUS_ICON = {"ok": "🟢 ok", "warning": "🟠 warning", "exhausted": "🔴 exhausted",
               "accept": "🟢 accept", "downweight": "🟡 downweight", "flag": "🟠 flag",
               "quarantine": "🔴 quarantine"}
LINE = dict(width=2)

st.set_page_config(page_title="MedFederate", page_icon="🩺", layout="wide")


@st.cache_data
def load(name: str):
    path = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def need(name: str):
    d = load(name)
    if d is None:
        st.error(f"`results/{name}.json` is missing. Run `python experiments/run_all.py` first.")
        st.stop()
    return d


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def pm(d, digits=3):
    if not d or d.get("mean") is None:
        return "n/a"
    return f"{d['mean']:.{digits}f} ± {d['std']:.{digits}f}"


def style(fig, height=360, ytitle=None, xtitle=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.3, title_text=""), template="plotly_white")
    fig.update_xaxes(showgrid=False, title=xtitle)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", title=ytitle)
    return fig


def tile(col, label, value, note=None):
    """Metric with a plain caption instead of an arrowed delta (context, not change)."""
    with col.container(border=True):
        st.metric(label, value)
        if note:
            st.caption(note)


def disclaimer():
    m = load("manifest")
    if m:
        st.caption("⚠️ " + m["disclaimer"])


# =========================================================================== pages
def page_overview():
    st.title("MedFederate — Trust Before Intelligence")
    st.write("Privacy-preserving federated learning across four **simulated** hospitals "
             "(synthetic heart-disease data). Raw patient rows never leave a hospital: the coordinator "
             "only sees model updates and aggregate statistics.")
    disclaimer()
    e1, e2, e3, e4 = need("e1_baselines"), need("e2_privacy_utility"), need("e3_membership_inference"), need("e4_attack_matrix")
    s = e1["summary"]
    tiles = []
    tiles.append(("FedAvg AUC (common test)", f"{s['fedavg']['auc']['mean']:.3f}",
                  f"{e1['fedavg_minus_local_auc']['mean']:+.3f} vs local-only mean · "
                  f"sd {s['fedavg']['auc']['std']:.3f} over {len(e1['config']['seeds'])} seeds"))
    rec = next((r for r in e2["recommendations"] if r["feasible"]), None)
    if rec:
        cfg = rec["config"]
        tiles.append((f"AUC with DP at ε ≤ {rec['eps_target']}", f"{cfg['auc']:.3f}",
                      f"σ={cfg['sigma']}, {cfg['rounds']} rounds, worst-hospital ε={cfg['eps_max']:.2f}"))
    m = e4["matrix"]["poison"]
    tiles.append(("AUC under poisoning: FedAvg → Trust", f"{m['fedavg']['auc']['mean']:.3f} → {m['trust']['auc']['mean']:.3f}",
                  "one hospital sends sign-flipped, scaled updates"))
    mi = e3["summary"]
    dpk = [k for k in mi if k.startswith("dp_")][0]
    tiles.append(("Membership-inference AUC: no DP → DP", f"{mi['no_dp']['auc']['mean']:.3f} → {mi[dpk]['auc']['mean']:.3f}",
                  f"chance = 0.5 · {dpk.replace('dp_sigma_', 'σ=')}"))
    for i in range(0, len(tiles), 2):
        cols = st.columns(2)
        for col, (label, value, note) in zip(cols, tiles[i:i + 2]):
            with col.container(border=True):
                st.metric(label, value)
                st.caption(note)

    st.subheader("Four pillars")
    a, b = st.columns(2)
    a.markdown("**1. Privacy Budget Intelligence** — per-hospital ε ledger (RDP accountant), warnings, "
               "hard blocks when a budget would be exceeded, persists across restarts.")
    a.markdown("**2. Trust-Aware Federation** — compliance / consistency / behaviour / reliability "
               "scores → accept, down-weight, flag, quarantine. Signals for review, not verdicts.")
    b.markdown("**3. Adversarial Privacy Lab** — poison, noise, label-flip, free-rider, sybil, dropout, "
               "plus membership inference with bootstrap CIs.")
    b.markdown("**4. Federated Clinical Consensus** — per-hospital regression check, age-band subgroup "
               "disparity and a verdict, from aggregate-only sharing.")
    with st.expander("Honest limitations", expanded=True):
        st.markdown("""
- Hospitals are **simulated** and data is **synthetic**; outputs are risk estimates for decision support, not diagnoses.
- Secure aggregation is a **simulation** (pairwise masking; no key agreement, no dropout recovery).
- Secure aggregation hides individual updates, so per-client defences (trust scoring, robust aggregation) **cannot** run under it — see the Security page.
- DP is record-level, per hospital. The ε values achieved at useful utility are large by textbook standards.
- The federated gain over local-only training is **small** on this synthetic data.
- Trust detection produces false positives and negatives; a low score is not proof of malice.
""")
    man = load("manifest")
    if man:
        st.caption(f"Results: seeds {man['seeds']}, quick={man['quick']}, medfed {man['medfed_version']}, "
                   f"Python {man['python']}.")


def page_training():
    st.title("Training: does federation help?")
    e1, e5, e6 = need("e1_baselines"), need("e5_convergence"), need("e6_communication")
    st.caption(e1["description"])
    s = e1["summary"]
    order = ["fedavg", "fedprox", "centralized_reference", "centralized_fixed_budget", "local_mean"] + \
        [k for k in s if k.startswith("local:")]
    df = pd.DataFrame([{"method": k, "AUC": s[k]["auc"]["mean"], "AUC sd": s[k]["auc"]["std"],
                        "F1": s[k]["f1"]["mean"], "recall": s[k].get("recall", {}).get("mean"),
                        "ECE": s[k].get("ece", {}).get("mean")} for k in order])
    st.dataframe(df.style.format(precision=3, na_rep="—"), hide_index=True, use_container_width=True)
    st.info(f"FedAvg − local-only mean AUC: **{pm(e1['fedavg_minus_local_auc'])}** over seeds "
            f"{e1['config']['seeds']}. Small, consistent gain — reported as measured. The centralised model "
            "pools rows (never done by the real system) and is a reference only; it over-trains at the fixed "
            "budget, so it is also shown early-stopped on pooled validation loss.")

    st.subheader("Convergence (common test AUC per round, mean over seeds)")
    rounds = e5["rounds"]
    fig = go.Figure()
    for k in ("fedavg", "fedprox", "centralized", "local", "dp_sigma_1.5"):
        if k in e5["auc"]:
            fig.add_scatter(x=rounds, y=e5["auc"][k]["mean"], name=k, mode="lines",
                            line=dict(color=METHOD_COLOR[k], **LINE))
    st.plotly_chart(style(fig, ytitle="AUC", xtitle="round"), use_container_width=True)
    st.caption(e5["description"])

    st.subheader("Each hospital on its own private test set")
    rows = []
    for h, v in e1["own_test"].items():
        for m in ("local", "fedavg", "personalized"):
            rows.append({"hospital": h, "model": m, "AUC": v[m]["auc"]["mean"], "F1": v[m]["f1"]["mean"],
                         "recall": v[m]["recall"]["mean"]})
    od = pd.DataFrame(rows)
    fig = px.bar(od, x="hospital", y="AUC", color="model", barmode="group",
                 color_discrete_map={"local": SLOT[3], "fedavg": SLOT[0], "personalized": SLOT[6]})
    fig.update_traces(marker_line_width=2, marker_line_color="white")
    ymin = max(0.0, od["AUC"].min() - 0.03)
    fig.update_yaxes(range=[ymin, min(1.0, od["AUC"].max() + 0.01)])
    st.plotly_chart(style(fig, ytitle="AUC (axis truncated)"), use_container_width=True)
    with st.expander("Table"):
        st.dataframe(od.style.format(precision=3), hide_index=True, use_container_width=True)

    e10 = load("e10_calibration")
    if e10:
        st.subheader("Calibration (pooled reliability diagram)")
        st.caption(e10["description"])
        a, b = st.columns([3, 2])
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect calibration",
                        line=dict(color="gray", dash="dot", width=2))
        cal_color = {"fedavg": SLOT[0], "local_only": SLOT[3], "dp_sigma_1.5": SLOT[4], "personalized": SLOT[6]}
        for k, v in e10["summary"].items():
            fig.add_scatter(x=v["mean_predicted"], y=v["observed_rate"], mode="lines+markers", name=k,
                            line=dict(color=cal_color.get(k), **LINE), marker=dict(size=8))
        a.plotly_chart(style(fig, 380, "observed event rate", "mean predicted risk"), use_container_width=True)
        b.dataframe(pd.DataFrame([{"model": k, "ECE": v["ece"]["mean"], "sd": v["ece"]["std"]}
                                  for k, v in e10["summary"].items()]).style.format(precision=3),
                    hide_index=True, use_container_width=True)
        b.caption("ECE = expected calibration error, lower is better. Risk estimates only — not diagnoses.")

    e11 = load("e11_client_selection")
    if e11:
        st.subheader("Client selection: representation-aware vs random")
        st.caption(e11["description"])
        sm = e11["summary"]
        c = st.columns(len(sm))
        for col, (k, v) in zip(c, sm.items()):
            tile(col, f"{k} selection", f"AUC {v['auc']['mean']:.3f}",
                 f"worst hospital AUC {v['worst_hospital_auc']['mean']:.3f} · cohort JS "
                 f"{v['mean_cohort_js']['mean']:.4f} · each hospital picked {v['participation_min_max'][0]}–"
                 f"{v['participation_min_max'][1]}x")
        st.info("The selector does make each round's cohort far more representative (lower JS), but on this "
                "synthetic task that does not translate into better accuracy — reported as measured.")

    st.subheader("Communication & scalability")
    cm = e6["communication"]
    c = st.columns(3)
    tile(c[0], "Bytes per run (float32)", f"{cm['float32']['bytes']['mean'] / 1e6:.2f} MB")
    tile(c[1], "int8 quantised", f"{cm['int8']['bytes']['mean'] / 1e6:.2f} MB",
         f"{cm['bytes_saving_frac'] * 100:.0f}% fewer bytes")
    tile(c[2], "AUC change from int8", f"{-cm['auc_cost_of_int8']['mean']:+.4f}", "int8 minus float32")
    sc = pd.DataFrame([{"hospitals": r["n_hospitals"], "secure agg": "secure agg on" if r["secure_agg"] else "secure agg off",
                        "seconds/round": r["seconds_per_round"]["mean"], "MB total": r["bytes"]["mean"] / 1e6,
                        "AUC": r["auc"]["mean"]} for r in e6["scalability"]["rows"]])
    a, b = st.columns(2)
    for col, y in ((a, "seconds/round"), (b, "MB total")):
        fig = px.line(sc, x="hospitals", y=y, color="secure agg", markers=True,
                      color_discrete_map={"secure agg off": SLOT[0], "secure agg on": SLOT[1]})
        fig.update_traces(line=LINE, marker=dict(size=9))
        fig.update_xaxes(type="log", tickvals=sorted(sc["hospitals"].unique()))
        col.plotly_chart(style(fig, 300, y, "hospitals (log)"), use_container_width=True)
    st.caption(e6["description"])
    with st.expander("Table"):
        st.dataframe(sc.style.format(precision=3), hide_index=True, use_container_width=True)


def page_privacy():
    st.title("Privacy Budget Intelligence")
    e2, e8 = need("e2_privacy_utility"), need("e8_ledger")
    st.caption(e2["description"])
    sw = pd.DataFrame(e2["sweep"])
    sw["setting"] = sw["rounds"].astype(str) + " rounds"
    fig = px.line(sw.sort_values("eps_max"), x="eps_max", y="auc", color="setting", markers=True,
                  hover_data=["sigma", "f1", "eps_min"],
                  color_discrete_sequence=[SLOT[0], SLOT[1], SLOT[2]])
    fig.update_traces(line=LINE, marker=dict(size=9))
    npv = e2["non_private"]["auc"]["mean"]
    fig.add_hline(y=npv, line_dash="dot", line_color="gray",
                  annotation_text=f"no DP ({e2['non_private']['rounds']} rounds): {npv:.3f}")
    fig.update_xaxes(type="log")
    lo_y = min(float(sw["auc"].min()), npv)
    fig.update_yaxes(range=[lo_y - 0.03, max(float(sw["auc"].max()), npv) + 0.01])
    st.subheader("Privacy–utility trade-off")
    st.plotly_chart(style(fig, ytitle="AUC (common test)", xtitle="worst-hospital ε (log scale)"),
                    use_container_width=True)
    with st.expander("Sweep table"):
        st.dataframe(sw[["sigma", "rounds", "eps_max", "eps_min", "auc", "auc_std", "f1"]]
                     .style.format(precision=3), hide_index=True, use_container_width=True)

    st.subheader("Auto-tuner")
    lo, hi = float(sw["eps_max"].min()), float(sw["eps_max"].max())
    target = st.slider("Maximum ε any hospital may spend", 0.5, min(50.0, hi), min(8.0, hi), 0.5)
    r = recommend(e2["sweep"], target)
    if r["feasible"]:
        c = r["config"]
        st.success(f"Recommended: **σ = {c['sigma']}**, **{c['rounds']} rounds** → AUC {c['auc']:.3f}, "
                   f"F1 {c['f1']:.3f}, worst-hospital ε {c['eps_max']:.2f}. ({r['reason']})")
    else:
        st.warning(f"Infeasible: {r['reason']}. Use larger σ, fewer rounds or larger hospitals.")
    st.caption("Recommends only configurations that were actually measured — nothing is extrapolated.")

    st.subheader("Per-hospital ledger (limit → block, persistence across restart)")
    st.caption(e8["description"])
    names = list(e8["hospitals"].values())
    tl = e8["timeline"]
    fig = go.Figure()
    for n in names:
        fig.add_scatter(x=[t["round"] for t in tl], y=[t["status"][n]["epsilon"] for t in tl], name=n,
                        mode="lines", line=dict(color=HOSP_COLOR.get(n), **LINE))
    lim = e8["limits"][names[0]]
    fig.add_hline(y=lim, line_dash="dash", line_color="#dc3c3d", annotation_text=f"limit ε={lim}")
    fig.add_hline(y=lim * e8["warn_frac"], line_dash="dot", line_color="#fbb315",
                  annotation_text=f"warning at {int(e8['warn_frac'] * 100)}%")
    pc = e8["persistence_check"]
    if pc:
        fig.add_vline(x=pc["round"] - 0.5, line_dash="dot", line_color="gray", annotation_text="ledger reloaded from disk")
    st.plotly_chart(style(fig, ytitle="cumulative ε", xtitle="round"), use_container_width=True)
    blocked = {e["hospital_name"] for e in e8["events"] if e["event"] == "budget_exhausted"}
    fin = pd.DataFrame([{"hospital": n, "ε spent": v["epsilon"], "limit": v["limit"], "remaining": v["remaining"],
                         "state": "🔴 blocked (next round would exceed)" if n in blocked
                         else STATUS_ICON.get(v["state"], v["state"]), "DP steps": v["steps"]}
                        for n, v in e8["final"].items()])
    st.dataframe(fin.style.format(precision=2), hide_index=True, use_container_width=True)
    if pc:
        same = all(abs(pc["eps_before"][k] - pc["eps_after_reload"][k]) < 1e-9 for k in pc["eps_before"])
        st.write(("✅" if same else "❌") + f" After reload at round {pc['round']} every hospital's ε was "
                 + ("unchanged — spend persists." if same else "different!"))
    ev = [e for e in e8["events"] if e["event"] == "budget_exhausted"]
    if ev:
        first = {}
        for e in ev:
            first.setdefault(e["hospital_name"], e["round"])
        st.write("🔴 First blocked round: " + ", ".join(f"**{k}** round {v}" for k, v in first.items()))
    with st.expander("All ledger events"):
        st.dataframe(pd.DataFrame(e8["events"]), hide_index=True, use_container_width=True)


def page_security():
    st.title("Security: Trust-Aware Federation & Adversarial Lab")
    e4, e3 = need("e4_attack_matrix"), need("e3_membership_inference")
    st.caption(e4["description"])
    defs = e4["defenses"]
    atts = list(e4["matrix"])
    z = [[e4["matrix"][a][d]["auc"]["mean"] for d in defs] for a in atts]
    fig = px.imshow(z, x=defs, y=atts, text_auto=".3f", aspect="auto", color_continuous_scale=BLUE_RAMP,
                    zmin=0.5, zmax=max(max(r) for r in z), labels=dict(color="AUC"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10))
    st.subheader("Attack × defence — final AUC (mean over seeds)")
    st.plotly_chart(fig, use_container_width=True)
    st.warning("**Design tension:** secure aggregation lets the server see only the sum, so it is exactly as "
               "vulnerable as FedAvg to poisoning and sybils. The validation guard rejects a whole round when "
               "the pooled validation loss worsens — it stops damage but, against an attacker active from round "
               "1, it also stops learning.")

    st.subheader("Trust engine detection: v1 (original) vs v2")
    st.caption("Detection = attacker flagged/quarantined per (round, client). Honest down-weighted = the soft "
               "false positive. v1's consistency signal fell to 0 for every hospital once the model converged "
               "(non-IID hospitals pull in different directions), so it down-weighted honest hospitals about half "
               "the time. v2 scores consistency relative to the cohort, combines signals geometrically and "
               "rejects near-identical updates (sybils).")
    rows = []
    for a in atts:
        for d, label in (("trust_v1", "v1"), ("trust", "v2")):
            t = e4["matrix"][a].get(d)
            if not t or "detection_rate" not in t:
                continue
            rows.append({"attack": a, "engine": label, "detection rate": t["detection_rate"]["mean"],
                         "false-positive rate": t["false_positive_rate"]["mean"],
                         "honest down-weighted": t["honest_downweight_rate"]["mean"], "AUC": t["auc"]["mean"]})
    st.dataframe(pd.DataFrame(rows).style.format(precision=2, na_rep="n/a (no attacker)"),
                 hide_index=True, use_container_width=True)
    hb = load("e4b_trust_holdout")
    if hb:
        st.markdown("**Held-out check** — v2 was designed after looking at the results above, so it is re-tested "
                    "on unseen seeds and attacks it was not tuned for:")
        st.caption(hb["description"])
        hrows = [{"attack": r["attack"], "engine": r["version"],
                  "detection rate": r["detection_rate"]["mean"] if r["detection_rate"] else None,
                  "honest down-weighted": r["honest_downweight_rate"]["mean"],
                  "AUC": r["auc"]["mean"]} for r in hb["rows"]]
        st.dataframe(pd.DataFrame(hrows).style.format(precision=2, na_rep="n/a (no attacker)"),
                     hide_index=True, use_container_width=True)
        st.caption("Subtle (2x) attacks largely evade both engines; norm clipping keeps their damage small. "
                   "Scores are signals for human review, never proof of malice.")

    st.subheader("Membership inference (privacy attack)")
    st.caption(e3["description"])
    sm = e3["summary"]
    md = pd.DataFrame([{"setting": k, "AUC": v["auc"]["mean"], "sd": v["auc"]["std"],
                        "significant seeds": f"{v['significant_seeds']}/{v['n_seeds']}",
                        "utility AUC": v["utility_auc"]["mean"],
                        "ε (worst)": v["eps_max"]["mean"] if v.get("eps_max") else None} for k, v in sm.items()])
    fig = go.Figure(go.Bar(x=md["setting"], y=md["AUC"], error_y=dict(type="data", array=md["sd"]),
                           marker_color=SLOT[0], marker_line_color="white", marker_line_width=2))
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", annotation_text="chance 0.5")
    fig.update_yaxes(range=[0.4, max(0.8, float(md["AUC"].max()) + 0.05)])
    st.plotly_chart(style(fig, 320, "attack AUC (axis from 0.4)"), use_container_width=True)
    st.dataframe(md.style.format(precision=3, na_rep="—"), hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("🧪 Live Attack Lab")
    hs = make_network(4, 0)
    c = st.columns(4)
    attack = c[0].selectbox("Attack", ["poison", "noise", "labelflip", "freerider", "sybil", "dropout", "none"])
    defense = c[1].selectbox("Defence", ["trust", "trust_v1", "fedavg", "median", "trimmed_mean", "clip_fedavg",
                                         "guard", "secure_agg"])
    attacker = c[2].selectbox("Compromised hospital", range(4), index=3, format_func=lambda i: hs[i].name)
    rounds = c[3].slider("Rounds", 4, 20, 10)
    if st.button("▶ Run federation now", type="primary"):
        with st.spinner("Training across 4 simulated hospitals..."):
            res = live_attack(attack, defense, attacker, rounds)
        st.session_state["lab"] = res
    res = st.session_state.get("lab")
    if res:
        a, b = st.columns([2, 1])
        fig = go.Figure()
        fig.add_scatter(x=res["rounds"], y=res["auc"], mode="lines+markers", name=res["label"],
                        line=dict(color=SLOT[0], **LINE), marker=dict(size=8))
        fig.add_scatter(x=res["rounds"], y=res["baseline"], mode="lines", name="no attack, FedAvg",
                        line=dict(color="gray", dash="dot", width=2))
        a.plotly_chart(style(fig, 320, "AUC", "round"), use_container_width=True)
        b.metric("Final AUC", f"{res['auc'][-1]:.3f}", delta=f"{res['auc'][-1] - res['baseline'][-1]:+.3f} vs no attack")
        b.caption(f"No-attack FedAvg: {res['baseline'][-1]:.3f}")
        b.write(f"Events: {res['events'] or 'none'}")
        if res["trust"]:
            st.dataframe(pd.DataFrame(res["trust"]).style.format(precision=2), hide_index=True,
                         use_container_width=True)


def live_attack(attack, defense, attacker, rounds):
    hs = make_network(4, 0)
    _, Xc, yc = make_common_test(0, n=2000)
    model, cc = MLP(), ClientConfig()
    if attack == "sybil":
        spec = AttackSpec("sybil", (), 3.0, n_sybil=2)
    elif attack == "dropout":
        spec = AttackSpec("dropout", (attacker,), p_drop=0.5)
    else:
        spec = AttackSpec(attack, (attacker,) if attack != "none" else (), 5.0)
    kw = {"guard": {"aggregator": "fedavg", "guard": True},
          "secure_agg": {"aggregator": "fedavg", "secure": True},
          "trust_v1": {"aggregator": "trust", "trust": TrustEngine(version="v1")}}.get(defense, {"aggregator": defense})
    r = run_federation(hs, model, rounds, cc, attack=spec, seed=0, eval_set=(Xc, yc), **kw)
    base = run_federation(hs, model, rounds, cc, seed=0, eval_set=(Xc, yc))
    hist = [h for h in r["history"] if not h.get("skipped")]
    trust = []
    if r["trust"] is not None and r["trust"].history:
        for cid, v in r["trust"].history[-1].items():
            trust.append({"client": hs[cid].name if cid < 1000 else f"sybil-{cid - 1000}",
                          "score": v["score"], "C": v["C"], "V": v["V"], "P": v["P"], "R": v["R"],
                          "action": STATUS_ICON.get(v["action"], v["action"]),
                          "actually malicious": "yes" if cid in hist[-1]["evil_ids"] and attack != "dropout" else "no"})
    ev = {}
    for e in r["events"]:
        ev[e["event"]] = ev.get(e["event"], 0) + 1
    return {"rounds": [h["round"] for h in hist], "auc": [h["auc"] for h in hist],
            "baseline": [h["auc"] for h in base["history"]][:len(hist)],
            "label": f"{attack} vs {defense}", "trust": trust, "events": ev}


def page_analytics():
    st.title("Federated Clinical Consensus")
    e7 = need("e7_analytics")
    st.caption(e7["description"])
    st.warning(e7["disclaimer"])
    cons = e7["consensus"]
    verdict_icon = {"suitable_for_further_evaluation": "🟢", "needs_review": "🟠", "not_recommended": "🔴"}
    vs = e7["verdicts"]
    st.subheader(f"{verdict_icon.get(cons['verdict'], '')} Verdict (seed 0): {cons['verdict'].replace('_', ' ')}")
    st.write("Verdicts across seeds: " + ", ".join(f"{verdict_icon.get(v, '')} {v.replace('_', ' ')}" for v in vs))
    if len(set(vs)) > 1:
        st.info("The verdict is **not stable across seeds** — exactly the kind of uncertainty a clinical "
                "governance board should see before approving a shared model.")
    ans = cons["answers"]
    c = st.columns(4)
    tile(c[0], "Improves most hospitals?", "yes" if ans["improves_across_most_hospitals"] else "no",
         f"{cons['improved_hospitals']}/{cons['n_hospitals']} improved")
    tile(c[1], "Any hospital regresses?", "yes" if ans["any_hospital_regresses"] else "no",
         ", ".join(cons["regressions"]) or "none")
    tile(c[2], "Any age band disadvantaged?", "yes" if ans["any_population_disadvantaged"] else "no",
         ", ".join(cons["disadvantaged_groups"]) or "none")
    tile(c[3], "Federated threshold", f"{e7['threshold']:.2f}", "Youden J on pooled histograms")
    rows = [{"hospital": r["hospital"], "AUC local": r["local"]["auc"], "AUC fed": r["federated"]["auc"],
             "Δ AUC": r["delta"]["auc"], "Δ recall": r["delta"]["recall"], "Δ F1": r["delta"]["f1"],
             "regression": "⚠️ yes" if r["regression"] else "no"} for r in cons["per_hospital"]]
    st.dataframe(pd.DataFrame(rows).style.format(precision=3), hide_index=True, use_container_width=True)

    st.subheader("Age-band subgroups (pooled from per-hospital counts; small cells suppressed)")
    sg = []
    for band in cons["subgroups_federated"]:
        f, l = cons["subgroups_federated"][band], cons["subgroups_local_only"][band]
        sg.append({"age band": band, "n": f.get("n"),
                   "recall fed": None if f["suppressed"] else f["recall"],
                   "recall local": None if l["suppressed"] else l["recall"],
                   "FNR fed": None if f["suppressed"] else f["fnr"]})
    st.dataframe(pd.DataFrame(sg).style.format(precision=3, na_rep="suppressed"), hide_index=True,
                 use_container_width=True)

    a, b = st.columns(2)
    imp = pd.DataFrame([{"feature": k, "AUC drop": v["mean"], "sd": v["std"]} for k, v in e7["importance"].items()])
    imp = imp.sort_values("AUC drop")
    fig = go.Figure(go.Bar(x=imp["AUC drop"], y=imp["feature"], orientation="h", marker_color=SLOT[0],
                           error_x=dict(type="data", array=imp["sd"]), marker_line_color="white", marker_line_width=2))
    a.subheader("Federated permutation importance")
    a.plotly_chart(style(fig, 420, None, "AUC drop when permuted"), use_container_width=True)
    b.subheader("Drift vs network (noisy histograms, ε=1)")
    dr = []
    for h, feats in e7["drift"].items():
        for fname, v in feats.items():
            if isinstance(v, dict):
                dr.append({"hospital": h, "feature": fname, "PSI": v["psi"], "JS": v["js"],
                           "Wasserstein": v["wasserstein"], "level": v.get("level")})
    ddf = pd.DataFrame(dr)
    icon = {"stable": "🟢 stable", "moderate": "🟠 moderate", "significant": "🔴 significant"}
    ddf["level"] = ddf["level"].map(lambda x: icon.get(x, x))
    b.dataframe(ddf.style.format(precision=3), hide_index=True, use_container_width=True, height=420)
    st.caption("PSI < 0.1 stable, 0.1–0.25 moderate, > 0.25 significant. Older/sicker populations "
               "drifting from the network average is expected, not an error.")


def page_governance():
    st.title("Governance: registry, rollback, Model Passport")
    e9 = need("e9_governance")
    st.caption(e9["description"])
    fig = go.Figure()
    for k, col, name in (("no_guard", SLOT[7], "no guard (registry rolls back afterwards)"),
                         ("with_guard", SLOT[0], "validation guard on")):
        fig.add_scatter(y=e9[k]["auc_curve"], x=list(range(1, len(e9[k]["auc_curve"]) + 1)), name=name,
                        mode="lines", line=dict(color=col, **LINE))
    fig.add_vline(x=e9["attack"]["start_round"], line_dash="dot", line_color="gray", annotation_text="attack starts")
    st.plotly_chart(style(fig, ytitle="AUC", xtitle="round"), use_container_width=True)
    ng, wg = e9["no_guard"], e9["with_guard"]
    c = st.columns(3)
    tile(c[0], "No guard: final AUC", f3(ng["final_auc_before_rollback"]),
         f"{ng['auc_after_rollback']:.3f} after rollback to {ng['rolled_back_to']}")
    tile(c[1], "Versions flagged as regressions", str(len(ng["flagged_versions"])))
    tile(c[2], "Guard: rounds rejected", str(len(wg["guard_rollbacks"])),
         f"final AUC {f3(wg['final_auc_before_rollback'])}")
    with st.expander("Registry versions (no-guard run)"):
        st.dataframe(pd.DataFrame(ng["versions"]), hide_index=True, use_container_width=True)
    with st.expander("Audit log"):
        st.json(ng["audit"])

    st.subheader("Model Passport")
    p = load("passport")
    theta_path = os.path.join(RESULTS, "model_current.npy")
    theta = np.load(theta_path) if os.path.exists(theta_path) else None
    a, b = st.columns([3, 2])
    a.json(p, expanded=False)
    tamper = b.selectbox("Simulate", ["genuine passport", "edit a metric", "approve without review",
                                      "swap model weights"])
    q, th = json.loads(json.dumps(p)), theta
    if tamper == "edit a metric":
        q["metrics"]["val_loss"] = q["metrics"]["val_loss"] * 0.5
    elif tamper == "approve without review":
        q["approval_status"] = "approved"
    elif tamper == "swap model weights" and theta is not None:
        th = theta + 1e-3
    v = verify_passport(q, th)
    b.write(("✅" if v["signature_valid"] else "❌") + " HMAC signature " + ("valid" if v["signature_valid"] else "INVALID"))
    b.write(("✅" if v["artifact_matches"] else "❌") + " Model weights " + ("match the passport hash" if v["artifact_matches"] else "do NOT match"))
    b.caption("HMAC is symmetric (prototype). Production would use asymmetric signatures held per institution.")


def page_deployment():
    st.title("Deployment: real processes, real transport")
    st.write("The experiments above simulate the network in one process. These runs check the same code "
             "with hospitals as **separate processes** that keep their rows to themselves.")
    d = load("distributed_run")
    st.subheader("HTTP hospital nodes (one container each with Docker)")
    if d:
        h = d["federated_holdout"]
        c = st.columns(4)
        tile(c[0], "Hospital nodes", str(len(d["nodes"])), ", ".join(v["name"] for v in d["nodes"].values()))
        tile(c[1], "Pooled test AUC (binned)", f"{h['auc_binned']:.3f}", f"F1 {h['f1']:.3f} at threshold {d['threshold']:.2f}")
        tile(c[2], "Sent over HTTP", f"{d['bytes_over_http'] / 1e6:.2f} MB", f"{d['rounds']} rounds, {d['aggregator']}")
        tile(c[3], "Patient rows sent", "none (by design)", "nodes expose only /info, /train, /evaluate, /ledger")
        st.caption("Run with `python experiments/run_distributed_local.py` or `docker compose up --build` "
                   "(hospitals on an internal network with no internet access).")
    else:
        st.info("No distributed run yet: `python experiments/run_distributed_local.py`.")
    f = load("flower_run")
    st.subheader("Flower + Opacus + PyTorch port")
    if f:
        st.caption(f["description"])
        rows = []
        for k, v in f["runs"].items():
            eps = v.get("final_epsilon") or {}
            cross = v.get("epsilon_cross_check_medfed") or {}
            rows.append({"run": k, "framework": v.get("framework"), "common-test AUC": v["common_test"]["auc"],
                         "max ε (Opacus)": max(eps.values()) if eps else None,
                         "max ε (medfed accountant)": max(cross.values()) if cross else None,
                         "seconds": v["seconds"]})
        st.dataframe(pd.DataFrame(rows).style.format(precision=3, na_rep="—"), hide_index=True,
                     use_container_width=True)
        st.caption("Two independent privacy accountants (Opacus and Google dp-accounting) agree closely on ε "
                   "for the same sampling rate, noise and steps.")
    else:
        st.info("No Flower run yet: see README, 'Flower / Opacus port'.")


PAGES = {"Overview": page_overview, "Training": page_training, "Privacy": page_privacy,
         "Security & Attack Lab": page_security, "Analytics / Consensus": page_analytics,
         "Governance": page_governance, "Deployment": page_deployment}

with st.sidebar:
    st.header("🩺 MedFederate")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.caption("Synthetic data · simulated hospitals · decision support only")
PAGES[choice]()
