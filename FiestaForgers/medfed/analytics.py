"""Clinical analytics: federated holdout evaluation, threshold selection, drift
monitoring, subgroup fairness, federated feature importance and the
Clinical Consensus Report.

Design rule: hospitals share only AGGREGATES (confusion counts, score
histograms, noisy binned histograms, a vector of importances) - never rows.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn.metrics import roc_auc_score

from .data import AGE_BANDS, FEATURES, age_band

DISCLAIMER = ("Experimental risk estimates on SYNTHETIC data. Decision support only - "
              "not a diagnosis; requires qualified clinician review and clinical validation.")


# ---------------------------------------------------------------- metrics
def counts(p, y, thr):
    pred = p >= thr
    return {"tp": int((pred & (y == 1)).sum()), "fp": int((pred & (y == 0)).sum()),
            "tn": int((~pred & (y == 0)).sum()), "fn": int((~pred & (y == 1)).sum())}


def from_counts(c):
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"acc": (tp + tn) / n if n else 0.0, "precision": prec, "recall": rec, "sensitivity": rec,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, **c, "n": n}


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics_at(p, y, thr=0.5):
    m = from_counts(counts(p, y, thr))
    m["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")
    m["ece"] = ece(p, y)
    m["threshold"] = float(thr)
    return m


# ------------------------------------------------ federated threshold + eval
BINS = 100


def score_hist(p, y):
    e = np.linspace(0, 1, BINS + 1)
    return np.histogram(p[y == 1], e)[0], np.histogram(p[y == 0], e)[0]


def youden_threshold(pos, neg, target_sensitivity: float | None = None) -> float:
    """Pick the threshold from POOLED score histograms (aggregate-only)."""
    P, N = pos.sum(), neg.sum()
    tpr = np.append(np.cumsum(pos[::-1])[::-1] / max(P, 1), 0.0)   # TPR at edge k
    fpr = np.append(np.cumsum(neg[::-1])[::-1] / max(N, 1), 0.0)
    edges = np.linspace(0, 1, BINS + 1)
    if target_sensitivity is not None:
        ok = np.where(tpr >= target_sensitivity)[0]
        return float(edges[ok.max()]) if len(ok) else 0.0
    j = tpr - fpr
    return float(edges[min(int(np.argmax(j[:-1])), BINS)])


def federated_threshold(hospitals, model, theta, target_sensitivity=None) -> float:
    pos = np.zeros(BINS); neg = np.zeros(BINS)
    for h in hospitals:                         # each hospital shares only 2 histograms
        a, b = score_hist(model.predict_proba(theta, h.X_val), h.y_val)
        pos += a; neg += b
    return youden_threshold(pos, neg, target_sensitivity)


def federated_holdout(hospitals, model, theta, thr) -> dict:
    """Pooled confusion matrix from per-hospital counts on PRIVATE holdouts."""
    tot = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    per = {}
    pos = np.zeros(BINS); neg = np.zeros(BINS)
    for h in hospitals:
        p = model.predict_proba(theta, h.X_test)
        c = counts(p, h.y_test, thr)
        per[h.hid] = metrics_at(p, h.y_test, thr)
        for k in tot:
            tot[k] += c[k]
        a, b = score_hist(p, h.y_test); pos += a; neg += b
    pooled = from_counts(tot)
    # pooled AUC from pooled histograms (binned approximation)
    P, N = pos.sum(), neg.sum()
    cum_neg_below = np.cumsum(neg) - neg
    pooled["auc_binned"] = float(((pos * (cum_neg_below + 0.5 * neg)).sum()) / max(P * N, 1))
    return {"pooled": pooled, "per_hospital": per, "threshold": thr}


# -------------------------------------------------------------- drift
DRIFT_FEATURES = {"age": (25, 90), "sys_bp": (80, 200), "chol": (100, 350)}


def shared_hist(values, lo, hi, bins=12, eps=1.0, min_cell=10, rng=None):
    """What a hospital would release: Laplace-noised, small-cell-suppressed counts."""
    rng = rng or np.random.default_rng(0)
    c = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))[0].astype(float)
    c = c + rng.laplace(0, 1.0 / eps, c.shape)          # sensitivity 1 under add/remove
    c = np.maximum(c, 0)
    c[c < min_cell] = 0
    return c


def drift_report(hospitals, eps=1.0, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for fname, (lo, hi) in DRIFT_FEATURES.items():
        j = FEATURES.index(fname)
        hs = {h.hid: shared_hist(h.raw_train[:, j], lo, hi, eps=eps, rng=rng) for h in hospitals}
        ref = sum(hs.values()) + 1e-6
        centers = np.linspace(lo, hi, 13)[:-1] + (hi - lo) / 24
        for h in hospitals:
            p = (hs[h.hid] + 1e-3) / (hs[h.hid] + 1e-3).sum()
            q = ref / ref.sum()
            psi = float(((p - q) * np.log(p / q)).sum())
            js = float(jensenshannon(p, q) ** 2)
            w = float(wasserstein_distance(centers, centers, p, q))
            out.setdefault(h.name, {})[fname] = {"psi": psi, "js": js, "wasserstein": w}
    for h in hospitals:
        out.setdefault(h.name, {})["prevalence"] = float(h.prevalence)
    return out


def drift_level(psi: float) -> str:
    return "stable" if psi < 0.1 else "moderate" if psi < 0.25 else "significant"


# --------------------------------------------------------- subgroups / fairness
def subgroup_metrics(hospitals, pred_fn, thr, min_n=30, min_pos=15) -> dict:
    """Pooled per-age-band metrics from per-hospital counts. Small cohorts suppressed."""
    agg = {b[0]: {"tp": 0, "fp": 0, "tn": 0, "fn": 0} for b in AGE_BANDS}
    for h in hospitals:
        p = pred_fn(h)
        band = age_band(h.raw_test[:, 0])
        for k, (name, _, _) in enumerate(AGE_BANDS):
            m = band == k
            if m.any():
                c = counts(p[m], h.y_test[m], thr)
                for kk in c:
                    agg[name][kk] += c[kk]
    out = {}
    for name, c in agg.items():
        n, pos = sum(c.values()), c["tp"] + c["fn"]
        out[name] = ({"suppressed": True, "n": n} if n < min_n or pos < min_pos
                     else {**from_counts(c), "fnr": 1 - from_counts(c)["recall"], "suppressed": False})
    return out


# --------------------------------------------------- federated importance
def federated_importance(hospitals, model, theta, seed=0, repeats=3) -> dict:
    """Each hospital shares ONLY a vector of per-feature AUC drops (permutation
    importance on its local validation set); the server takes the n-weighted mean."""
    rng = np.random.default_rng(seed)
    tot = np.zeros(len(FEATURES)); wsum = 0
    for h in hospitals:
        X, y = h.X_val, h.y_val
        base = roc_auc_score(y, model.predict_proba(theta, X))
        imp = np.zeros(len(FEATURES))
        for j in range(len(FEATURES)):
            d = 0.0
            for _ in range(repeats):
                Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                d += base - roc_auc_score(y, model.predict_proba(theta, Xp))
            imp[j] = d / repeats
        tot += len(y) * imp; wsum += len(y)
    return dict(zip(FEATURES, (tot / wsum).tolist()))


# -------------------------------------------------- Clinical Consensus Report
def consensus_report(hospitals, model, theta_fed, theta_local: dict, thr_fed: float,
                     reg_recall=0.03, reg_f1=0.02, subgroup_gap=0.05) -> dict:
    rows, regress, improved = [], [], 0
    for h in hospitals:
        tl = theta_local[h.hid]
        thr_l = youden_threshold(*score_hist(model.predict_proba(tl, h.X_val), h.y_val))
        ml = metrics_at(model.predict_proba(tl, h.X_test), h.y_test, thr_l)
        mf = metrics_at(model.predict_proba(theta_fed, h.X_test), h.y_test, thr_fed)
        d = {k: mf[k] - ml[k] for k in ("f1", "recall", "auc", "specificity")}
        is_reg = d["recall"] < -reg_recall or d["f1"] < -reg_f1
        if d["auc"] > 0 and not is_reg:
            improved += 1
        if is_reg:
            regress.append(h.name)
        rows.append({"hospital": h.name, "local": ml, "federated": mf, "delta": d, "regression": is_reg})
    sg_fed = subgroup_metrics(hospitals, lambda h: model.predict_proba(theta_fed, h.X_test), thr_fed)
    sg_loc = {}
    for h_ in hospitals:  # local-only subgroup baseline, each model on its own test rows
        pass
    sg_loc = subgroup_metrics(hospitals, lambda h: model.predict_proba(theta_local[h.hid], h.X_test),
                              0.5)
    disadvantaged = [b for b, v in sg_fed.items()
                     if not v["suppressed"] and not sg_loc[b]["suppressed"]
                     and v["recall"] < sg_loc[b]["recall"] - subgroup_gap]
    n = len(hospitals)
    if len(regress) >= n / 2:
        verdict = "not_recommended"
    elif regress or disadvantaged or improved < n / 2:
        verdict = "needs_review"
    else:
        verdict = "suitable_for_further_evaluation"
    return {"verdict": verdict, "improved_hospitals": improved, "n_hospitals": n,
            "regressions": regress, "disadvantaged_groups": disadvantaged, "per_hospital": rows,
            "subgroups_federated": sg_fed, "subgroups_local_only": sg_loc,
            "answers": {"improves_across_most_hospitals": improved >= n / 2,
                        "any_hospital_regresses": bool(regress),
                        "any_population_disadvantaged": bool(disadvantaged),
                        "suitable_for_further_evaluation": verdict == "suitable_for_further_evaluation"},
            "disclaimer": DISCLAIMER}


# ------------------------------------------------------------- calibration
CAL_BINS = 10


def reliability_counts(p, y, bins: int = CAL_BINS) -> dict:
    """What a hospital shares for calibration: per probability bin, the count,
    the sum of predicted risk and the number of positives. No rows."""
    idx = np.clip((np.asarray(p) * bins).astype(int), 0, bins - 1)
    return {"n": np.bincount(idx, minlength=bins).astype(float),
            "sum_p": np.bincount(idx, weights=p, minlength=bins),
            "sum_y": np.bincount(idx, weights=y, minlength=bins)}


def federated_calibration(hospitals, prob_fn, bins: int = CAL_BINS) -> dict:
    """Pooled reliability diagram + ECE from per-hospital bin sums.
    prob_fn(h) -> predicted risk on that hospital's private test set."""
    tot = {"n": np.zeros(bins), "sum_p": np.zeros(bins), "sum_y": np.zeros(bins)}
    per = {}
    for h in hospitals:
        c = reliability_counts(prob_fn(h), h.y_test, bins)
        for k in tot:
            tot[k] += c[k]
        m = c["n"] > 0
        per[h.name] = float((c["n"][m] / c["n"].sum() * np.abs(c["sum_p"][m] / c["n"][m]
                                                                 - c["sum_y"][m] / c["n"][m])).sum())
    m = tot["n"] > 0
    mean_p = np.where(m, tot["sum_p"] / np.maximum(tot["n"], 1), np.nan)
    frac_pos = np.where(m, tot["sum_y"] / np.maximum(tot["n"], 1), np.nan)
    ece_val = float((tot["n"][m] / tot["n"].sum() * np.abs(mean_p[m] - frac_pos[m])).sum())
    return {"bins": bins, "n": tot["n"].tolist(), "mean_predicted": mean_p.tolist(),
            "observed_rate": frac_pos.tolist(), "ece": ece_val, "ece_per_hospital": per}
