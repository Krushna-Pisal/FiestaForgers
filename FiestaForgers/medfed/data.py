"""Synthetic, non-IID heart-disease data for simulated hospitals.

All data is SYNTHETIC. Hospitals differ in age mix, risk-factor prevalence and
(slightly) in the true risk function, which is what makes federated learning on
real hospital data hard (non-IID / concept shift).

Features are standardised with FIXED clinical reference constants (REF_MEAN /
REF_STD), not statistics computed from any hospital's data, so preprocessing
leaks nothing and is identical at every site.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = [
    "age", "sex", "sys_bp", "chol", "max_hr", "st_depression",
    "chest_pain", "high_glucose", "exercise_angina", "bmi", "smoker", "family_hist",
]
D = len(FEATURES)

# Fixed reference constants (documented clinical ballparks, not fit to data).
REF_MEAN = np.array([54, 0.55, 130, 215, 150, 1.0, 1.0, 0.2, 0.3, 27, 0.3, 0.25], dtype=float)
REF_STD = np.array([12, 0.5, 18, 45, 22, 1.0, 1.0, 0.4, 0.46, 4.5, 0.46, 0.43], dtype=float)

# "True" risk coefficients on standardised features.
BASE_COEF = np.array([0.9, 0.5, 0.5, 0.4, -0.7, 0.8, 0.6, 0.4, 0.8, 0.3, 0.4, 0.4])

AGE_BANDS = [("<45", 0, 45), ("45-60", 45, 60), (">60", 60, 200)]


@dataclass
class Profile:
    name: str
    age_mean: float
    age_sd: float
    risk: float          # prevalence of risk factors (0 = low, 1 = high)
    intercept: float     # baseline-risk shift
    n: int
    coef_jitter: float = 0.12  # concept shift between sites


PROFILES = [
    Profile("CityCare", 48, 14, 0.35, -0.55, 1800),        # urban, mixed ages
    Profile("RuralHealth", 63, 9, 0.60, -0.25, 900),       # older, smaller
    Profile("HeartFirst", 56, 11, 1.10, -0.20, 1200),      # cardiac specialty
    Profile("MediPlus", 54, 13, 0.55, -0.45, 1500),        # balanced general
]


def _sample_raw(rng: np.random.Generator, p: Profile, n: int, coef: np.ndarray):
    age = np.clip(rng.normal(p.age_mean, p.age_sd, n), 25, 90)
    sex = (rng.random(n) < 0.55).astype(float)
    r = p.risk
    bp = 110 + 0.4 * (age - 50) + r * 8 + rng.normal(0, 14, n)
    chol = 190 + 0.5 * (age - 50) + r * 25 + rng.normal(0, 35, n)
    hr = 205 - 0.8 * age - r * 5 + rng.normal(0, 14, n)
    st = np.maximum(0, rng.normal(0.7 + 0.5 * r, 0.9, n))
    pc = np.clip(np.round(rng.normal(0.8 + 0.6 * r, 1.0, n)), 0, 3)
    glu = (rng.random(n) < 0.10 + 0.15 * r).astype(float)
    ang = (rng.random(n) < 0.18 + 0.15 * r).astype(float)
    bmi = rng.normal(25.5 + 1.5 * r, 4, n)
    smk = (rng.random(n) < 0.18 + 0.15 * r).astype(float)
    fam = (rng.random(n) < 0.25).astype(float)
    raw = np.column_stack([age, sex, bp, chol, hr, st, pc, glu, ang, bmi, smk, fam])
    z = ((raw - REF_MEAN) / REF_STD) @ coef + p.intercept
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return raw, y


def standardise(raw: np.ndarray) -> np.ndarray:
    return (raw - REF_MEAN) / REF_STD


def _split(rng, raw, y, frac=(0.6, 0.2, 0.2)):
    n = len(y)
    idx = rng.permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return idx[:a], idx[a:b], idx[b:]


@dataclass
class Hospital:
    hid: int
    name: str
    profile: Profile
    raw_train: np.ndarray
    y_train: np.ndarray
    raw_val: np.ndarray
    y_val: np.ndarray
    raw_test: np.ndarray
    y_test: np.ndarray
    X_train: np.ndarray = field(init=False)
    X_val: np.ndarray = field(init=False)
    X_test: np.ndarray = field(init=False)

    def __post_init__(self):
        self.X_train = standardise(self.raw_train)
        self.X_val = standardise(self.raw_val)
        self.X_test = standardise(self.raw_test)

    @property
    def n(self) -> int:
        return len(self.y_train)

    @property
    def prevalence(self) -> float:
        return float(self.y_train.mean())


def make_network(n_hospitals: int = 4, seed: int = 0, n_scale: float = 1.0) -> list[Hospital]:
    """Build n_hospitals simulated institutions. For >4, profiles are cycled with
    fresh seeds/jitter so scalability experiments stay non-IID."""
    out = []
    for i in range(n_hospitals):
        base = PROFILES[i % len(PROFILES)]
        rng = np.random.default_rng(seed * 1000 + i)
        cycle = i // len(PROFILES)
        p = Profile(
            base.name if cycle == 0 else f"{base.name}-{cycle + 1}",
            base.age_mean + rng.normal(0, 1.5 * cycle),
            base.age_sd, base.risk, base.intercept,
            max(120, int(base.n * n_scale)), base.coef_jitter,
        )
        coef = BASE_COEF * (1 + rng.normal(0, p.coef_jitter, D))
        raw, y = _sample_raw(rng, p, p.n, coef)
        tr, va, te = _split(rng, raw, y)
        out.append(Hospital(i, p.name, p, raw[tr], y[tr], raw[va], y[va], raw[te], y[te]))
    return out


def make_common_test(seed: int = 0, n: int = 4000):
    """Balanced mixture population used only as a common reference test set."""
    rng = np.random.default_rng(10_000 + seed)
    parts = []
    for i, base in enumerate(PROFILES):
        coef = BASE_COEF * (1 + np.random.default_rng(seed * 1000 + i).normal(0, base.coef_jitter, D))
        raw, y = _sample_raw(rng, base, n // len(PROFILES), coef)
        parts.append((raw, y))
    raw = np.vstack([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    return raw, standardise(raw), y


def age_band(age: np.ndarray) -> np.ndarray:
    out = np.zeros(len(age), dtype=int)
    for k, (_, lo, hi) in enumerate(AGE_BANDS):
        out[(age >= lo) & (age < hi)] = k
    return out
