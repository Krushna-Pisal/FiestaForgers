/* MedFederate in-browser simulator: a JavaScript port of the medfed Python
 * library (data, model, DP-SGD + RDP accountant, aggregators, trust engine
 * v1/v2, attacks, validation guard, secure-aggregation masking).
 * Same model and algorithms; a different random-number generator, so numbers
 * differ slightly from the Python results. Works in the browser (window.MedSim)
 * and in Node (module.exports) for tests. All data is SYNTHETIC. */
(function (root) {
  "use strict";

  // ------------------------------------------------------------------ RNG
  function RNG(seed) {
    let a = (seed >>> 0) || 1, spare = null;
    const u = () => {                       // mulberry32
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const normal = (m = 0, s = 1) => {
      if (spare !== null) { const z = spare; spare = null; return m + s * z; }
      let x, y, r;
      do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0);
      const f = Math.sqrt(-2 * Math.log(r) / r);
      spare = y * f;
      return m + s * x * f;
    };
    return { u, normal, int: n => Math.floor(u() * n) };
  }
  const seedOf = (...xs) => xs.reduce((h, x) => (Math.imul(h ^ (x >>> 0), 2654435761) >>> 0) + 1, 2166136261);

  // ----------------------------------------------------------------- data
  const FEATURES = ["age", "sex", "sys_bp", "chol", "max_hr", "st_depression", "chest_pain",
    "high_glucose", "exercise_angina", "bmi", "smoker", "family_hist"];
  const D = FEATURES.length, H = 32, P = D * H + H + H + 1;
  const REF_MEAN = [54, 0.55, 130, 215, 150, 1.0, 1.0, 0.2, 0.3, 27, 0.3, 0.25];
  const REF_STD = [12, 0.5, 18, 45, 22, 1.0, 1.0, 0.4, 0.46, 4.5, 0.46, 0.43];
  const BASE_COEF = [0.9, 0.5, 0.5, 0.4, -0.7, 0.8, 0.6, 0.4, 0.8, 0.3, 0.4, 0.4];
  const PROFILES = [
    { name: "CityCare", age: 48, sd: 14, risk: 0.35, icpt: -0.55, n: 1800 },
    { name: "RuralHealth", age: 63, sd: 9, risk: 0.60, icpt: -0.25, n: 900 },
    { name: "HeartFirst", age: 56, sd: 11, risk: 1.10, icpt: -0.20, n: 1200 },
    { name: "MediPlus", age: 54, sd: 13, risk: 0.55, icpt: -0.45, n: 1500 },
  ];
  const clip = (x, a, b) => Math.min(b, Math.max(a, x));

  function sampleRows(rng, p, n, coef) {
    const X = new Float64Array(n * D), y = new Float64Array(n), age = new Float64Array(n), r = p.risk;
    for (let i = 0; i < n; i++) {
      const a = clip(rng.normal(p.age, p.sd), 25, 90);
      const raw = [a, rng.u() < 0.55 ? 1 : 0, 110 + 0.4 * (a - 50) + r * 8 + rng.normal(0, 14),
        190 + 0.5 * (a - 50) + r * 25 + rng.normal(0, 35), 205 - 0.8 * a - r * 5 + rng.normal(0, 14),
        Math.max(0, rng.normal(0.7 + 0.5 * r, 0.9)), clip(Math.round(rng.normal(0.8 + 0.6 * r, 1)), 0, 3),
        rng.u() < 0.10 + 0.15 * r ? 1 : 0, rng.u() < 0.18 + 0.15 * r ? 1 : 0, rng.normal(25.5 + 1.5 * r, 4),
        rng.u() < 0.18 + 0.15 * r ? 1 : 0, rng.u() < 0.25 ? 1 : 0];
      let z = p.icpt;
      for (let j = 0; j < D; j++) { X[i * D + j] = (raw[j] - REF_MEAN[j]) / REF_STD[j]; z += X[i * D + j] * coef[j]; }
      y[i] = rng.u() < 1 / (1 + Math.exp(-z)) ? 1 : 0;
      age[i] = a;
    }
    return { X, y, age };
  }

  function subset(s, idx) {
    const X = new Float64Array(idx.length * D), y = new Float64Array(idx.length), age = new Float64Array(idx.length);
    idx.forEach((k, i) => { X.set(s.X.subarray(k * D, k * D + D), i * D); y[i] = s.y[k]; age[i] = s.age[k]; });
    return { X, y, age, n: idx.length };
  }

  function makeNetwork(k = 4, seed = 0, nScale = 0.6) {
    const out = [];
    for (let i = 0; i < k; i++) {
      const base = PROFILES[i % 4], cyc = Math.floor(i / 4), rng = RNG(seedOf(seed, i, 11));
      const p = { ...base, name: cyc ? `${base.name}-${cyc + 1}` : base.name, age: base.age + rng.normal(0, 1.5 * cyc),
        n: Math.max(120, Math.round(base.n * nScale)) };
      const coef = BASE_COEF.map(c => c * (1 + rng.normal(0, 0.12)));
      const all = sampleRows(rng, p, p.n, coef);
      const idx = [...Array(p.n).keys()];
      for (let j = idx.length - 1; j > 0; j--) { const t = rng.int(j + 1); [idx[j], idx[t]] = [idx[t], idx[j]]; }
      const a = Math.floor(0.6 * p.n), b = Math.floor(0.8 * p.n);
      const tr = subset(all, idx.slice(0, a));
      out.push({ hid: i, name: p.name, profile: p, train: tr, val: subset(all, idx.slice(a, b)),
        test: subset(all, idx.slice(b)), n: tr.n, prevalence: tr.y.reduce((s, v) => s + v, 0) / tr.n });
    }
    return out;
  }

  function makeCommonTest(seed = 0, n = 2000) {
    const parts = PROFILES.map((p, i) => {
      const rng = RNG(seedOf(seed, i, 11));
      const coef = BASE_COEF.map(c => c * (1 + rng.normal(0, 0.12)));
      return sampleRows(RNG(seedOf(seed, i, 99)), p, n / 4, coef);
    });
    const m = parts.reduce((s, p) => s + p.y.length, 0), X = new Float64Array(m * D), y = new Float64Array(m);
    let o = 0;
    parts.forEach(p => { X.set(p.X, o * D); y.set(p.y, o); o += p.y.length; });
    return { X, y, n: m };
  }

  // ---------------------------------------------------------------- model
  // theta layout = medfed.model.MLP: W1 (D x H, row-major), b1 (H), W2 (H), b2
  const oB1 = D * H, oW2 = D * H + H, oB2 = P - 1;
  function initTheta(seed) {
    const r = RNG(seedOf(seed, 7)), th = new Float64Array(P);
    for (let i = 0; i < D * H; i++) th[i] = r.normal(0, 1 / Math.sqrt(D));
    for (let k = 0; k < H; k++) th[oW2 + k] = r.normal(0, 1 / Math.sqrt(H));
    return th;
  }
  const act = new Float64Array(H);
  function logit(th, X, i) {
    let z = th[oB2];
    for (let k = 0; k < H; k++) {
      let s = th[oB1 + k];
      for (let j = 0; j < D; j++) s += X[i * D + j] * th[j * H + k];
      act[k] = Math.tanh(s);
      z += act[k] * th[oW2 + k];
    }
    return z;
  }
  const sigm = z => 1 / (1 + Math.exp(-clip(z, -30, 30)));
  function predict(th, data) {
    const p = new Float64Array(data.y.length);
    for (let i = 0; i < p.length; i++) p[i] = sigm(logit(th, data.X, i));
    return p;
  }
  function meanLoss(th, data) {
    let s = 0;
    for (let i = 0; i < data.y.length; i++) {
      const p = clip(sigm(logit(th, data.X, i)), 1e-7, 1 - 1e-7);
      s -= data.y[i] ? Math.log(p) : Math.log(1 - p);
    }
    return s / data.y.length;
  }
  // gradient of BCE for ONE example into g (overwrites)
  function exampleGrad(th, X, i, y, g) {
    const dl = sigm(logit(th, X, i)) - y;
    for (let k = 0; k < H; k++) {
      const da = dl * th[oW2 + k] * (1 - act[k] * act[k]);
      for (let j = 0; j < D; j++) g[j * H + k] = X[i * D + j] * da;
      g[oB1 + k] = da;
      g[oW2 + k] = dl * act[k];
    }
    g[oB2] = dl;
  }

  // ------------------------------------------------------------- training
  function localTrain(th0, hosp, cfg, dp, rng, labelFlip) {
    const { X } = hosp.train, n = hosp.n, y = labelFlip ? hosp.train.y.map(v => 1 - v) : hosp.train.y;
    const q = Math.min(1, cfg.batch / n), steps = cfg.epochs * Math.max(1, Math.round(1 / q));
    const th = Float64Array.from(th0), g = new Float64Array(P), sum = new Float64Array(P);
    const idx = [...Array(n).keys()];
    for (let s = 0; s < steps; s++) {
      sum.fill(0);
      let denom;
      if (dp) {
        for (let i = 0; i < n; i++) {
          if (rng.u() >= q) continue;                       // Poisson sampling
          exampleGrad(th, X, i, y[i], g);
          let nrm = 0;
          for (let t = 0; t < P; t++) nrm += g[t] * g[t];
          const f = Math.min(1, dp.clip / Math.max(Math.sqrt(nrm), 1e-12)); // per-example clipping
          for (let t = 0; t < P; t++) sum[t] += f * g[t];
        }
        for (let t = 0; t < P; t++) sum[t] += rng.normal(0, dp.sigma * dp.clip);
        denom = q * n;
      } else {
        const b = Math.min(cfg.batch, n);
        for (let j = 0; j < b; j++) {                       // batch without replacement
          const t = j + rng.int(n - j); [idx[j], idx[t]] = [idx[t], idx[j]];
          exampleGrad(th, X, idx[j], y[idx[j]], g);
          for (let k = 0; k < P; k++) sum[k] += g[k];
        }
        denom = b;
      }
      for (let k = 0; k < P; k++) th[k] -= cfg.lr * (sum[k] / denom + (cfg.mu ? cfg.mu * (th[k] - th0[k]) : 0));
    }
    return { th, steps, q };
  }

  // ---------------------------------------------------------- aggregation
  const norm = v => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
  function aggregate(name, U, w) {
    const k = U.length, out = new Float64Array(P);
    if (name === "median" || name === "trimmed_mean") {
      const t = name === "median" ? -1 : (k >= 3 ? Math.max(1, Math.ceil(0.2 * k)) : 0), col = new Float64Array(k);
      for (let j = 0; j < P; j++) {
        for (let i = 0; i < k; i++) col[i] = U[i][j];
        if (t < 0) { out[j] = median(col); continue; }
        col.sort(); let s = 0;
        for (let i = t; i < k - t; i++) s += col[i];
        out[j] = s / (k - 2 * t);
      }
      return out;
    }
    let V = U;
    if (name === "clip_fedavg" || name === "trust") {
      const ns = U.map(norm), cap = median(ns);
      V = U.map((u, i) => u.map(x => x * Math.min(1, cap / Math.max(ns[i], 1e-12))));
    }
    const ws = w.reduce((a, b) => a + b, 0);
    if (ws <= 0) return out;
    V.forEach((u, i) => { for (let j = 0; j < P; j++) out[j] += (w[i] / ws) * u[j]; });
    return out;
  }

  // ---------------------------------------------------------- trust engine
  const ACTIONS = ["accept", "downweight", "flag", "quarantine"];
  class TrustEngine {
    constructor(version = "v2") {
      this.version = version; this.w = [0.2, 0.35, 0.3, 0.15]; this.ema = 0.5; this.thr = [0.65, 0.5, 0.35];
      this.aw = [1, 0.5, 0.1, 0]; this.normWidth = version === "v1" ? 0.9 : 0.6;
      this.score = {}; this.part = {}; this.history = [];
    }
    signals(U) {
      const k = U.length, ns = U.map(norm), fin = U.map(u => u.every(Number.isFinite));
      const med = Math.max(median(ns.filter((_, i) => fin[i])) || 1, 1e-9);
      let C = ns.map((n, i) => (fin[i] && n <= 10 * med) ? 1 : 0);
      const cos = U.map((u, i) => {
        const others = U.filter((_, j) => j !== i), ref = new Float64Array(P);
        if (others.length >= 2) for (let j = 0; j < P; j++) ref[j] = median(others.map(o => o[j]));
        else for (let j = 0; j < P; j++) ref[j] = others.reduce((s, o) => s + o[j], 0) / others.length;
        const d = ns[i] * norm(ref);
        if (!(d > 1e-12)) return fin[i] ? 0 : -1;
        let dot = 0; for (let j = 0; j < P; j++) dot += u[j] * ref[j];
        return Number.isFinite(dot) ? dot / d : -1;
      });
      let V;
      if (this.version === "v1" || k < 3) V = cos.map(c => clip(c, 0, 1));
      else {
        const m = median(cos), spread = Math.max(1.4826 * median(cos.map(c => Math.abs(c - m))), 0.15);
        V = cos.map(c => clip(1 + Math.min((c - m) / spread, 0) / 3, 0, 1));
        // duplicate check: near-identical updates from distinct clients (sybils)
        C = C.map((c, i) => U.some((v, j) => j !== i && ns[i] > 1e-12 && ns[j] > 1e-12 &&
          U[i].reduce((s, x, t) => s + x * v[t], 0) / (ns[i] * ns[j]) > 0.99) ? 0 : c);
      }
      const Pn = ns.map(n => Math.exp(-(Math.log(Math.max(n, 1e-12) / med) ** 2) / (2 * this.normWidth ** 2)));
      return { C, V, P: Pn, cos };
    }
    combine(s) {
      if (this.version === "v1") return s.reduce((a, x, i) => a + this.w[i] * x, 0);
      return Math.exp(s.reduce((a, x, i) => a + this.w[i] * Math.log(Math.max(x, 0.02)), 0));
    }
    step(rnd, ids, U, allIds) {
      const { C, V, P: Pn } = this.signals(U), out = {};
      allIds.forEach(h => { this.part[h] = 0.7 * (this.part[h] ?? 1) + 0.3 * (ids.includes(h) ? 1 : 0); });
      ids.forEach((h, j) => {
        const R = this.part[h], raw = this.combine([C[j], V[j], Pn[j], R]);
        const s = this.ema * (this.score[h] ?? 0.8) + (1 - this.ema) * raw;
        this.score[h] = s;
        const a = s >= this.thr[0] ? 0 : s >= this.thr[1] ? 1 : s >= this.thr[2] ? 2 : 3;
        out[h] = { score: s, raw, C: C[j], V: V[j], P: Pn[j], R, action: ACTIONS[a], weight: this.aw[a] };
      });
      this.history.push(out);
      return out;
    }
  }

  // ------------------------------------------------- RDP privacy accountant
  // Poisson-subsampled Gaussian, integer orders (Mironov et al. 2019). Integer
  // orders only, so epsilon is a valid upper bound, slightly above dp-accounting's.
  const ORDERS = [...Array(255).keys()].map(i => i + 2);
  const lse = (a, b) => (a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log1p(Math.exp(-Math.abs(a - b))));
  const lgam = x => {                                     // Lanczos log-gamma
    const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
    let y = x, t = x + 5.5; t -= (x + 0.5) * Math.log(t);
    let s = 1.000000000190015; for (const v of c) s += v / ++y;
    return -t + Math.log(2.5066282746310005 * s / x);
  };
  const logBinom = (n, k) => lgam(n + 1) - lgam(k + 1) - lgam(n - k + 1);
  function rdpStep(q, sigma, a) {
    if (q >= 1) return a / (2 * sigma * sigma);
    let la = -Infinity;
    for (let i = 0; i <= a; i++)
      la = lse(la, logBinom(a, i) + i * Math.log(q) + (a - i) * Math.log1p(-q) + (i * i - i) / (2 * sigma * sigma));
    return la / (a - 1);
  }
  function epsilon(entries, delta = 1e-5) {         // entries: [[q, sigma, steps], ...]
    if (!entries.length) return 0;
    let best = Infinity;
    for (const a of ORDERS) {
      const r = entries.reduce((s, [q, sg, n]) => s + n * rdpStep(q, sg, a), 0);
      const e = r + Math.log1p(-1 / a) - (Math.log(delta) + Math.log(a)) / (a - 1);
      if (e < best) best = e;
    }
    return Math.max(0, best);
  }
  class Ledger {
    constructor(limit = null, delta = 1e-5) { this.limit = limit; this.delta = delta; this.entries = {}; this.cache = {}; }
    eps(h) { return this.cache[h] ?? (this.cache[h] = epsilon(this.entries[h] || [], this.delta)); }
    projected(h, q, s, n) { return epsilon([...(this.entries[h] || []), [q, s, n]], this.delta); }
    wouldExceed(h, q, s, n) { return this.limit != null && this.projected(h, q, s, n) > this.limit; }
    record(h, q, s, n) {
      const l = (this.entries[h] ||= []), last = l[l.length - 1];
      if (last && last[0] === q && last[1] === s) last[2] += n; else l.push([q, s, n]);
      delete this.cache[h];
    }
  }

  // --------------------------------------------------- secure aggregation
  // Pairwise masks mod 2^32 on fixed-point values (SIMULATION, as in medfed).
  function maskedViews(U, w, seed) {
    const k = U.length, ws = w.reduce((a, b) => a + b, 0), M = 4294967296, S = 65536;
    const views = U.map((u, i) => Array.from(u, x => ((Math.round(x * (w[i] / ws) * S) % M) + M) % M));
    for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) {
      const r = RNG(seedOf(seed, i, j));
      for (let t = 0; t < P; t++) {
        const m = Math.floor(r.u() * M);
        views[i][t] = (views[i][t] + m) % M;
        views[j][t] = (views[j][t] + M - m) % M;
      }
    }
    const agg = new Float64Array(P);
    for (let t = 0; t < P; t++) {
      let s = 0; for (let i = 0; i < k; i++) s = (s + views[i][t]) % M;
      agg[t] = (s >= M / 2 ? s - M : s) / S;
    }
    return { agg, views };
  }

  // ----------------------------------------------------------- metrics
  function auc(p, y) {
    const o = [...p.keys()].sort((a, b) => p[a] - p[b]);
    let rank = 0, pos = 0, sumR = 0;
    for (let i = 0; i < o.length;) {
      let j = i; while (j < o.length && p[o[j]] === p[o[i]]) j++;
      const r = (i + j + 1) / 2;
      for (let t = i; t < j; t++) if (y[o[t]]) { sumR += r; pos++; }
      i = j; rank = j;
    }
    const neg = o.length - pos;
    return pos && neg ? (sumR - pos * (pos + 1) / 2) / (pos * neg) : NaN;
  }
  function metrics(p, y, thr = 0.5) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < y.length; i++) { const h = p[i] >= thr; if (h && y[i]) tp++; else if (h) fp++; else if (y[i]) fn++; else tn++; }
    const prec = tp + fp ? tp / (tp + fp) : 0, rec = tp + fn ? tp / (tp + fn) : 0;
    return { auc: auc(p, y), f1: prec + rec ? 2 * prec * rec / (prec + rec) : 0, recall: rec,
      specificity: tn + fp ? tn / (tn + fp) : 0, acc: (tp + tn) / y.length };
  }

  // ----------------------------------------------------------- federation
  const ATTACKS = ["none", "poison", "noise", "labelflip", "freerider", "sybil", "dropout"];
  const DEFENSES = ["fedavg", "median", "trimmed_mean", "clip_fedavg", "trust", "trust_v1", "guard", "secure_agg"];

  class Federation {
    /* opts: {seed, attack, attacker, scale, nSybil, defense, dp:{sigma,clip}|null, epsLimit, epochs, lr, batch} */
    constructor(opts = {}) {
      this.o = { seed: 0, attack: "none", attacker: 3, scale: 5, nSybil: 2, defense: "fedavg", dp: null,
        epsLimit: null, epochs: 3, lr: 0.2, batch: 64, nScale: 0.6, mu: 0, include: null, ...opts };
      this.hospitals = makeNetwork(4, this.o.seed, this.o.nScale);
      this.test = makeCommonTest(this.o.seed);
      this.theta = initTheta(this.o.seed);
      this.ledger = new Ledger(this.o.epsLimit);
      const d = this.o.defense;
      this.trust = d.startsWith("trust") ? new TrustEngine(d === "trust_v1" ? "v1" : "v2") : null;
      this.round = 0; this.history = []; this.events = []; this.bytes = 0;
      this.lastLoss = this.valLoss(this.theta);
      this.history.push({ round: 0, auc: metrics(predict(this.theta, this.test), this.test.y).auc, val_loss: this.lastLoss });
    }
    valLoss(th) {
      let s = 0, n = 0;
      for (const h of this.hospitals) { s += meanLoss(th, h.val) * h.val.y.length; n += h.val.y.length; }
      return s / n;
    }
    step() {
      const o = this.o, r = ++this.round, rng = RNG(seedOf(o.seed, r, 5));
      const cfg = { epochs: o.epochs, lr: o.lr, batch: o.batch, mu: o.mu || 0 }, ev = [];
      const active = [];
      for (const h of this.hospitals) {
        if (o.include && !o.include.includes(h.hid)) continue;
        if (o.attack === "dropout" && h.hid === o.attacker && rng.u() < 0.5) { ev.push({ hid: h.hid, event: "dropped out" }); continue; }
        if (o.dp) {
          const q = Math.min(1, o.batch / h.n), steps = o.epochs * Math.max(1, Math.round(1 / q));
          if (this.ledger.wouldExceed(h.hid, q, o.dp.sigma, steps)) { ev.push({ hid: h.hid, event: "budget exhausted" }); continue; }
        }
        active.push(h);
      }
      const rec = { round: r, events: ev, participants: [], evil: [], actions: {}, signals: {}, accepted: true };
      if (active.length < 2) {
        ev.push({ event: "quorum lost" }); rec.skipped = true;
        rec.auc = this.history[this.history.length - 1].auc; rec.val_loss = this.lastLoss;
        rec.eps = Object.fromEntries(this.hospitals.map(h => [h.hid, this.ledger.eps(h.hid)]));
        this.events.push(...ev.map(e => ({ round: r, ...e }))); this.history.push(rec); return rec;
      }
      const ids = [], U = [], wn = [], evil = [];
      for (const h of active) {
        const bad = o.attack !== "none" && o.attack !== "dropout" && o.attack !== "sybil" && h.hid === o.attacker;
        const res = localTrain(this.theta, h, cfg, o.dp, rng, bad && o.attack === "labelflip");
        let u = res.th.map((x, i) => x - this.theta[i]);
        if (bad && o.attack === "poison") u = u.map(x => -o.scale * x);
        if (bad && o.attack === "noise") { const s = o.scale * norm(u) / Math.sqrt(P); u = u.map(() => rng.normal(0, s)); }
        if (bad && o.attack === "freerider") u = u.map(() => rng.normal(0, 1e-4));
        if (o.dp && !(bad && o.attack === "freerider")) this.ledger.record(h.hid, res.q, o.dp.sigma, res.steps);
        ids.push(h.hid); U.push(u); wn.push(h.n); evil.push(bad);
      }
      if (o.attack === "sybil") {
        const hon = U.filter((_, i) => !evil[i]), dir = new Float64Array(P);
        hon.forEach(u => u.forEach((x, j) => { dir[j] += -3 * x / hon.length; }));
        for (let s = 0; s < o.nSybil; s++) { ids.push(1000 + s); U.push(Float64Array.from(dir)); wn.push(Math.round(wn.reduce((a, b) => a + b) / wn.length)); evil.push(true); }
      }
      this.bytes += U.length * P * 8;
      let agg, d = o.defense, w = wn.slice();
      if (d === "secure_agg") {
        const sa = maskedViews(U, wn, seedOf(o.seed, r, 131)); agg = sa.agg;
        rec.serverView = sa.views[0].slice(0, 6); rec.plainUpdate = Array.from(U[0].slice(0, 6));
        this.bytes += U.length * (U.length - 1) * 32;
      } else {
        if (this.trust) {
          const tr = this.trust.step(r, ids, U, [0, 1, 2, 3, ...ids.filter(i => i >= 1000)]);
          w = ids.map((i, j) => tr[i].weight * wn[j]);
          if (w.reduce((a, b) => a + b) <= 0) w = wn.slice();
          ids.forEach(i => { rec.actions[i] = tr[i].action; rec.signals[i] = tr[i]; });
        }
        agg = aggregate(d === "guard" ? "fedavg" : d === "trust_v1" ? "trust" : d, U, w);
      }
      const cand = this.theta.map((x, i) => x + agg[i]);
      if (d === "guard") {
        const cl = this.valLoss(cand);
        if (!Number.isFinite(cl) || cl > this.lastLoss * 1.1) { rec.accepted = false; ev.push({ event: "guard rejected round" }); }
      }
      if (rec.accepted) { this.theta = cand; this.lastLoss = this.valLoss(cand); }
      rec.participants = ids; rec.evil = ids.filter((_, i) => evil[i]); rec.val_loss = this.lastLoss;
      rec.norms = Object.fromEntries(ids.map((id, i) => [id, norm(U[i])]));
      rec.auc = metrics(predict(this.theta, this.test), this.test.y).auc;
      rec.eps = Object.fromEntries(this.hospitals.map(h => [h.hid, this.ledger.eps(h.hid)]));
      this.events.push(...ev.map(e => ({ round: r, ...e })));
      this.history.push(rec);
      return rec;
    }
    final() { return metrics(predict(this.theta, this.test), this.test.y); }
  }

  root.MedSim = { RNG, makeNetwork, makeCommonTest, initTheta, predict, localTrain, aggregate, TrustEngine,
    epsilon, rdpStep, Ledger, maskedViews, metrics, auc, Federation, ATTACKS, DEFENSES, FEATURES, P, PROFILES };
  if (typeof module !== "undefined" && module.exports) module.exports = root.MedSim;
})(typeof globalThis !== "undefined" ? globalThis : this);
