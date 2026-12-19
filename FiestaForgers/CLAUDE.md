# MedFederate — project context for Claude Code

Hackathon: TechFiesta, problem statement **HC-07 Privacy-Preserving Federated Healthcare Intelligence Network**.
Owner: Krsna (PICT). Repo: github.com/Krushna-Pisal/FiestaForgers. Goal: end-to-end working prototype,
measurable results, honest limitations, 5-7 min demo. Priority = working experiments over UI polish.

## Positioning ("Trust Before Intelligence")
Four USPs to implement and demo:
1. **Privacy Budget Intelligence** - per-hospital epsilon ledger (`medfed/privacy.py::PrivacyLedger`), warnings, budget-exhaustion blocks, persists across runs.
2. **Trust-Aware Federation** - `medfed/trust.py` scores C/V/P/R, actions accept/downweight/flag/quarantine. Signals for review, never proof of malice; report false positives.
3. **Adversarial Privacy Lab** - `medfed/attacks.py`: poison, noise, label-flip, free-rider, dropout, sybil + loss-threshold membership inference (AUC with bootstrap CI vs 0.5 chance).
4. **Federated Clinical Consensus** - `medfed/analytics.py::consensus_report`: per-hospital regressions, age-band subgroup disparity, verdict. Aggregate-only sharing.
Extras built: federated holdout eval + Youden threshold from pooled score histograms, drift (PSI/JS/Wasserstein on noisy binned histograms), federated permutation importance, model registry + validation-guard rollback + HMAC-signed Model Passport (`medfed/governance.py`), secure-aggregation simulation, int8 update quantization.

## Stack decision (important, read before "fixing")
Built in **pure NumPy** (MLP with exact per-example grads) because torch/flwr/opacus were not installable in the build sandbox.
DP accountant = Google `dp-accounting` (RDP, Poisson-subsampled Gaussian) - epsilon is computed, never hardcoded.
Backend = FastAPI, dashboard = Streamlit. No Spring Boot (extra stack, no judge-visible value).
If you have a normal dev machine, a good upgrade is: Flower for transport + Opacus, keeping `medfed/analytics|trust|attacks|governance` unchanged. MEDfl is GPL-3.0: use as reference/dependency, don't copy its code.

## Honest limitations (must appear in README / demo)
- Hospitals simulated, data SYNTHETIC; risk estimates, not diagnoses; decision support only.
- Secure aggregation is a **simulation** (pairwise masking mod 2^32; seeds from one RNG, no key agreement, no dropout recovery). Hides individual updates from the server's view only under that model.
- **Design tension to explain**: secure aggregation (server sees only the sum) is incompatible with per-client robust aggregation / trust scoring. `run_federation` raises if combined. Experiments show secure-agg under attack is as vulnerable as FedAvg. Mitigation idea (not built): validation guard + client-side norm bounds.
- DP gives sample-level (record-level) guarantees per hospital for its updates; epsilon depends on sigma, sampling rate q, steps, delta=1e-5. Smoke test: sigma=1.1, 20 rounds -> eps ~12-18 (large; sweep larger sigma / fewer rounds for the privacy-utility curve).
- Federated gain over local-only is small on this synthetic data (see results); report honestly, don't manufacture.
- Detection can produce false positives/negatives; trust score is not a verdict.

## Layout
medfed/{data,model,fl,privacy,trust,attacks,analytics,governance,node}.py  core library (node = hospital HTTP service)
experiments/   run_all.py (E1-E11 + E4b, --quick, --only, MEDFED_RESULTS_DIR) -> results/*.json; coordinator.py +
               run_distributed_local.py (HTTP nodes); smoke.py
flower_port/   Flower + Opacus + PyTorch port (own venv: .venv-flower, Python 3.12); reuses medfed trust/aggregation
Dockerfile, docker-compose.yml  one container per hospital on an internal network + coordinator + API + dashboard
api/           FastAPI: /results, /run/attack, /ledger, /ledger/project, /passport, /passport/verify
dashboard/     Streamlit app.py (6 pages + live Attack Lab), reads results/*.json
tests/         pytest: core, run_all --quick, API, dashboard AppTest (all pages)
docs/          build_readme.py renders README.md from results/*.json (never hand-edit README numbers)
web/           interactive website: sim.js = JS port of medfed (live lab in browser), app.js, build_data.py
               (results -> web/data.json), bundle.py -> web/dist/medfederate.html (single file). tests/test_web.py checks JS eps/secure-agg vs Python.

## Status at hand-off
DONE + smoke-tested (experiments/smoke.py): data, model, FedAvg/FedProx, DP-SGD + ledger, secure-agg sim (matches plain FedAvg to ~1e-4), robust aggregators, trust engine, attacks.
Smoke numbers (seed 0, 20 rounds, common test set): local-only AUC 0.866-0.884; FedAvg AUC 0.887 / F1 0.749; FedProx AUC 0.888;
DP(sigma=1.1) AUC 0.888, eps 12-18; poison attack: FedAvg AUC **0.375**, median/trimmed/clip/trust all ~**0.885**; trust engine flagged attacker (score 0.38) while RuralHealth/CityCare sat at 'downweight' (0.65) = a visible false-positive-ish effect to analyse.

## TODO (in order)  - ALL DONE (items 1-6). Docker images not yet built here (Docker Desktop was not running).
1. `experiments/run_all.py`, multi-seed (3+), writes results/*.json:
   - E1 local vs FedAvg vs FedProx vs centralized(reference only) vs personalized fine-tune
   - E2 privacy-utility sweep: sigma in {0.5,0.8,1.1,1.5,2,3}, epsilon vs AUC/F1; **auto-tuner** `recommend(eps_max)`
   - E3 membership inference with/without DP (use small n_scale, more epochs so there is signal; report CI, even if ~0.5)
   - E4 attack x defense matrix {none,poison,labelflip,freerider,sybil(2-3),dropout} x {fedavg,median,trimmed,clip,trust,guard,secure}; detection rate / FP rate for trust
   - E5 convergence curves; E6 communication (bytes, int8 quantization accuracy cost) and scalability 2/4/8/16 hospitals (runtime, bytes)
   - E7 consensus report + drift + importance; E8 ledger demo (limit -> budget_exhausted) ; E9 rollback + passport verify
2. Silence/handle `absl` accountant warnings (alpha convergence) - harmless but noisy.
3. `tests/` (pytest): secure-agg equals plain sum; ledger monotonic + persists; DP clipping bound; aggregators ignore one outlier; MIA ~0.5 on untrained model; passport tamper detection.
4. `api/main.py` (FastAPI: /results, /run/attack, /ledger, /passport) and `dashboard/app.py` (Overview, Training, Privacy, Security + live Attack Lab button, Analytics/Consensus, Governance). Dashboard reads results/*.json; pre-run everything so demo never waits.
5. README: assumptions, limitations, how to run, results table, architecture diagram. Optional Dockerfile/docker-compose (one container per hospital).
6. Optional extras: representation-aware client selection vs random, calibration plots, Flower/Opacus port.

## Findings from the full run (seeds 0-2; numbers live in results/*.json, never copy them into UI)
- Centralised reference over-trains at the fixed 20-round budget (it takes ~3x more SGD steps); E1 reports it early-stopped on pooled val loss AND at fixed budget.
- Trust engine v1's consistency signal V collapses to ~0 for ALL clients after ~3 rounds (non-IID clients pull in opposing directions once the global model converges), so it down-weighted honest hospitals ~half the time and never flagged sybils.
  FIXED as TrustEngine(version="v2", default): robust relative V, weighted GEOMETRIC mean of signals, narrower norm bell (0.6), duplicate-update check (sybils) zeroes C. v1 kept for comparison (E4 'trust_v1').
  v2 was designed after looking at E4 seeds 0-2 -> E4b re-tests on held-out seeds 100+ and unseen attacks. Subtle 2x poison/noise still mostly evades both versions (clipping keeps damage small).
- Representation-aware client selection (E11) makes cohorts far more representative (JS) but gives no AUC gain on this data.
- Flower port: Opacus eps and medfed (dp-accounting) eps agree closely for the same q/sigma/steps - a nice independent check.
- Gotchas: never pass subprocess.PIPE to Flower children without draining (deadlock after a few rounds) - use log files. Opacus must make_private ONCE per client.
- Validation guard vs an attacker active from round 1 rejects every round -> model never learns (AUC stays near init). Guard only helps once a good model exists (E9).
- DP barely costs AUC on this easy synthetic task; DP runs at 10 rounds can even edge out non-DP 20 rounds (noise as regulariser). Don't oversell.
- Consensus verdict is NOT stable across seeds (E7) - present it as such.
- Env gotcha: dp-accounting 0.7.0 pins typing-extensions~=4.9 -> breaks pydantic/streamlit and makes pip backtrack for minutes. Hence requirements-dp.txt installed with --no-deps (its real deps are listed in requirements.txt).

## Rules for this codebase
Never hardcode metrics or epsilon in UI/docs - every number comes from results/*.json. Keep hospital raw rows inside `Hospital`; coordinator code (`fl.py` server side) must only touch updates/aggregates.
Run: `pip install -r requirements.txt && pip install --no-deps -r requirements-dp.txt`, then `python experiments/run_all.py` (~4 min),
`python -m pytest tests -q`, `streamlit run dashboard/app.py`, `uvicorn api.main:app`.
