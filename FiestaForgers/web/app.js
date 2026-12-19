/* MedFederate website (layout after the Stitch "MedFederate Healthcare Intelligence Platform" screens).
 * Live simulators use sim.js; every measured figure comes from data.json, which web/build_data.py
 * builds from results/*.json — no hand-typed metrics. */
{
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const f3 = x => (x == null || Number.isNaN(+x)) ? "—" : Number(x).toFixed(3);
  const f2 = x => (x == null || Number.isNaN(+x)) ? "—" : Number(x).toFixed(2);
  const pct = x => x == null ? "—" : Math.round(x * 100) + "%";
  const fdelta = d => { const e = Math.round(Math.log10(d)); return Math.abs(d - 10 ** e) < 1e-12 ? `1e${e}` : String(d); };
  const sgn = x => (x >= 0 ? "+" : "−") + f3(Math.abs(x));
  const ms = n => `<span class="ms" aria-hidden="true">${n}</span>`;
  const NAMES = ["CityCare", "RuralHealth", "HeartFirst", "MediPlus"];
  const DESC = ["Urban general hospital · younger, lower-risk patients", "Rural hospital · older patients", "Cardiac centre · high-risk referrals", "Mixed regional hospital"];
  const nameOf = id => id >= 1000 ? `Sybil ${id - 999}` : NAMES[id];
  const node = id => id >= 1000 ? "fake client" : `node-0${id + 1}`;
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const C = { pri: "var(--pri)", soft: "var(--outl)", info: "var(--info)", warn: "var(--warn)", err: "var(--err)", s2: "var(--s2)", s3: "var(--s3)" };
  const S = window.MedSim;
  const SIMNET = S.makeNetwork(4, 0, 0.6);

  // ---------------------------------------------------------------- shell
  const SOLO = new URLSearchParams(location.search).has("solo");
  if (SOLO) { document.body.classList.add("solo"); document.title = "MedFederate · Live Simulation"; }
  const VIEWS = ["overview", "network", "training", "simulation", "privacy", "security", "analytics", "consensus", "governance", "about"];
  function route() {
    const v = SOLO ? "simulation" : VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
    VIEWS.forEach(x => $("v-" + x).classList.toggle("on", x === v));
    document.querySelectorAll("#nav a").forEach(a => { if (a.getAttribute("href") === "#" + v) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
    document.body.classList.remove("nav"); $("navBtn").setAttribute("aria-expanded", "false");
    window.scrollTo(0, 0);
    requestAnimationFrame(() => charts.forEach((_, svg) => drawLine(svg)));
    if (v === "security") drawNet(lastRec);
  }
  addEventListener("hashchange", route);
  $("navBtn").onclick = () => { const o = document.body.classList.toggle("nav"); $("navBtn").setAttribute("aria-expanded", o); };
  $("scrim").onclick = () => document.body.classList.remove("nav");
  const isDark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
  const themeIcon = () => $("themeIcon").textContent = isDark() ? "light_mode" : "dark_mode";
  $("themeBtn").onclick = () => { const t = isDark() ? "light" : "dark"; document.documentElement.dataset.theme = t; try { localStorage.setItem("medfederate-theme", t); } catch (e) {} themeIcon(); };
  themeIcon();
  const help = open => { $("help").hidden = !open; $("helpBtn").setAttribute("aria-expanded", open); };
  $("helpBtn").onclick = () => help($("help").hidden);
  $("helpClose").onclick = () => help(false);
  addEventListener("keydown", e => { if (e.key === "Escape") { help(false); document.body.classList.remove("nav"); } });

  // ---------------------------------------------------------------- charts
  const tip = $("tip"), charts = new Map();
  const chartRO = new ResizeObserver(es => es.forEach(e => charts.has(e.target) && drawLine(e.target)));
  function lineChart(svg, cfg) { charts.set(svg, cfg); drawLine(svg); chartRO.observe(svg); }
  function legend(el, series) { el.innerHTML = series.filter(s => s.name).map(s => `<span><i class="${s.dash ? "dash" : ""}" style="border-color:${s.color}"></i>${esc(s.name)}</span>`).join(""); }
  function ticks(a, b, n) {
    const st = Math.pow(10, Math.floor(Math.log10((b - a) / n))), e = (b - a) / n / st;
    const step = st * (e >= 5 ? 10 : e >= 2 ? 5 : e >= 1 ? 2 : 1), out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function drawLine(svg) {
    const c = charts.get(svg), W = svg.clientWidth, Hh = +svg.getAttribute("height") || 240;
    if (!c || !W) return;
    const m = { l: 42, r: 12, t: 10, b: 26 }, iw = Math.max(60, W - m.l - m.r), ih = Hh - m.t - m.b;
    const pts = c.series.flatMap(s => s.pts.filter(p => p[1] != null));
    if (!pts.length && c.xMax == null) { svg.innerHTML = ""; return; }
    const logx = !!c.logx;
    let x0 = c.xMin ?? Math.min(...pts.map(p => p[0])), x1 = c.xMax ?? Math.max(...pts.map(p => p[0]));
    let y0 = c.yMin ?? Math.min(...pts.map(p => p[1])), y1 = c.yMax ?? Math.max(...pts.map(p => p[1]));
    if (x1 === x0) x1 = x0 + 1; if (!(y1 > y0)) y1 = y0 + 0.01;
    const tx = v => logx ? Math.log(v) : v;
    const X = v => m.l + (tx(v) - tx(x0)) / (tx(x1) - tx(x0)) * iw, Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * ih;
    const yt = ticks(y0, y1, c.yTicks || 4), xt = logx ? [1, 2, 5, 10, 20, 50, 100, 200, 500].filter(v => v >= x0 && v <= x1) : ticks(x0, x1, Math.max(2, Math.min(6, Math.floor(iw / 70))));
    let s = "";
    yt.forEach(v => s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--line)" stroke-dasharray="${v === y0 ? "" : "2 4"}"/><text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${+v.toFixed(3)}</text>`);
    xt.forEach(v => s += `<text x="${X(v)}" y="${m.t + ih + 17}" text-anchor="middle">${c.xfmt ? c.xfmt(v) : +v.toFixed(2)}</text>`);
    (c.hlines || []).forEach(h => { if (h.y < y0 || h.y > y1) return; s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${Y(h.y)}" y2="${Y(h.y)}" stroke="${h.color || "var(--outl)"}" stroke-dasharray="4 4" stroke-width="1.2"/><text x="${m.l + iw}" y="${Y(h.y) - 5}" text-anchor="end">${esc(h.label)}</text>`; });
    (c.vlines || []).forEach(h => s += `<line x1="${X(h.x)}" x2="${X(h.x)}" y1="${m.t}" y2="${m.t + ih}" stroke="var(--info)" stroke-dasharray="3 3"/><text x="${X(h.x) + 5}" y="${m.t + 11}">${esc(h.label)}</text>`);
    if (c.diag) s += `<line x1="${X(x0)}" y1="${Y(y0)}" x2="${X(x1)}" y2="${Y(y1)}" stroke="var(--outl)" stroke-dasharray="4 4"/>`;
    c.series.forEach(se => {
      const p = se.pts.filter(q => q[1] != null);
      if (!p.length) return;
      const d = p.map((q, i) => (i ? "L" : "M") + X(q[0]).toFixed(1) + " " + Y(q[1]).toFixed(1)).join("");
      if (se.area && p.length > 1) s += `<path d="${d}L${X(p[p.length - 1][0]).toFixed(1)} ${Y(y0)}L${X(p[0][0]).toFixed(1)} ${Y(y0)}Z" fill="${se.color}" opacity=".1"/>`;
      if (!se.dots || se.line) s += `<path d="${d}" fill="none" stroke="${se.color}" stroke-width="${se.w || 2}" ${se.dash ? 'stroke-dasharray="5 4"' : ""} stroke-linejoin="round" stroke-linecap="round"/>`;
      if (se.dots) p.forEach(q => s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="4" fill="${se.color}" stroke="var(--sf)" stroke-width="2"/>` + (q[2] && se.labels ? `<text x="${X(q[0])}" y="${Y(q[1]) - 9}" text-anchor="middle">${esc(q[2])}</text>` : ""));
      else if (se.endDot) { const l = p[p.length - 1]; s += `<circle cx="${X(l[0])}" cy="${Y(l[1])}" r="4" fill="${se.color}" stroke="var(--sf)" stroke-width="2"/>`; }
    });
    s += `<line class="xh" x1="0" x2="0" y1="${m.t}" y2="${m.t + ih}" stroke="var(--outl)" visibility="hidden"/><rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/>`;
    svg.innerHTML = s;
    const hit = svg.querySelector(".hit"), xh = svg.querySelector(".xh");
    hit.onpointermove = ev => {
      const r = svg.getBoundingClientRect(), px = ev.clientX - r.left;
      let best = null;
      c.series.forEach(se => se.pts.forEach(q => { if (q[1] == null) return; const d = Math.abs(X(q[0]) - px); if (!best || d < best.d - 0.5) best = { d, x: q[0] }; }));
      if (!best) return;
      xh.setAttribute("x1", X(best.x)); xh.setAttribute("x2", X(best.x)); xh.setAttribute("visibility", "visible");
      const rows = c.series.filter(se => se.name).map(se => { const q = se.pts.find(p => p[0] === best.x); return q && q[1] != null ? `${esc(se.name)}: <b>${f3(q[1])}</b>${q[2] ? " (" + esc(q[2]) + ")" : ""}` : ""; }).filter(Boolean);
      tip.innerHTML = `${esc(c.xname || "x")} ${c.xfmt ? c.xfmt(best.x) : +(+best.x).toFixed(3)}<br>${rows.join("<br>")}`;
      tip.style.display = "block"; tip.style.left = Math.min(ev.clientX + 14, innerWidth - 270) + "px"; tip.style.top = ev.clientY + 14 + "px";
    };
    hit.onpointerleave = () => { tip.style.display = "none"; xh.setAttribute("visibility", "hidden"); };
  }
  const bars = (rows, lo, hi) => rows.map(r => {
    const w = r.v == null ? 0 : Math.max(0, Math.min(100, (r.v - lo) / (hi - lo) * 100));
    return `<div class="bar"><span>${esc(r.label)}</span><div class="tr" title="${esc(r.label)}: ${esc(r.text ?? f3(r.v))}"><div class="fl ${r.cls || ""}" style="width:${w}%"></div></div><b>${esc(r.text ?? f3(r.v))}</b></div>`;
  }).join("");

  // ======================================================= TRAINING (live)
  const STEPS = ["Key exchange & quorum", "Local epochs", "Aggregation", "Global validation"];
  let tf = null, tRunning = false, tTimer = null;
  $("tHosp").innerHTML = SIMNET.map(h => `<label class="chk"><input type="checkbox" id="tH${h.hid}" checked>${esc(h.name)}<span class="mono">${h.n} patients</span></label>`).join("");
  function tOpts() {
    const agg = document.querySelector("input[name=agg]:checked").value, dp = $("tDp").checked, b = +$("tBudget").value;
    return { seed: 0, attack: "none", defense: agg === "fedprox" ? "fedavg" : agg, mu: agg === "fedprox" ? 0.01 : 0,
      include: SIMNET.map(h => h.hid).filter(i => $("tH" + i).checked), epochs: Math.max(1, Math.min(5, +$("tEpochs").value || 3)),
      dp: dp ? { sigma: +$("tSigma").value, clip: 1 } : null, epsLimit: dp && b < 21 ? b : null, agg };
  }
  const tRounds = () => Math.max(2, Math.min(40, +$("tRounds").value || 15));
  function tLabels() {
    $("tSigmaV").textContent = (+$("tSigma").value).toFixed(1);
    $("tBudgetV").textContent = +$("tBudget").value >= 21 ? "no limit" : (+$("tBudget").value).toFixed(1);
    $("tSigma").disabled = $("tBudget").disabled = !$("tDp").checked;
    const n = SIMNET.filter(h => $("tH" + h.hid).checked).length;
    $("tStart").disabled = n < 2;
    $("tStart").lastChild.textContent = n < 2 ? "Select at least 2 hospitals" : "Start experiment";
  }
  const AGGNAME = { fedavg: "FedAvg", fedprox: "FedProx (μ = 0.01)", trust: "Trust-weighted v2", secure_agg: "Secure aggregation" };
  function tHeader(phase) {
    const o = tOpts(), R = tRounds(), r = tf ? Math.min(R, tf.round + (tRunning && phase != null && phase <= 1 ? 1 : 0)) : 0;
    const done = tf && r >= R, skipped = tf?.history.at(-1)?.skipped;
    $("tState").className = "chip " + (done ? "ok" : tRunning ? "info" : "");
    $("tState").innerHTML = done ? `${ms("check_circle")}Complete · ${r} rounds` : tf ? `${ms("sync")}${tRunning ? "Active" : "Paused"} · Round ${r} / ${R}` : "Idle";
    $("tName").textContent = `Live run · ${AGGNAME[o.agg]}${o.dp ? " + DP" : ""}`;
    $("tMeta").textContent = `${o.include.length}/4 clients · ${o.epochs} local epoch${o.epochs > 1 ? "s" : ""}${o.dp ? ` · σ ${o.dp.sigma}${o.epsLimit ? ` · ε ≤ ${o.epsLimit}` : ""}` : ""}`;
    $("tBar").style.width = (tf ? r / R * 100 : 0) + "%";
    $("tSteps").innerHTML = STEPS.map((s, i) => {
      const st = phase == null ? (done ? "done" : "") : i < phase ? "done" : i === phase ? "now" : "";
      const lbl = i === 1 ? `${s} (${o.epochs})` : i === 2 ? (o.agg === "secure_agg" ? "Secure aggregation" : o.agg === "trust" ? "Trust scoring & aggregation" : "Aggregation") : s;
      return `<span class="${st}">${ms(st === "done" ? "check_circle" : st === "now" ? "pending" : "radio_button_unchecked")}${i + 1}. ${esc(lbl)}</span>`;
    }).join("");
    $("tPauseText").textContent = tRunning ? "Pause round" : tf && !done ? "Resume" : "Pause round";
    $("tPauseIcon").textContent = tRunning ? "pause" : "play_arrow";
    $("tPause").disabled = !tf || done;
    if (skipped) $("tState").className = "chip warn";
  }
  function tDraw() {
    const R = tRounds(), h = tf ? tf.history : [];
    lineChart($("tLoss"), { series: [{ color: C.info, pts: h.map(x => [x.round, x.val_loss]), endDot: true }], xMin: 0, xMax: R, xname: "Round", yTicks: 3 });
    lineChart($("tAuc"), { series: [{ color: C.pri, pts: h.map(x => [x.round, x.auc]), endDot: true, area: true }], xMin: 0, xMax: R, yMin: 0.5, yMax: 1, xname: "Round", yTicks: 3 });
    const last = h.at(-1);
    $("tLossV").textContent = last ? last.val_loss.toFixed(3) : "—";
    $("tAucV").textContent = last ? f3(last.auc) : "—";
    const o = tOpts();
    $("tRoundTitle").textContent = last && last.round ? `Round ${last.round} participating clients` : "Participating clients";
    $("tQuorum").textContent = last && last.round ? `${last.participants.length} / ${o.include.length} quorum ${last.skipped ? "lost" : "met"}` : "";
    $("tClients").innerHTML = SIMNET.map(hh => {
      const id = hh.hid, inc = o.include.includes(id), ev = last?.events?.find(e => e.hid === id), on = last?.participants?.includes(id);
      const st = !inc ? ["", "Not selected"] : !last || !last.round ? ["", "Waiting"] : ev ? ["warn", ev.event === "budget exhausted" ? "Blocked · budget" : ev.event] : on ? (last.actions?.[id] && last.actions[id] !== "accept" ? [last.actions[id], last.actions[id]] : ["ok", "Submitted"]) : ["", "Idle"];
      return `<tr><td>${esc(hh.name)}<small>${node(id)}</small></td><td><span class="chip ${st[0]}">${esc(st[1])}</span></td><td class="n">${hh.n}</td><td class="n">${on && last.norms ? last.norms[id].toFixed(3) : "—"}</td><td class="n">${o.dp && last?.eps ? f2(last.eps[id]) : "—"}</td></tr>`;
    }).join("");
  }
  function tLog(rec) {
    const L = [];
    if (rec.skipped) L.push(["warn", "error", `Round ${rec.round}: quorum lost`, "Fewer than 2 hospitals could train; the model was kept unchanged."]);
    rec.events.filter(e => e.hid != null).forEach(e => L.push(["warn", "block", `Round ${rec.round}: ${nameOf(e.hid)} ${e.event}`, e.event === "budget exhausted" ? "The ledger blocked this hospital before it could exceed its ε budget." : ""]));
    Object.entries(rec.actions || {}).forEach(([h, a]) => a !== "accept" && L.push(["warn", "flag", `Round ${rec.round}: ${nameOf(+h)} ${a === "downweight" ? "down-weighted" : a === "flag" ? "flagged for review" : "quarantined"}`, ""]));
    if (!L.length && rec.round % 5 === 0) L.push(["ok", "check_circle", `Round ${rec.round}: all ${rec.participants.length} updates aggregated`, `ROC-AUC ${f3(rec.auc)}`]);
    if (!L.length) return;
    if ($("tLog").firstElementChild?.tagName === "P") $("tLog").innerHTML = "";
    $("tLog").insertAdjacentHTML("afterbegin", L.map(([c, i, t, s]) => `<div class="ev ${c}">${ms(i)}<div>${esc(t)}${s ? `<small>${esc(s)}</small>` : ""}</div></div>`).join(""));
    while ($("tLog").children.length > 8) $("tLog").lastElementChild.remove();
  }
  function tReset() {
    tRunning = false; clearTimeout(tTimer); tf = null;
    $("tLog").innerHTML = `<p class="sub">Start an experiment to see quorum, budget and aggregation events.</p>`;
    tHeader(null); tDraw();
  }
  function tTick() {
    if (!tRunning) return;
    if (tf.round >= tRounds()) { tRunning = false; tHeader(null); return; }
    const gap = reduce ? 0 : 90; let ph = 0;
    const phase = () => {
      if (!tRunning) { tHeader(null); return; }
      tHeader(ph);
      if (ph === 1) { const rec = tf.step(); tDraw(); tLog(rec); }
      if (ph++ < 3) tTimer = setTimeout(phase, gap); else tTimer = setTimeout(tTick, gap);
    };
    phase();
  }
  function tStart() {
    tReset();
    const o = tOpts();
    if (o.include.length < 2) return;
    tf = new S.Federation(o); tRunning = true; tHeader(0); tDraw(); tTick();
  }
  $("tForm").onsubmit = e => { e.preventDefault(); tStart(); };
  $("tPause").onclick = () => { if (!tf) return; tRunning = !tRunning; if (tRunning) tTick(); else { clearTimeout(tTimer); tHeader(null); } };
  $("tReset").onclick = tReset;
  $("ovRun").onclick = () => { location.hash = "training"; tStart(); };
  ["tSigma", "tBudget", "tDp", "tRounds", "tEpochs", ...SIMNET.map(h => "tH" + h.hid)].forEach(id => $(id).addEventListener("input", () => { tLabels(); if (!tRunning) tHeader(null); }));
  document.querySelectorAll("input[name=agg]").forEach(r => r.addEventListener("change", () => { if (!tRunning) tHeader(null); }));
  tLabels(); tReset();

  // ======================================================= LIVE SIMULATION page
  const ACOL = { accept: "var(--ok)", downweight: "var(--warn)", flag: "var(--s3)", quarantine: "var(--err)" };
  let sim_tf = null, sim_tRunning = false, runId = 0, resume = null, runOpts = null;
  let curRec = null, curPhases = null, curPhase = -1, stageT = 0, frameReq = 0;
  function sim_tOpts() {
    const agg = $("simAgg").value, sg = +$("simDp").value;
    return { seed: 0, attack: $("simAttack").value, attacker: 3, scale: 5, nSybil: 2, defense: agg === "fedprox" ? "fedavg" : agg, mu: agg === "fedprox" ? 0.01 : 0,
      include: [0, 1, 2, 3], epochs: 3, dp: sg ? { sigma: sg, clip: 1 } : null, epsLimit: null, agg };
  }
  const O = () => runOpts || sim_tOpts();
  const sim_tRounds = () => Math.max(2, Math.min(40, +$("simRounds").value || 10));
  const speed = () => +$("simSpeed").value || 1;
  const sim_AGGNAME = { fedavg: "FedAvg", fedprox: "FedProx (μ = 0.01)", trust: "Trust-weighted v2", secure_agg: "Secure aggregation" };
  const ATKNAME = { poison: "poisoned", labelflip: "label-flipped", noise: "random-noise", freerider: "free-rider" };

  // ---- what happens in one round, told from the simulator's real record
  function phasesFor(rec, o) {
    const r = rec.round, ids = rec.participants, real = ids.filter(i => i < 1000), P = [];
    const blocked = rec.events.filter(e => e.hid != null);
    const prev = sim_tf.history[r - 1]?.auc;
    P.push({ k: "broadcast", d: 900, label: "Broadcast model", text: `The coordinator sends global model v${r - 1} to ${ids.length} participant${ids.length === 1 ? "" : "s"}.` +
      (blocked.length ? ` ${blocked.map(e => `${nameOf(e.hid)}: ${e.event === "budget exhausted" ? "blocked — its privacy budget would be exceeded" : e.event}`).join("; ")}.` : "") });
    if (rec.skipped) { P.push({ k: "quorum", d: 1500, label: "Quorum lost", text: `Fewer than 2 hospitals could train this round, so nothing is aggregated and the model stays at v${r - 1}. This is how the privacy ledger ends training once budgets run out.` }); return P; }
    const ev = rec.evil.filter(i => i < 1000), sy = ids.filter(i => i >= 1000);
    P.push({ k: "train", d: 1400, label: `Local training (${o.epochs} epoch${o.epochs > 1 ? "s" : ""})`, text: `${real.length} hospitals train on their own ${real.reduce((a, i) => a + SIMNET[i].n, 0)} patient records. The rows stay inside each hospital — only the model learns from them.` +
      (ev.length ? ` ${nameOf(ev[0])} is compromised and prepares a ${ATKNAME[o.attack] || "malicious"} update.` : "") + (sy.length ? ` ${sy.length} fake sybil clients copy one crafted update.` : "") });
    if (o.dp) { const mx = Math.max(...Object.values(rec.eps || { 0: 0 }));
      P.push({ k: "dp", d: 1000, label: "Clip + add noise", text: `Differential privacy: each patient's gradient is clipped to norm ${o.dp.clip} and Gaussian noise (σ = ${o.dp.sigma}) is added, so no single record stands out. Highest ε spent so far: ${f2(mx)}${o.epsLimit ? ` of ${o.epsLimit}` : ""}.` }); }
    const ns = ids.map(i => rec.norms?.[i] ?? 0);
    P.push({ k: "upload", d: 1100, label: "Send updates", text: o.agg === "secure_agg" ? "Each hospital adds pairwise random masks to its update before sending, so what travels looks like random numbers."
      : `Only the model updates travel — ${S.P} numbers per hospital, no patient data. Dot size shows update size (‖Δ‖ ${Math.min(...ns).toFixed(2)}–${Math.max(...ns).toFixed(2)}).` });
    if (o.agg === "secure_agg") P.push({ k: "score", d: 1200, label: "Masks cancel in the sum", text: "The masks cancel when the updates are added up, so the coordinator learns only the total — never one hospital's update. The price: it cannot spot a bad update either." });
    else if (o.agg === "trust") {
      const bad = ids.filter(i => rec.actions[i] && rec.actions[i] !== "accept");
      P.push({ k: "score", d: 1500, label: "Trust scoring", text: `The trust engine scores each update for well-formedness, consistency, size and reliability: ${ids.map(i => `${nameOf(i)} ${Math.round(rec.signals[i].score * 100)}`).join(", ")}.` +
        (bad.length ? ` ${bad.map(i => `${nameOf(i)} is ${rec.actions[i] === "downweight" ? "down-weighted" : rec.actions[i] === "flag" ? "flagged for review" : "quarantined"}`).join("; ")} — its influence shrinks.` : " All accepted.") });
    } else P.push({ k: "score", d: 900, label: "Combine updates", text: o.mu ? "FedProx: updates were trained with a pull towards the global model, then averaged by hospital size." : `FedAvg averages updates weighted by hospital size${rec.evil.length ? " — with no checks, so the malicious update goes straight in." : "."}` });
    P.push({ k: "aggregate", d: 1200, label: "New global model", text: rec.accepted === false ? `The validation guard rejected this round; the model stays at v${r - 1}.`
      : `Global model v${r} is ready: ROC-AUC ${f3(rec.auc)} (${sgn(rec.auc - prev)} vs v${r - 1}). It goes out to the hospitals at the start of the next round.` });
    return P;
  }

  // ---- the stage
  const ease = t => t < 0.5 ? 2 * t * t : 1 - ((-2 * t + 2) ** 2) / 2;
  const stRO = new ResizeObserver(() => drawStage()); stRO.observe($("stage"));
  function pkt(X, Y, r, c, masked) {
    return masked ? `<circle cx="${X.toFixed(1)}" cy="${Y.toFixed(1)}" r="${r}" fill="var(--high)" stroke="var(--outl)" stroke-width="1.5" stroke-dasharray="2 2"/>`
      : `<circle cx="${X.toFixed(1)}" cy="${Y.toFixed(1)}" r="${r}" fill="${c}" stroke="var(--sf)" stroke-width="2"/>`;
  }
  function statusOf(id, s) {
    const o = O();
    if (!s.inc) return ["not selected", "var(--soft)"];
    if (s.ev) return [s.ev.event === "budget exhausted" ? "blocked · ε budget used up" : s.ev.event, "var(--warn)"];
    if (!curRec || curPhase < 0) return [sim_tf ? "idle" : "ready", "var(--soft)"];
    if (!s.on) return ["idle", "var(--soft)"];
    switch (s.k) {
      case "broadcast": return ["receiving global model", "var(--soft)"];
      case "train": return [id >= 1000 ? "copying a crafted update" : `training · epoch ${Math.min(o.epochs, 1 + Math.floor(s.t * o.epochs))}/${o.epochs}`, "var(--pri)"];
      case "dp": return [`clip ${o.dp.clip} + noise σ ${o.dp.sigma}`, "var(--info)"];
      case "upload": return [`sending update · ‖Δ‖ ${(curRec.norms?.[id] ?? 0).toFixed(2)}`, "var(--soft)"];
      case "score": case "aggregate": return s.sig ? [`${s.a} · ${Math.round(s.sig.score * 100)}/100`, ACOL[s.a]] : o.agg === "secure_agg" ? ["masked update sent", "var(--soft)"] : ["update received", "var(--soft)"];
      case "quorum": return ["waiting for quorum", "var(--warn)"];
    }
    return ["", "var(--soft)"];
  }
  function hospCard(id, x, y, cw, s) {
    const h = id >= 1000 ? null : SIMNET[id], ch = 84, x0 = x - cw / 2, y0 = y - ch / 2;
    const train = s.on && s.k === "train", dp = s.on && s.k === "dp", t = s.t;
    let g = `<g opacity="${s.inc ? (s.ev ? 0.6 : 1) : 0.35}">`;
    g += `<rect x="${x0}" y="${y0}" width="${cw}" height="${ch}" rx="12" fill="var(--sf)" stroke="${train || dp ? "var(--pri)" : s.evil ? "var(--err)" : "var(--line)"}" stroke-width="${train || dp ? 2 : 1.2}"/>`;
    g += `<text x="${x0 + 12}" y="${y0 + 22}" style="fill:var(--ink);font:600 13px 'Instrument Sans',sans-serif">${esc(nameOf(id))}</text>`;
    g += `<text x="${x0 + 12}" y="${y0 + 37}" style="fill:var(--soft);font:11px 'Instrument Sans',sans-serif">${h ? h.n + " patients" : "fake client"}</text>`;
    for (let i = 0; i < 12; i++) {
      const lit = train && !reduce ? 0.35 + 0.65 * ((Math.sin(t * 14 + i * 1.3) + 1) / 2) : 1;
      g += `<circle cx="${x0 + 15 + (i % 6) * 10}" cy="${y0 + 55 + Math.floor(i / 6) * 11}" r="3.3" fill="${h ? (train ? "var(--pri)" : "var(--pc)") : "var(--high)"}" opacity="${lit.toFixed(2)}"/>`;
    }
    const mx = x0 + cw - 27, my = y0 + ch / 2 + 6, R = 15;
    g += `<circle cx="${mx}" cy="${my}" r="${R}" fill="var(--pc)" stroke="var(--line)" stroke-width="3"/>`;
    if (train) { const a = Math.min(t, 0.999) * 2 * Math.PI; g += `<path d="M${mx} ${my - R}A${R} ${R} 0 ${t > 0.5 ? 1 : 0} 1 ${(mx + R * Math.sin(a)).toFixed(1)} ${(my - R * Math.cos(a)).toFixed(1)}" fill="none" stroke="var(--pri)" stroke-width="3" stroke-linecap="round"/>`; }
    g += `<text x="${mx}" y="${my + 4}" text-anchor="middle" style="fill:var(--onpc);font:600 12px 'Source Code Pro',monospace">θ</text>`;
    if (dp) for (let i = 0; i < 12; i++) { const a = i * 0.52 + t * 5, rr = R + 7 + 5 * Math.sin(t * 9 + i); g += `<circle cx="${(mx + rr * Math.cos(a)).toFixed(1)}" cy="${(my + rr * Math.sin(a)).toFixed(1)}" r="1.9" fill="var(--info)" opacity="${(0.35 + 0.65 * Math.abs(Math.sin(t * 7 + i))).toFixed(2)}"/>`; }
    if (s.evil) g += `<rect x="${x0 + cw - 64}" y="${y0 - 9}" width="58" height="18" rx="9" fill="var(--err)"/><text x="${x0 + cw - 35}" y="${y0 + 4}" text-anchor="middle" style="fill:#fff;font:600 11px 'Instrument Sans',sans-serif">attacker</text>`;
    g += `</g>`;
    const st = statusOf(id, s);
    return g + `<text x="${x}" y="${y0 + ch + 18}" text-anchor="middle" style="fill:${st[1]};font:500 12px 'Instrument Sans',sans-serif">${esc(st[0])}</text>`;
  }
  function drawStage() {
    const sv = $("stage"); if (!sv.clientWidth) return;
    const NW = sv.clientWidth < 560 ? 480 : 760, NH = 440, cx = NW / 2, cy = 220, cw = NW < 760 ? 142 : 166, xl = cw / 2 + 12;
    sv.setAttribute("viewBox", `0 0 ${NW} ${NH}`);
    const o = O(), rec = curPhase >= 0 ? curRec : null, ph = rec ? curPhases[curPhase] : null, k = ph?.k, t = stageT, e = ease(t);
    const POS = { 0: [xl, 84], 1: [NW - xl, 84], 2: [xl, 336], 3: [NW - xl, 336] };
    (rec ? rec.participants : []).filter(i => i >= 1000).forEach((id, j) => POS[id] = [cx, j ? 372 : 66]);
    const part = new Set(rec ? rec.participants : []), sig = rec?.signals || {}, act = rec?.actions || {};
    const masked = o.agg === "secure_agg";
    let L = "", Pk = "", Hs = "";
    Object.keys(POS).map(Number).forEach(id => {
      const [x, y] = POS[id], inc = id >= 1000 || o.include.includes(id), on = part.has(id), ev = rec?.events?.find(z => z.hid === id);
      const evil = rec ? rec.evil.includes(id) : (o.attack !== "none" && o.attack !== "sybil" && id === 3 && inc);
      const a = act[id], scored = on && (k === "score" || k === "aggregate") && !!a;
      const lc = scored ? ACOL[a] : on && ["upload", "score", "aggregate"].includes(k) ? "var(--pri)" : "var(--line)";
      const lw = scored && sig[id] ? 1.5 + 5 * sig[id].weight : on && k ? 2.5 : 1.5;
      L += `<line x1="${x}" y1="${y}" x2="${cx}" y2="${cy}" stroke="${lc}" stroke-width="${lw}" stroke-linecap="round" ${on || !rec ? "" : 'stroke-dasharray="4 6"'} opacity="${inc ? 1 : 0.35}"/>`;
      const pt = s => [cx + (x - cx) * s, cy + (y - cy) * s], pr = 5 + Math.min(7, (rec?.norms?.[id] ?? 0.25) * 14);
      const pc = scored ? ACOL[a] : "var(--info)";
      if (on && k === "broadcast") { const [X, Y] = pt(0.22 + 0.5 * e); Pk += `<g transform="translate(${X.toFixed(1)},${Y.toFixed(1)})" opacity="${t > 0.92 ? (1 - t) * 12 : 1}"><rect x="-12" y="-9" width="24" height="18" rx="5" fill="var(--pri)" stroke="var(--sf)" stroke-width="2"/><text y="4" text-anchor="middle" style="fill:var(--onpri);font:600 11px 'Source Code Pro',monospace">θ</text></g>`; }
      if (on && k === "upload") { const [X, Y] = pt(0.72 - 0.42 * e); Pk += pkt(X, Y, pr, pc, masked); }
      if (on && k === "score") {
        const [X, Y] = pt(0.3); Pk += pkt(X, Y, pr, pc, masked);
        if (sig[id]) Pk += `<text x="${X.toFixed(1)}" y="${(Y - pr - 6).toFixed(1)}" text-anchor="middle" style="fill:${ACOL[a]};font:600 12px 'Source Code Pro',monospace" opacity="${Math.min(1, t * 3).toFixed(2)}">${Math.round(sig[id].score * 100)}</text>`;
        else if (masked) Pk += `<text x="${X.toFixed(1)}" y="${(Y - pr - 6).toFixed(1)}" text-anchor="middle" style="fill:var(--soft);font:11px 'Instrument Sans',sans-serif">masked</text>`;
      }
      if (on && k === "aggregate") { const [X, Y] = rec.accepted === false ? pt(0.3 + 0.35 * e) : pt(0.3 * (1 - e)); Pk += `<g opacity="${(1 - e).toFixed(2)}">${pkt(X, Y, pr, pc, masked)}</g>`; }
      Hs += hospCard(id, x, y, cw, { inc, on, ev, evil, k, t, a, sig: sig[id] });
    });
    const r = rec?.round;
    const sub = !rec ? `global model v${sim_tf ? sim_tf.round : 0}` : { broadcast: `sending v${r - 1}`, train: "waiting for updates", dp: "waiting for updates", quorum: "quorum lost",
      upload: masked ? "receiving masked updates" : "receiving updates", score: o.agg === "trust" ? "scoring updates" : masked ? "adding masked updates" : "combining updates",
      aggregate: rec.accepted === false ? `rejected · keeps v${r - 1}` : t > 0.45 ? `v${r} · AUC ${f3(rec.auc)}` : "aggregating" }[k];
    const pulse = k === "aggregate" && rec.accepted !== false ? `<circle cx="${cx}" cy="${cy}" r="${(44 + 60 * e).toFixed(1)}" fill="none" stroke="var(--pri)" stroke-width="2" opacity="${(1 - e).toFixed(2)}"/>` : "";
    const coord = `${pulse}<rect x="${cx - 80}" y="${cy - 32}" width="160" height="64" rx="14" fill="var(--pri)"/><text x="${cx}" y="${cy - 6}" text-anchor="middle" style="fill:var(--onpri);font:600 14px 'Instrument Sans',sans-serif">Coordinator</text><text x="${cx}" y="${cy + 14}" text-anchor="middle" style="fill:var(--onpri);opacity:.92;font:12px 'Instrument Sans',sans-serif">${esc(sub)}</text>`;
    const title = rec && NW >= 760 ? `<text x="14" y="${NH - 14}" style="fill:var(--soft);font:500 12px 'Instrument Sans',sans-serif">Round ${r} · step ${curPhase + 1}/${curPhases.length} · ${esc(ph.label)}</text>` : "";
    sv.innerHTML = L + coord + Hs + Pk + title;
  }
  function narrate() {
    const R = sim_tRounds(), ph = curPhase >= 0 ? curPhases?.[curPhase] : null, o = O();
    $("stageNote").innerHTML = ph ? `<b>Round ${curRec.round} · step ${curPhase + 1} of ${curPhases.length}: ${esc(ph.label)}</b><br>${esc(ph.text)}`
      : sim_tf && sim_tf.round >= R ? `<b>Run complete — ${sim_tf.round} rounds.</b><br>Final ROC-AUC ${f3(sim_tf.history.at(-1).auc)}. Change the strategy, privacy settings or adversary and run again to compare.`
      : sim_tf ? `<b>Paused after round ${sim_tf.round}.</b><br>Press Resume to continue.`
      : `<b>Ready.</b><br>Pick a strategy and an adversary above, then press Start simulation. Try the same attack with FedAvg, then with Trust-weighted.`;
    const before = ph && ph.k !== "aggregate", v = sim_tf ? (before ? curRec.round - 1 : sim_tf.round) : 0, h = sim_tf?.history[v];
    const rows = [["Round", `${ph ? curRec.round : sim_tf ? sim_tf.round : 0} / ${R}`], ["Global model", `v${v}`], ["ROC-AUC", h ? f3(h.auc) : "—"]];
    const early = ph && ["broadcast", "train"].includes(ph.k), epsSrc = early ? sim_tf.history[curRec.round - 1]?.eps : curRec?.eps;
    if (o.dp) rows.push(["Highest ε spent", (epsSrc ? f2(Math.max(...Object.values(epsSrc))) : "0.00") + (o.epsLimit ? ` / ${o.epsLimit}` : "")]);
    if (curRec && Object.keys(curRec.actions || {}).length && !(ph && !["score", "aggregate"].includes(ph.k))) { const a = Object.values(curRec.actions); rows.push(["Updates accepted", `${a.filter(x => x === "accept").length} / ${a.length}`]); }
    rows.push(["Patient rows shared", "0"]);
    $("stageSteps").className = "rows";
    $("stageSteps").innerHTML = rows.map(([a, b]) => `<div><span class="sub">${a}</span><span class="mono">${esc(b)}</span></div>`).join("");
  }
  const GEN = o => ["Broadcast model", "Local training", ...(o.dp ? ["Clip + add noise"] : []), "Send updates", o.agg === "trust" ? "Trust scoring" : o.agg === "secure_agg" ? "Masks cancel in the sum" : "Combine updates", "New global model"];
  function sim_tHeader() {
    const o = O(), R = sim_tRounds(), live = curPhase >= 0 && curRec, r = live ? curRec.round : sim_tf ? sim_tf.round : 0;
    const done = sim_tf && sim_tf.round >= R && !live, quorum = live && curPhases[curPhase].k === "quorum";
    $("simState").className = "chip " + (done ? "ok" : quorum ? "warn" : sim_tRunning ? "info" : "");
    $("simState").innerHTML = done ? `${ms("check_circle")}Complete · ${sim_tf.round} rounds` : sim_tf ? `${ms("sync")}${sim_tRunning ? "Active" : "Paused"} · Round ${r} / ${R}` : "Idle";
    $("simName").textContent = `Live run · ${sim_AGGNAME[o.agg]}${o.dp ? " + DP" : ""}${o.attack !== "none" ? " · under attack" : ""}`;
    $("simMeta").textContent = `${o.include.length}/4 clients · ${o.epochs} local epoch${o.epochs > 1 ? "s" : ""}${o.dp ? ` · σ ${o.dp.sigma}${o.epsLimit ? ` · ε ≤ ${o.epsLimit}` : ""}` : ""}`;
    $("simBar").style.width = (done ? 100 : live ? (r - 1 + (curPhase + 1) / curPhases.length) / R * 100 : sim_tf ? sim_tf.round / R * 100 : 0) + "%";
    const labels = live ? curPhases.map(p => p.label) : GEN(o);
    $("simSteps").innerHTML = labels.map((s, i) => {
      const st = done ? "done" : !live ? "" : i < curPhase ? "done" : i === curPhase ? "now" : "";
      return `<span class="${st}">${ms(st === "done" ? "check_circle" : st === "now" ? "pending" : "radio_button_unchecked")}${i + 1}. ${esc(s)}</span>`;
    }).join("");
    $("simPauseText").textContent = sim_tRunning ? "Pause" : sim_tf && !done ? "Resume" : "Pause";
    $("simPauseIcon").textContent = sim_tRunning ? "pause" : "play_arrow";
    $("simPause").disabled = !sim_tf || done;
  }
  function sim_tDraw() {
    const R = sim_tRounds(), h = sim_tf ? sim_tf.history : [];
    lineChart($("simAuc"), { series: [{ color: C.pri, pts: h.map(x => [x.round, x.auc]), endDot: true, area: true }], xMin: 0, xMax: R, yMin: 0, yMax: 1, xname: "Round", yTicks: 2, hlines: [{ y: 0.5, label: "coin flip" }] });
    const last = h.at(-1); $("simAucV").textContent = last ? f3(last.auc) : "—";
  }
  function sim_tLog(rec) {
    const L = [];
    if (rec.skipped) L.push(["warn", "error", `Round ${rec.round}: quorum lost`, "Fewer than 2 hospitals could train; the model was kept unchanged."]);
    rec.events.filter(e => e.hid != null).forEach(e => L.push(["warn", "block", `Round ${rec.round}: ${nameOf(e.hid)} ${e.event}`, e.event === "budget exhausted" ? "The ledger blocked this hospital before it could exceed its ε budget." : ""]));
    Object.entries(rec.actions || {}).forEach(([h, a]) => a !== "accept" && L.push(["warn", "flag", `Round ${rec.round}: ${nameOf(+h)} ${a === "downweight" ? "down-weighted" : a === "flag" ? "flagged for review" : "quarantined"}`, ""]));
    if (!L.length && rec.round % 5 === 0) L.push(["ok", "check_circle", `Round ${rec.round}: all ${rec.participants.length} updates aggregated`, `ROC-AUC ${f3(rec.auc)}`]);
    if (!L.length) return;
    if ($("simLog").firstElementChild?.tagName === "P") $("simLog").innerHTML = "";
    $("simLog").insertAdjacentHTML("afterbegin", L.map(([c, i, t, s]) => `<div class="ev ${c}">${ms(i)}<div>${esc(t)}${s ? `<small>${esc(s)}</small>` : ""}</div></div>`).join(""));
    while ($("simLog").children.length > 8) $("simLog").lastElementChild.remove();
  }
  // ---- run loop: simulator computes the round, the stage plays it back
  function play(ph, token) {
    return new Promise(res => {
      const dur = ph.d / speed(), t0 = performance.now();
      const f = now => {
        if (token !== runId) return res(false);
        stageT = reduce ? 1 : Math.min(1, (now - t0) / dur); drawStage();
        if (stageT < 1) frameReq = requestAnimationFrame(f); else setTimeout(() => res(token === runId), (reduce ? 700 : 150) / speed());
      };
      frameReq = requestAnimationFrame(f);
    });
  }
  async function runLoop(token) {
    while (token === runId && sim_tf.round < sim_tRounds()) {
      const rec = sim_tf.step();
      curRec = rec; curPhases = phasesFor(rec, runOpts);
      for (let i = 0; i < curPhases.length; i++) {
        curPhase = i; stageT = 0; sim_tHeader(); narrate();
        if (!(await play(curPhases[i], token))) return;
        while (!sim_tRunning) { sim_tHeader(); narrate(); await new Promise(r => resume = r); if (token !== runId) return; sim_tHeader(); }
      }
      sim_tDraw(); sim_tLog(rec);
    }
    if (token === runId) { sim_tRunning = false; curPhase = -1; sim_tHeader(); narrate(); drawStage(); }
  }
  function sim_tReset() {
    runId++; sim_tRunning = false; cancelAnimationFrame(frameReq); if (resume) { const r = resume; resume = null; r(); }
    sim_tf = null; runOpts = null; curRec = null; curPhases = null; curPhase = -1; stageT = 0;
    $("simLog").innerHTML = `<p class="sub">Flags, blocks and quorum events appear here.</p>`;
    sim_tHeader(); sim_tDraw(); narrate(); drawStage();
  }
  function sim_tStart() {
    sim_tReset();
    const o = sim_tOpts();
    if (o.include.length < 2) return;
    runOpts = o; sim_tf = new S.Federation(o); sim_tRunning = true; sim_tHeader(); sim_tDraw(); runLoop(runId);
  }
  $("simForm").onsubmit = e => { e.preventDefault(); sim_tStart(); if (innerWidth < 1100) $("stage").scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" }); };
  $("simPause").onclick = () => { if (!sim_tf) return; sim_tRunning = !sim_tRunning; if (sim_tRunning && resume) { const r = resume; resume = null; r(); } sim_tHeader(); narrate(); };
  $("simReset").onclick = sim_tReset;
  $("simPop").onclick = () => { sim_tReset(); const w = open(location.pathname + "?solo#simulation", "medfederate-sim", "width=1280,height=880"); if (!w) location.hash = "simulation"; };
  ["simAgg", "simAttack", "simDp", "simRounds"].forEach(id => $(id).addEventListener("input", () => { if (!sim_tf) { sim_tHeader(); narrate(); drawStage(); } }));
  sim_tReset();

  // ======================================================= SECURITY sandbox
  let lastRec = null, aRunning = false;
  const PRESETS = [
    ["Poisoning vs FedAvg", { attack: "poison", defense: "fedavg" }], ["Poisoning vs trust v2", { attack: "poison", defense: "trust" }],
    ["Sybils vs trust v1", { attack: "sybil", defense: "trust_v1" }], ["Sybils vs trust v2", { attack: "sybil", defense: "trust" }],
    ["Label flip vs median", { attack: "labelflip", defense: "median" }], ["Poisoning vs secure agg.", { attack: "poison", defense: "secure_agg" }]];
  $("presets").innerHTML = PRESETS.map((p, i) => `<button type="button" data-p="${i}">${esc(p[0])}</button>`).join("");
  $("presets").onclick = e => { const b = e.target.closest("button"); if (!b || aRunning) return; const p = PRESETS[+b.dataset.p][1]; $("attack").value = p.attack; $("defense").value = p.defense; aLabels(); aRun(); };
  function aLabels() { $("aRoundsV").textContent = $("aRounds").value; $("attacker").disabled = ["none", "sybil"].includes($("attack").value); }
  ["attack", "aRounds"].forEach(id => $(id).addEventListener("input", aLabels)); aLabels();
  const DEFNAME = { fedavg: "FedAvg", median: "Coordinate median", trimmed_mean: "Trimmed mean", clip_fedavg: "Norm clipping", trust: "Trust engine v2", trust_v1: "Trust engine v1", guard: "Validation guard", secure_agg: "Secure aggregation" };
  function aRun() {
    if (aRunning) return;
    const o = { seed: 0, attack: $("attack").value, attacker: +$("attacker").value, defense: $("defense").value, scale: 5, nSybil: 2 };
    const R = +$("aRounds").value, f = new S.Federation(o), base = new S.Federation({ seed: 0 });
    aRunning = true; $("aRun").disabled = true;
    $("aResult").className = "result idle"; $("aResult").innerHTML = "<b>Running…</b>Training the attacked network and its clean twin round by round.";
    const series = () => [{ name: "This sandbox run", color: C.pri, w: 2.5, pts: f.history.map(h => [h.round, h.auc]), endDot: true }, { name: "Clean twin (no attack, FedAvg)", color: C.soft, dash: true, pts: base.history.map(h => [h.round, h.auc]) }];
    legend($("aLegend"), series());
    const tick = () => {
      const rec = f.step(); base.step(); lastRec = rec;
      lineChart($("aChart"), { series: series(), xMin: 0, xMax: R, yMin: 0, yMax: 1, xname: "Round", yTicks: 2, hlines: [{ y: 0.5, label: "coin flip" }] });
      aTrust(rec); drawNet(rec);
      if (f.round < R) setTimeout(tick, reduce ? 0 : 120);
      else {
        aRunning = false; $("aRun").disabled = false;
        const a = f.final().auc, b = base.final().auc, held = a >= b - 0.05;
        const caught = Object.entries(rec.actions || {}).filter(([h, x]) => rec.evil.includes(+h) && x !== "accept").length;
        $("aResult").className = "result " + (held ? "ok" : "bad");
        $("aResult").innerHTML = `<b>${o.attack === "none" ? "Honest network" : held ? "Defence held" : "Defence failed"}: ROC-AUC ${f3(a)} vs ${f3(b)} clean</b>${esc(DEFNAME[o.defense])}${o.attack === "none" ? " on an honest network." : held ? " kept the model close to the clean twin." : " let the attack through."}${rec.evil.length ? ` ${caught} of ${rec.evil.length} malicious update${rec.evil.length > 1 ? "s" : ""} acted on in the last round.` : ""}`;
      }
    };
    tick();
  }
  $("aRun").onclick = aRun;
  function aTrust(rec) {
    $("sRound").textContent = `Round ${rec.round} · ${DEFNAME[$("defense").value]}`;
    const tb = $("sTrust");
    if (rec.serverView) {
      tb.innerHTML = `<tr><td colspan="5"><b>What the server receives from CityCare:</b> <span class="mono">${rec.serverView.slice(0, 3).map(v => v.toLocaleString()).join(", ")} …</span><br><b>The real update:</b> <span class="mono">${rec.plainUpdate.slice(0, 3).map(v => v.toFixed(5)).join(", ")} …</span><br><span class="sub">Masks cancel only in the sum, so no single update can be scored or rejected.</span></td></tr>`;
      return;
    }
    tb.innerHTML = rec.participants.map(id => {
      const g = rec.signals?.[id], bad = rec.evil.includes(id);
      const sc = g ? Math.round(g.score * 100) : null, col = sc == null ? "" : sc >= 65 ? "var(--ok)" : sc >= 50 ? "var(--warn)" : "var(--err)";
      return `<tr><td>${esc(nameOf(id))}${bad ? ' <span class="chip evil">attacker</span>' : ""}<small>${node(id)}</small></td><td class="n" style="color:${col}">${sc == null ? "—" : `${sc} / 100`}</td><td class="n">${g ? f3(g.V) : "—"}</td><td class="n">${rec.norms ? rec.norms[id].toFixed(3) : "—"}</td><td>${g ? `<span class="chip ${g.action}">${g.action === "accept" ? "Accepted" : g.action === "downweight" ? "Down-weighted" : g.action === "flag" ? "Flagged for review" : "Quarantined"}</span>` : '<span class="chip">Not scored</span>'}</td></tr>`;
    }).join("");
  }
  const netRO = new ResizeObserver(() => drawNet(lastRec)); netRO.observe($("net"));
  function building(x, y, label, sub, col, evil, w) {
    return `<g transform="translate(${x - 48},${y - 34})"><ellipse cx="48" cy="66" rx="50" ry="6" fill="var(--cont)"/>
      <rect x="0" y="12" width="96" height="52" rx="8" fill="var(--sf)" stroke="var(--line)" stroke-width="1.5"/>
      <rect x="30" y="0" width="36" height="22" rx="6" fill="var(--sf)" stroke="var(--line)" stroke-width="1.5"/>
      <path d="M48 5v12M42 11h12" stroke="#0F8B83" stroke-width="3" stroke-linecap="round"/>
      ${[0, 1, 2, 3].map(i => `<rect x="${12 + i * 20}" y="28" width="12" height="9" rx="2" fill="var(--pc)"/><rect x="${12 + i * 20}" y="44" width="12" height="9" rx="2" fill="var(--pc)"/>`).join("")}
      <rect x="0" y="58" width="96" height="6" rx="3" fill="${col}" opacity="${0.35 + 0.65 * w}"/>
      ${evil ? `<rect x="58" y="-10" width="56" height="18" rx="9" fill="var(--ink)"/><text x="86" y="3" text-anchor="middle" style="fill:var(--sf);font:600 11px 'Instrument Sans',sans-serif">attacker</text>` : ""}</g>
      <text x="${x}" y="${y + 50}" text-anchor="middle" style="fill:var(--ink);font:600 14px 'Instrument Sans',sans-serif">${esc(label)}</text>
      <text x="${x}" y="${y + 66}" text-anchor="middle" style="fill:var(--soft);font:12px 'Instrument Sans',sans-serif">${esc(sub)}</text>`;
  }
  function drawNet(rec) {
    const sv = $("net"); if (!sv.clientWidth) return;
    const NW = sv.clientWidth < 560 ? 470 : 720, cx = NW / 2, cy = 180, xl = NW < 720 ? 76 : 120;
    const POS = [[xl, 82], [NW - xl, 82], [xl, 278], [NW - xl, 278]], SPOS = [[cx, 42], [cx, 318]];
    sv.setAttribute("viewBox", `0 -16 ${NW} 416`);
    const d = rec ? $("defense").value : "trust", ids = rec ? rec.participants : [];
    let lines = "", pk = "", s = "";
    const one = (id, x, y) => {
      const on = ids.includes(id), a = rec?.actions?.[id], sig = rec?.signals?.[id], ev = rec?.events?.find(e => e.hid === id);
      const w = sig ? sig.weight : on ? 1 : 0.2, col = !rec || !on ? "var(--outl)" : a ? ACOL[a] : "var(--pri)";
      lines += `<line x1="${x}" y1="${y}" x2="${cx}" y2="${cy}" stroke="${col}" stroke-width="${1.5 + 5 * w}" stroke-linecap="round" ${on || !rec ? "" : 'stroke-dasharray="5 6"'} opacity="${on || !rec ? 0.85 : 0.5}"/>`;
      if (on && !reduce) pk += `<circle r="5" fill="${col}"><animate attributeName="cx" from="${x}" to="${cx}" dur="0.45s" fill="freeze"/><animate attributeName="cy" from="${y}" to="${cy}" dur="0.45s" fill="freeze"/><animate attributeName="opacity" values="1;1;0" dur="0.5s" fill="freeze"/></circle>`;
      const sub = ev ? ev.event : a ? `${a} · ${Math.round(sig.score * 100)}/100` : id >= 1000 ? "fake client" : on ? "submitted" : node(id);
      s += building(x, y, nameOf(id), sub, col, rec ? rec.evil.includes(id) : false, w);
    };
    POS.forEach((p, i) => one(i, ...p));
    ids.filter(i => i >= 1000).forEach((id, j) => one(id, ...SPOS[j]));
    const what = d === "secure_agg" ? "sees only the masked sum" : d.startsWith("trust") ? "scores every update" : d === "guard" ? "checks validation loss" : d === "fedavg" ? "averages updates" : "robust aggregation";
    sv.innerHTML = `${lines}${pk}<g transform="translate(${cx - 64},${cy - 28})"><rect width="128" height="56" rx="12" fill="var(--pri)"/><text x="64" y="25" text-anchor="middle" style="fill:var(--onpri);font:600 14px 'Instrument Sans',sans-serif">Coordinator</text><text x="64" y="42" text-anchor="middle" style="fill:var(--onpri);opacity:.85;font:11px 'Instrument Sans',sans-serif">${esc(what)}</text></g>${s}`;
    $("sNetNote").textContent = rec ? `Line width = weight given to each update in round ${rec.round}` : "Run the sandbox to animate";
  }

  // ======================================================= RESULTS
  const NICE = { fedavg: "FedAvg", fedprox: "FedProx", median: "Median", trimmed_mean: "Trimmed", clip_fedavg: "Clipping", trust: "Trust v2", trust_v1: "Trust v1", guard: "Guard", secure_agg: "Secure agg.",
    none: "No attack", poison: "Poisoning", noise: "Noise", labelflip: "Label flip", freerider: "Free-rider", sybil: "Sybils", dropout: "Dropout" };
  const nice = k => NICE[k] || k.replace(/_/g, " ");
  const embedded = document.getElementById("medfed-data");
  (embedded ? Promise.resolve(JSON.parse(embedded.textContent)) : fetch("data.json").then(r => r.json())).then(render).catch(err => {
    document.querySelectorAll(".view .head").forEach(h => h.insertAdjacentHTML("afterend", `<div class="result bad"><b>Results could not be loaded</b>${esc(err.message)}. Serve the web folder over HTTP (python -m http.server --directory web) or open web/dist/medfederate.html.</div>`));
  });

  function render(D) {
    if (D.meta?.disclaimer) $("disc").textContent = D.meta.disclaimer;
    const e1 = D.e1, e2 = D.e2, e3 = D.e3, e4 = D.e4, e7 = D.e7, e8 = D.e8, e9 = D.e9;
    const seeds = D.meta?.seeds?.length;
    // ------------------------------------------------ overview KPIs
    if (e1) {
      $("kAuc").textContent = f3(e1.methods.fedavg.auc[0]);
      $("kGain").textContent = `${sgn(e1.gain[0])} vs local`;
    }
    if (e8) {
      const vals = Object.values(e8.final), mx = Math.max(...vals.map(v => v.eps)), blocked = Object.keys(e8.first_block).length;
      $("kEps").textContent = `${f2(mx)} / ${f2(e8.limit)}`;
      $("kEpsSub").textContent = `Highest hospital after ${e8.rounds} rounds · ${blocked} blocked at the cap`;
      $("pbEps").textContent = `ε = ${f2(mx)}`; $("pbMax").textContent = `of ${f2(e8.limit)} max`;
      $("pbBar").style.width = Math.min(100, mx / e8.limit * 100) + "%";
      $("pbNote").textContent = `${pct(mx / e8.limit)} of the per-hospital budget spent by the highest hospital across ${e8.rounds} rounds (δ = ${fdelta(D.e2?.delta ?? 1e-5)}).`;
      $("pbRows").innerHTML = [["Secure aggregation", '<span style="color:var(--info)">Simulated</span>'], ["Noise multiplier (σ)", `<span class="mono">${f2(e8.sigma)}</span>`],
        ["Gradient clipping", `<span class="mono">${f2(e2?.clip ?? 1)} L2</span>`], ["Ledger persistence", e8.persisted ? '<span style="color:var(--ok)">Verified after restart</span>' : "—"]]
        .map(([a, b]) => `<div><span class="sub">${a}</span><span>${b}</span></div>`).join("");
    }
    if (e4) {
      const atks = e4.attacks.filter(a => a !== "none"), ok = atks.filter(a => e4.auc[a].trust >= 0.8), bad = atks.filter(a => e4.auc[a].fedavg < 0.6);
      $("kAtk").textContent = `${ok.length} / ${atks.length}`;
      $("kAtkSub").textContent = `FedAvg alone fails under ${bad.length} of them`;
      if (bad.length) { $("secCount").textContent = bad.length; $("secCount").hidden = false; }
    }
    if (D.e5 && e1) {
      const ser = [{ name: `Federated (${f3(D.e5.fedavg.at(-1))})`, color: C.pri, w: 2.5, area: true, endDot: true, pts: D.e5.fedavg.map((v, i) => [i + 1, v]) },
        { name: `Hospital alone, mean (${f3(D.e5.local.at(-1))})`, color: C.soft, dash: true, pts: D.e5.local.map((v, i) => [i + 1, v]) }];
      legend($("ovLegend"), ser);
      lineChart($("ovChart"), { series: ser, xname: "Round", xfmt: v => "R" + v, yTicks: 3 });
      $("ovSum").innerHTML = `<b>Summary:</b> federated training gained ${sgn(e1.gain[0])} ROC-AUC over single-hospital baselines after ${e1.rounds} rounds${seeds ? ` (mean of ${seeds} seeds)` : ""}, with zero patient records transferred. The gain is small on this synthetic data and is reported as measured.`;
    }
    if (e1) {
      $("ovHosp").innerHTML = NAMES.map((n, i) => {
        const o = e1.own[n] || {}, dr = e7?.drift?.[n], high = dr && Object.values(dr).some(v => v[1] === "significant" || v[1] === "high"), blocked = e8?.first_block?.[n];
        return `<tr><td>${esc(n)}<small>${node(i)} · ${esc(DESC[i].split(" · ")[0])}</small></td><td>${high ? `<span class="chip warn">${ms("warning")}Drift advisory</span>` : `<span class="chip ok">${ms("check_circle")}Connected</span>`}</td><td class="n">${f3(o.local)}</td><td class="n">${f3(o.fedavg)}</td><td class="n">${e8 ? f2(e8.final[n]?.eps) : "—"}${blocked ? `<small>blocked r${blocked}</small>` : ""}</td></tr>`;
      }).join("");
    }
    const evs = [];
    if (e4?.auc.poison) evs.push(["warn", "warning", `Poisoning breaks plain averaging`, `FedAvg ROC-AUC ${f3(e4.auc.poison.fedavg)} → trust v2 keeps ${f3(e4.auc.poison.trust)}`]);
    if (e4?.trust?.sybil?.trust) evs.push(["ok", "verified_user", `Sybils caught by trust v2`, `${pct(e4.trust.sybil.trust.det)} detected (v1: ${pct(e4.trust.sybil.trust_v1?.det)})`]);
    if (e3?.["dp_sigma_1.1"]) evs.push(["ok", "check_circle", `Membership-inference audit`, `Attack AUC ${f3(e3["dp_sigma_1.1"].auc[0])} with DP vs ${f3(e3.no_dp.auc[0])} without`]);
    if (e9) evs.push(["info", "history", `Validation guard rejected ${e9.rejected} poisoned rounds`, `Registry rollback restores ${e9.rolled_to}`]);
    $("ovEvents").innerHTML = evs.map(([c, i, t, s]) => `<div class="ev ${c}">${ms(i)}<div>${esc(t)}<small>${esc(s)}</small></div></div>`).join("");
    const EXP = [["E1", "Local vs federated vs centralised"], ["E2", "Privacy–utility sweep"], ["E3", "Membership inference"], ["E4", "Attack × defence matrix"], ["E4B", "Trust held-out check"], ["E5", "Convergence"], ["E6", "Communication & scale"],
      ["E7", "Clinical consensus & drift"], ["E8", "Privacy ledger"], ["E9", "Rollback & passport"], ["E10", "Calibration"], ["E11", "Client selection"]];
    const T = D.meta?.timings || {};
    const exRows = EXP.filter(([k]) => T[k] != null).map(([k, n]) => `<div><span><b>${k}</b> · ${esc(n)}<small>${seeds ? `${seeds} seeds · ` : ""}${f2(T[k])} s</small></span><span class="chip ok">Completed</span></div>`);
    $("ovExps").innerHTML = exRows.slice(0, 5).join("") + `<div><span class="sub">+ ${exRows.length - 5} more experiments</span><a class="sub" href="#about">See all</a></div>`;
    $("aboutRuns").innerHTML = exRows.join("") + (D.dist ? `<div><span><b>HTTP</b> · Hospitals as web services<small>${D.dist.nodes} processes · ${D.dist.rounds} rounds</small></span><span class="chip ok">Completed</span></div>` : "") + (D.flower ? `<div><span><b>Flower</b> · Flower + Opacus port<small>gRPC transport, PyTorch</small></span><span class="chip ok">Completed</span></div>` : "");

    // ------------------------------------------------ network
    $("hospCards").innerHTML = NAMES.map((n, i) => {
      const o = e1?.own[n] || {}, gain = o.fedavg - o.local;
      return `<div class="card"><div class="ch"><div><h3>${esc(n)}</h3><p class="sub mono">${node(i)}</p></div><span class="ms" aria-hidden="true">domain</span></div><p class="sub">${esc(DESC[i])}</p>
        <div class="rows"><div><span class="sub">AUC alone</span><span class="mono">${f3(o.local)}</span></div><div><span class="sub">AUC federated</span><span class="mono" style="color:var(--ok)">${f3(o.fedavg)}</span></div>
        <div><span class="sub">Gain</span><span class="mono">${isNaN(gain) ? "—" : sgn(gain)}</span></div><div><span class="sub">ε in ledger demo</span><span class="mono">${e8 ? f2(e8.final[n]?.eps) : "—"}</span></div></div></div>`;
    }).join("");
    if (e7) {
      const feats = [...new Set(Object.values(e7.drift).flatMap(o => Object.keys(o)))];
      $("driftTable").innerHTML = `<thead><tr><th>Hospital</th>${feats.map(f => `<th class="n">${esc(f.replace(/_/g, " "))}</th>`).join("")}</tr></thead><tbody>` +
        Object.entries(e7.drift).map(([h, o]) => `<tr><td>${esc(h)}</td>${feats.map(f => { const v = o[f]; return `<td class="n">${v ? `${f3(v[0])} <span class="chip ${v[1] === "significant" || v[1] === "high" ? "err" : v[1] === "moderate" ? "warn" : "ok"}">${esc(v[1] || "")}</span>` : "—"}</td>`; }).join("")}</tr>`).join("") + "</tbody>";
    }
    const cards = [];
    if (D.dist) cards.push(["dns", "Hospitals as web services", f3(D.dist.auc), `ROC-AUC · ${D.dist.nodes} processes · ${D.dist.mb} MB over HTTP`, "Each hospital is its own FastAPI service with its own rows and privacy ledger."]);
    if (D.flower) { const dp = Object.values(D.flower).find(v => v.eps_opacus != null); cards.push(["hub", "Flower + Opacus port", f3(D.flower.trust?.auc ?? D.flower.fedavg?.auc), dp ? `ROC-AUC · Opacus ε ${f2(dp.eps_opacus)} vs ours ${f2(dp.eps_medfed)}` : "ROC-AUC", "Same trust and aggregation code over Flower's gRPC transport with Opacus DP-SGD."]); }
    if (D.e6) cards.push(["compress", "Compressed updates", pct(D.e6.save), `less traffic · AUC change ${sgn(D.e6.auc_change)}`, `8-bit quantisation: ${D.e6.mb32} → ${D.e6.mb8} MB per run.`]);
    cards.push(["deployed_code", "Docker Compose", "7", "containers", "One per hospital on an internal network, plus coordinator, API and dashboard."]);
    $("deploy").innerHTML = cards.map(([i, t, n, s, p]) => `<div class="card"><div class="ch"><h3>${esc(t)}</h3><span class="ms" aria-hidden="true">${i}</span></div><div class="kv mono">${esc(n)}</div><p class="sub">${esc(s)}</p><p>${esc(p)}</p></div>`).join("");

    // ------------------------------------------------ privacy
    if (e8) {
      const mx = Math.max(...Object.values(e8.final).map(v => v.eps));
      $("pEps").textContent = `${f2(mx)} / ${f2(e8.limit)}`;
      $("pEpsSub").textContent = `${f2(e8.limit - mx)} ε left for the highest hospital`;
      $("pSigma").textContent = f2(e8.sigma);
      $("pLedSub").textContent = `Ledger demo: σ ${e8.sigma}, ${e8.rounds} rounds, warning at ${pct(e8.warn)} of the cap`;
      $("pCap").textContent = `Configured cap: ε = ${f2(e8.limit)}`;
      $("pLedger").innerHTML = e8.names.map((n, i) => { const v = e8.final[n], b = e8.first_block[n];
        return `<tr><td>${esc(n)}<small>${node(i)}</small></td><td class="n">${f2(v.eps)}</td><td class="n">${f2(v.remaining)} (${pct(v.remaining / e8.limit)})</td><td>${b ? `<span class="chip err">Blocked from round ${b}</span>` : v.state === "warning" ? '<span class="chip warn">Near cap</span>' : '<span class="chip ok">Within cap</span>'}</td></tr>`; }).join("");
      const ser = e8.names.map((n, i) => ({ name: n, color: [C.pri, C.info, C.s3, C.s2][i], pts: e8.eps[n].map((v, r) => [r + 1, v]) }));
      legend($("ledLegend"), ser);
      lineChart($("ledgerChart"), { series: ser, xname: "Round", yMin: 0, yMax: e8.limit * 1.1, hlines: [{ y: e8.limit, label: `budget ε ${e8.limit}`, color: "var(--err)" }, { y: e8.limit * e8.warn, label: `warning ${pct(e8.warn)}` }], vlines: e8.reload_round ? [{ x: e8.reload_round, label: "restart" }] : [] });
      const fb = Object.entries(e8.first_block);
      $("ledgerNote").textContent = `${fb.length ? fb.map(([h, r]) => `${h} blocked from round ${r}`).join(", ") + ". " : ""}${e8.persisted ? `Process restarted at round ${e8.reload_round}; every ε reloaded exactly.` : ""}`;
    }
    if (e2) {
      $("pDelta").textContent = fdelta(e2.delta); $("pClip").textContent = f2(e2.clip ?? 1);
      const ex = e2.sweep.map(r => r.eps_max), Rs = [...new Set(e2.sweep.map(r => r.rounds))];
      const ser = Rs.map((R, i) => ({ name: `${R} rounds`, line: true, dots: true, labels: i === Rs.length - 1, color: i ? C.pri : C.info, dash: !i,
        pts: e2.sweep.filter(r => r.rounds === R).sort((a, b) => a.eps_max - b.eps_max).map(r => [r.eps_max, r.auc, `σ${r.sigma}`]) }));
      ser.push({ name: `No DP (${e2.nonprivate_rounds} rounds)`, color: C.soft, dash: true, pts: [] });
      legend($("puLegend"), ser);
      lineChart($("puChart"), { series: ser, logx: true, xMin: Math.min(...ex) * 0.8, xMax: Math.max(...ex) * 1.25, xname: "ε", yTicks: 3,
        yMin: Math.floor((Math.min(...e2.sweep.map(r => r.auc)) - 0.03) * 100) / 100, yMax: Math.ceil((Math.max(e2.nonprivate[0], ...e2.sweep.map(r => r.auc)) + 0.01) * 100) / 100,
        hlines: [{ y: e2.nonprivate[0], label: `no DP ${f3(e2.nonprivate[0])}` }] });
      $("tuner").min = Math.max(0.5, Math.floor(Math.min(...ex) * 0.6)); $("tuner").max = Math.ceil(Math.max(...ex) * 1.1);
      const tune = () => {
        const lim = +$("tuner").value; $("tunerV").textContent = lim.toFixed(1);
        const ok = e2.sweep.filter(r => r.eps_max <= lim).sort((a, b) => b.auc - a.auc || a.eps_max - b.eps_max);
        $("tunerOut").innerHTML = ok.length ? `<b>Auto-tuner recommends σ ${ok[0].sigma}, ${ok[0].rounds} rounds:</b> ROC-AUC ${f3(ok[0].auc)} with ε at most ${f2(ok[0].eps_max)} (${sgn(ok[0].auc - e2.nonprivate[0])} vs no DP). Only measured settings are recommended.`
          : `<b>No measured setting stays under ε ${lim.toFixed(1)}.</b> The smallest measured is ${f2(Math.min(...ex))}; measure larger σ or fewer rounds.`;
      };
      $("tuner").addEventListener("input", tune); tune();
    }
    const PROT = [["DP-SGD + RDP accountant", "Per-example clipping, Gaussian noise, Poisson sampling", "ok", "Active"], ["Per-hospital privacy ledger", "Blocks a hospital before it exceeds its ε budget", "ok", e8?.persisted ? "Active · persisted" : "Active"],
      ["Secure aggregation", "Pairwise masks; no key agreement or dropout recovery", "info", "Simulated"], ["Hospital nodes over HTTP", "Separate processes; rows never returned", "ok", D.dist ? "Demonstrated" : "Built"],
      ["Transport encryption (TLS)", "Plain HTTP inside the demo network", "warn", "Not configured"], ["Hardware enclave (TEE)", "No attestation", "warn", "Not built"]];
    $("pProt").innerHTML = PROT.map(([t, s, c, l]) => `<div><span>${esc(t)}<small>${esc(s)}</small></span><span class="chip ${c}">${ms(c === "ok" ? "check_circle" : c === "info" ? "info" : "warning")}${esc(l)}</span></div>`).join("");
    if (e3) {
      const L = { no_dp: "Federated, no DP", "dp_sigma_1.1": "Federated + DP σ 1.1", "dp_sigma_2.0": "Federated + DP σ 2.0", local_only: "One hospital alone" };
      $("miaBars").innerHTML = bars(Object.entries(L).filter(([k]) => e3[k]).map(([k, n]) => ({ label: n, v: e3[k].auc[0], cls: k.startsWith("dp") ? "em" : "pk" })), 0.45, 0.75);
      const nd = e3.no_dp, dp = e3["dp_sigma_1.1"];
      $("miaNote").textContent = `Bars start at 0.45. Above chance in ${nd.sig} of ${nd.n} seeds without DP and ${dp?.sig ?? "—"} of ${dp?.n ?? "—"} with DP. The audit uses small, over-trained models and a deliberately large ε (${dp?.eps ? f2(dp.eps[0]) : "—"}) to give the attack a chance.`;
      $("sMia").textContent = f3(dp?.auc[0]); $("sMiaSub").textContent = `Attack AUC with DP (${f3(nd.auc[0])} without); 0.5 = guessing`;
    }
    // ------------------------------------------------ security
    if (e4) {
      const defs = e4.defenses;
      const cell = v => v < 0.6 ? "background:var(--ec);color:var(--onec)" : `background:color-mix(in srgb,var(--pri) ${Math.round(8 + 30 * Math.max(0, Math.min(1, (v - 0.8) / 0.09)))}%,transparent)`;
      $("heat").innerHTML = `<thead><tr><th>Attack ↓ · Defence →</th>${defs.map(d => `<th>${esc(nice(d))}</th>`).join("")}</tr></thead><tbody>` +
        e4.attacks.map(a => `<tr><td>${esc(nice(a))}</td>${defs.map(d => { const v = e4.auc[a][d]; return `<td style="${cell(v)}" title="${esc(nice(a))} × ${esc(nice(d))}: ROC-AUC ${f3(v)}">${f3(v)}</td>`; }).join("")}</tr>`).join("") + "</tbody>";
      const p = e4.auc.poison;
      if (p) { $("sPois").textContent = f3(p.fedavg); $("sPoisSub").textContent = `ROC-AUC under poisoning; trust v2 keeps ${f3(p.trust)}`; }
      const tr = Object.entries(e4.trust).filter(([, v]) => v.trust && v.trust_v1);
      const nn = e4.trust.none;
      if (nn) { $("sFp").textContent = pct(nn.trust.dw); $("sFpSub").textContent = `Honest updates down-weighted with no attack (v1: ${pct(nn.trust_v1.dw)})`; $("sAgg").textContent = `Catches sybils ${pct(e4.trust.sybil?.trust?.det)} · clipping on every update`; }
      $("dwBars").innerHTML = tr.flatMap(([a, v]) => [{ label: `${nice(a)} · v1`, v: v.trust_v1.dw, text: pct(v.trust_v1.dw), cls: "pk" }, { label: `${nice(a)} · v2`, v: v.trust.dw, text: pct(v.trust.dw), cls: "em" }]).map(r => bars([r], 0, 1)).join("");
      $("detBars").innerHTML = tr.filter(([, v]) => v.trust.det != null).flatMap(([a, v]) => [{ label: `${nice(a)} · v1`, v: v.trust_v1.det, text: pct(v.trust_v1.det), cls: "pk" }, { label: `${nice(a)} · v2`, v: v.trust.det, text: pct(v.trust.det), cls: "em" }]).map(r => bars([r], 0, 1)).join("");
    }
    if (D.e4b) {
      $("holdTitle").textContent = `Held-out check on unseen seeds (${D.e4b.seeds.join(", ")})`;
      $("holdTable").tBodies[0].innerHTML = D.e4b.rows.map(r => `<tr><td>${esc(nice(r.attack))}</td><td>${esc(r.v)}</td><td class="n">${r.det == null ? "—" : pct(r.det)}</td><td class="n">${pct(r.dw)}</td><td class="n">${f3(r.auc)}</td></tr>`).join("");
    }
    // ------------------------------------------------ analytics
    if (e1) {
      $("anLead").textContent = `Federated ROC-AUC ${f3(e1.methods.fedavg.auc[0])} vs ${f3(e1.methods.local_mean.auc[0])} for the average hospital alone${seeds ? `, mean of ${seeds} seeds` : ""}.`;
      const order = ["local:CityCare", "local:RuralHealth", "local:HeartFirst", "local:MediPlus", "fedavg", "fedprox", "centralized_reference"];
      const lab = k => k.startsWith("local:") ? k.slice(6) + " alone" : k === "centralized_reference" ? "Centralised (reference)" : nice(k);
      const rows = order.filter(k => e1.methods[k]).map(k => ({ label: lab(k), v: e1.methods[k].auc[0], cls: k.startsWith("fed") ? "em" : k.startsWith("cent") ? "pk" : "" }));
      $("methodBars").innerHTML = bars(rows, 0.8, Math.max(...rows.map(r => r.v)) + 0.01);
      $("ownTable").innerHTML = Object.entries(e1.own).map(([h, v]) => `<tr><td>${esc(h)}</td><td class="n">${f3(v.local)}</td><td class="n" style="color:var(--ok)">${f3(v.fedavg)}</td><td class="n">${f3(v.personalized)}</td></tr>`).join("");
    }
    if (D.e5) {
      const M = { fedavg: [C.pri, "FedAvg"], local: [C.soft, "Alone (mean)"], "dp_sigma_1.5": [C.info, "FedAvg + DP σ1.5"], fedavg_under_poison: [C.err, "FedAvg, poisoned"], trust_under_poison: [C.s3, "Trust v2, poisoned"] };
      const ser = Object.entries(M).filter(([k]) => D.e5[k]).map(([k, [c, n]]) => ({ name: n, color: c, dash: k === "local", pts: D.e5[k].map((v, i) => [i + 1, v]) }));
      legend($("convLegend"), ser); lineChart($("convChart"), { series: ser, xname: "Round", yTicks: 4 });
    }
    if (D.e10) {
      const M = { fedavg: [C.pri, "FedAvg"], local_only: [C.soft, "Alone"], "dp_sigma_1.5": [C.err, "DP σ 1.5"], personalized: [C.info, "Fine-tuned"] };
      const ser = Object.entries(M).filter(([k]) => D.e10[k]).map(([k, [c, n]]) => ({ name: `${n} · ECE ${f3(D.e10[k].ece[0])}`, color: c, pts: D.e10[k].x.map((x, i) => [x, D.e10[k].y[i]]).filter(p => p[0] != null && p[1] != null) }));
      legend($("calLegend"), ser);
      lineChart($("calChart"), { series: ser, diag: true, xMin: 0, xMax: 1, yMin: 0, yMax: 1, xname: "Predicted" });
      $("calNote").textContent = "ECE = expected calibration error (lower is better). DP noise hurts calibration more than accuracy.";
    }
    if (D.e11) {
      const a = D.e11.random, b = D.e11.representation, c = D.e11.cfg;
      $("selSub").textContent = `${c.k} of ${c.hospitals} hospitals per round for ${c.rounds} rounds, picked to mirror the network's age mix (noisy histograms) vs at random.`;
      $("selBox").innerHTML = `<div class="bars">${bars([{ label: "Cohort distance · random", v: a.js[0], text: a.js[0].toFixed(4), cls: "pk" }, { label: "Cohort distance · repr.", v: b.js[0], text: b.js[0].toFixed(4), cls: "em" }], 0, a.js[0] * 1.1)}
        ${bars([{ label: "ROC-AUC · random", v: a.auc[0] }, { label: "ROC-AUC · repr.", v: b.auc[0], cls: "em" }, { label: "Worst hospital · random", v: a.worst[0] }, { label: "Worst hospital · repr.", v: b.worst[0], cls: "em" }], 0.75, 0.9)}</div>
        <div class="sum" style="margin-top:12px"><b>Finding:</b> cohorts ${Math.round(a.js[0] / b.js[0])}× closer to the network (JS divergence), but no accuracy gain on this data.</div>`;
    }
    if (D.e6) {
      $("commSub").textContent = `8-bit updates cut traffic ${pct(D.e6.save)} (${D.e6.mb32} → ${D.e6.mb8} MB) with ROC-AUC change ${sgn(D.e6.auc_change)}.`;
      $("scaleTable").innerHTML = D.e6.scale.map(x => `<tr><td>${x.k}</td><td>${x.secure ? '<span class="chip info">on</span>' : '<span class="chip">off</span>'}</td><td class="n">${f3(x.mb)}</td><td class="n">${f3(x.auc)}</td></tr>`).join("");
    }
    // ------------------------------------------------ consensus
    if (e7) {
      $("conDisc").textContent = e7.disclaimer;
      $("cImp").textContent = `${e7.improved} / ${e7.n}`;
      $("cReg").textContent = e7.rows.filter(r => r.reg).length;
      $("cDis").textContent = e7.answers.any_population_disadvantaged ? "Yes" : "None";
      $("cVer").textContent = e7.answers.suitable_for_further_evaluation ? "Suitable for further evaluation" : "Not ready";
      $("cVer").style.color = e7.answers.suitable_for_further_evaluation ? "var(--ok)" : "var(--warn)";
      $("conTable").innerHTML = e7.rows.map(r => `<tr><td>${esc(r.h)}</td><td class="n">${f3(r.local)}</td><td class="n" style="color:var(--ok)">${f3(r.fed)}</td><td class="n">${sgn(r.drecall)}</td><td>${r.reg ? '<span class="chip err">Yes</span>' : '<span class="chip ok">No</span>'}</td></tr>`).join("");
      const top = e7.importance.slice(0, 10), mx = Math.max(...top.map(t => t[1]));
      $("impBars").innerHTML = bars(top.map(([k, v]) => ({ label: k.replace(/_/g, " "), v, text: v.toFixed(3), cls: "em" })), 0, mx * 1.05);
    }
    // ------------------------------------------------ governance
    if (e9) {
      const ser = [{ name: "No guard", color: C.err, pts: e9.noguard.map((v, i) => [i + 1, v]) }, { name: "With validation guard", color: C.pri, w: 2.5, pts: e9.guard.map((v, i) => [i + 1, v]) }];
      legend($("govLegend"), ser);
      lineChart($("govChart"), { series: ser, vlines: [{ x: e9.start, label: "attack starts" }], xname: "Round", yMin: 0, yMax: 1 });
      $("govNote").textContent = `Without the guard, ${e9.flagged} model versions are flagged afterwards and the registry rolls back to ${e9.rolled_to} (ROC-AUC ${f3(e9.after_rollback)}). With it, ${e9.rejected} poisoned rounds are rejected before release.`;
      const V = { genuine: "Genuine passport", tampered_metrics: "Metrics edited after signing", modified_weights: "Weights swapped" };
      const chip = (ok, y, n) => `<span class="chip ${ok ? "ok" : "err"}">${ms(ok ? "check_circle" : "cancel")}${ok ? y : n}</span>`;
      $("passport").innerHTML = Object.entries(V).filter(([k]) => e9.verify[k]).map(([k, n]) => `<tr><td>${esc(n)}</td><td>${chip(e9.verify[k].signature_valid, "Valid", "Invalid")}</td><td>${chip(e9.verify[k].artifact_matches, "Yes", "No")}</td></tr>`).join("");
      const pp = e9.passport;
      $("ppRows").innerHTML = [["Model version", esc(pp.model_version || "—")], ["Approval status", `<span class="chip warn">${esc((pp.approval_status || "").replace(/_/g, " "))}</span>`], ["Weights SHA-256", `<span class="mono">${esc((pp.artifact_sha256 || "").slice(0, 16))}…</span>`], ["Intended use", esc(pp.intended_use || "")]]
        .map(([a, b]) => `<div><span class="sub">${a}</span><span style="text-align:right">${b}</span></div>`).join("");
      $("passportJson").textContent = JSON.stringify(pp, null, 2);
    }
  }

  // copy buttons
  document.querySelectorAll("[data-copy]").forEach(b => b.onclick = async () => {
    const t = b.lastChild;
    try { await navigator.clipboard.writeText($(b.dataset.copy).textContent); t.textContent = "Copied"; } catch { t.textContent = "Select and copy"; }
    setTimeout(() => t.textContent = "Copy", 1600);
  });
  // ======================================================= GUIDED DEMO
  // A self-running tour for presenting. Captions read their numbers from the page
  // (which comes from results/*.json or the live simulator) — nothing is hardcoded.
  const txt = id => ($(id)?.textContent || "").trim().replace(/\s+/g, " ");
  const subOf = id => ($(id)?.closest(".card")?.querySelector(".sub")?.textContent || "").trim();
  const cardOf = id => $(id)?.closest(".card") || $(id);
  const wait = ms => new Promise(r => setTimeout(r, ms));
  const simDone = () => /Complete/.test(txt("simState"));
  function simRun(cfg) {
    return async tok => {
      Object.entries(cfg).forEach(([k, v]) => { $(k).value = v; });
      $("simStart").click();
      while (tok === dTok && !simDone()) await wait(300);
    };
  }
  const DEMO = [
    { view: "overview", sel: () => $("kAuc").closest(".kpis") || cardOf("kAuc"), title: "One model, four hospitals, zero shared records",
      text: () => `Four simulated hospitals train one heart-disease risk model together. Only model updates leave each hospital, never patient rows. The shared model reaches ROC-AUC ${txt("kAuc")} (${txt("kGain")}). Privacy budget used: ${txt("kEps")}. Attacks contained: ${txt("kAtk")}.` },
    { view: "network", sel: () => $("hospCards"), title: "Every hospital is different",
      text: () => "Urban, rural, cardiac-referral and mixed populations: the data is deliberately non-IID. Drift is measured on noisy histograms only, so even this comparison shares no rows." },
    { view: "simulation", sel: () => cardOf("stage"), title: "Watch one federated round",
      text: () => "The coordinator broadcasts the model. Each hospital trains locally (its patient dots never leave the box), sends back only its update, and the coordinator averages the updates into a new global model.",
      run: simRun({ simAgg: "fedavg", simAttack: "none", simDp: "0", simRounds: "2", simSpeed: "1" }),
      after: () => `Two honest rounds: ROC-AUC ${txt("simAucV")}. Now let's attack it.` },
    { view: "simulation", sel: () => cardOf("stage"), title: "Attack: a poisoned hospital vs plain FedAvg",
      text: () => "MediPlus is compromised and sends a poisoned update. Look at the size of its dot. Plain FedAvg has no checks, so it averages the poison straight in.",
      run: simRun({ simAgg: "fedavg", simAttack: "poison", simDp: "0", simRounds: "4", simSpeed: "4" }),
      after: () => `FedAvg under attack ends at ROC-AUC ${txt("simAucV")}. The shared model is broken for all four hospitals.` },
    { view: "simulation", sel: () => cardOf("stage"), title: "Same attack, with the trust engine",
      text: () => "The trust engine scores every update on four signals (well-formed, consistent, sensible size, reliable over time) and down-weights, flags or quarantines it.",
      run: simRun({ simAgg: "trust", simAttack: "poison", simDp: "0", simRounds: "4", simSpeed: "2" }),
      after: () => `With the trust engine: ROC-AUC ${txt("simAucV")}. MediPlus was flagged and its influence shrank. A trust score is a signal for review, not proof of malice.` },
    { view: "simulation", sel: () => cardOf("stage"), title: "Add differential privacy",
      text: () => "With DP-SGD, each patient's gradient is clipped and Gaussian noise is added before the update leaves the hospital, so no single record stands out. The cost is tracked as ε.",
      run: simRun({ simAgg: "trust", simAttack: "none", simDp: "1.5", simRounds: "2", simSpeed: "2" }),
      after: () => `Still ROC-AUC ${txt("simAucV")} with noise on. Every step's privacy cost goes into a per-hospital ledger.` },
    { view: "privacy", sel: () => cardOf("ledgerChart"), title: "Privacy budget intelligence",
      text: () => `Each hospital has an ε budget. The ledger warns near the cap and blocks a hospital before a round would push it over. ${subOf("ledgerChart")}` },
    { view: "privacy", sel: () => cardOf("miaBars"), title: "Does it really protect patients?",
      text: () => "A membership-inference attack tries to tell who was in the training data; 0.5 means pure guessing. We measure it with and without DP instead of just claiming privacy." },
    { view: "security", sel: () => cardOf("heat"), title: "Every attack against every defence",
      text: () => "Poisoning, label flipping, free-riding, sybils and dropout, each tested against every defence over several seeds. Secure aggregation hides individual updates, so it can't spot a bad one. That's a real design tension, and we show it." },
    { view: "analytics", sel: () => cardOf("methodBars"), title: "Does federation help?",
      text: () => `${txt("anLead")} The gain is small on this synthetic data, and we report it as measured rather than inflating it.` },
    { view: "consensus", sel: () => cardOf("cVer"), title: "Federated clinical consensus",
      text: () => `Per-hospital regressions and age-group disparity are checked using shared aggregates only. Verdict: ${txt("cVer")}. This verdict changes between random seeds, and we say so. Decision support only, not a diagnosis.` },
    { view: "governance", sel: () => cardOf("ppRows"), title: "Governance: guard, rollback, signed passport",
      text: () => "A validation guard rejects rounds that hurt the model and rolls back. Every release gets an HMAC-signed Model Passport. Edit the metrics or swap the weights, and verification fails." },
    { view: "about", sel: () => document.querySelector("#v-about .lim")?.closest(".card"), title: "Honest limits, and thank you",
      text: () => "Synthetic data, simulated hospitals, simulated secure aggregation, large privacy budgets and a small federated gain, all stated up front. Everything you saw is computed: from the measured results or live in your browser." },
  ];
  let dIdx = -1, dPlay = true, dTimer = 0, dTok = 0, dHl = null;
  function dRender(text) {
    $("demoStep").textContent = `${dIdx + 1} / ${DEMO.length}`;
    $("demoTitle").textContent = DEMO[dIdx].title;
    $("demoText").textContent = text;
    $("demoBar").style.width = ((dIdx + 1) / DEMO.length * 100) + "%";
    $("demoPrev").disabled = dIdx === 0;
    $("demoNextT").textContent = dIdx === DEMO.length - 1 ? "Finish" : "Next";
    $("demoPlayI").textContent = dPlay ? "pause" : "play_arrow";
    $("demoPlayT").textContent = dPlay ? "Pause" : "Auto-play";
  }
  const readTime = s => Math.min(16000, Math.max(7000, s.length * 55));
  function dSchedule(ms) { clearTimeout(dTimer); if (dPlay) dTimer = setTimeout(dNext, ms); }
  async function dGo(i) {
    const tok = ++dTok; clearTimeout(dTimer);
    if (DEMO[dIdx]?.run && !simDone() && txt("simState") !== "Idle") $("simReset").click();
    dIdx = i; const st = DEMO[i];
    if (location.hash.slice(1) !== st.view) location.hash = st.view;
    await wait(450); if (tok !== dTok) return;
    dHl?.classList.remove("demo-hl");
    dHl = st.sel(); if (dHl) { dHl.classList.add("demo-hl"); dHl.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "center" }); }
    const t = st.text(); dRender(t);
    if (st.run) {
      await st.run(tok); if (tok !== dTok) return;
      const a = st.after(); dRender(a); dSchedule(readTime(a));
    } else dSchedule(readTime(t));
  }
  function dNext() { if (dIdx < DEMO.length - 1) dGo(dIdx + 1); else dExit(); }
  function dStart() {
    if (SOLO) return;
    dPlay = true; $("demo").hidden = false; document.body.classList.add("demo"); dGo(0);
  }
  function dExit() {
    dTok++; clearTimeout(dTimer); dHl?.classList.remove("demo-hl"); dHl = null; dIdx = -1;
    $("demo").hidden = true; document.body.classList.remove("demo");
  }
  $("demoBtn").onclick = dStart; $("ovDemo").onclick = dStart;
  $("demoX").onclick = dExit;
  $("demoNext").onclick = dNext;
  $("demoPrev").onclick = () => dIdx > 0 && dGo(dIdx - 1);
  $("demoPlay").onclick = () => {
    dPlay = !dPlay; $("demoPlayI").textContent = dPlay ? "pause" : "play_arrow"; $("demoPlayT").textContent = dPlay ? "Pause" : "Auto-play";
    const st = DEMO[dIdx], running = st?.run && !simDone();
    if (running && ((dPlay && /Paused/.test(txt("simState"))) || (!dPlay && /Active/.test(txt("simState"))))) $("simPause").click();
    if (dPlay && !running) dSchedule(3000); else if (!dPlay) clearTimeout(dTimer);
  };
  addEventListener("keydown", e => {
    if ($("demo").hidden || /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
    if (e.key === "Escape") dExit();
    else if (e.key === "ArrowRight") dNext();
    else if (e.key === "ArrowLeft" && dIdx > 0) dGo(dIdx - 1);
  });
  if (new URLSearchParams(location.search).has("demo")) setTimeout(dStart, 600);

  route();
}
