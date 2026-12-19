/* MedFederate website: live lab (uses sim.js) + results sections (from data.json,
 * which web/build_data.py builds from results/*.json — no hand-typed metrics). */
{
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  const f3 = x => (x == null || Number.isNaN(x)) ? "—" : Number(x).toFixed(3);
  const f2 = x => (x == null || Number.isNaN(x)) ? "—" : Number(x).toFixed(2);
  const pct = x => x == null ? "—" : Math.round(x * 100) + "%";
  const NAMES = ["CityCare", "RuralHealth", "HeartFirst", "MediPlus"];
  const nameOf = id => id >= 1000 ? `Sybil ${id - 999}` : NAMES[id];
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const COL = { ink: "var(--ink)", em: "var(--em)", pk: "var(--pinkink)", or: "#e8590c", bl: "#3b6fd8", soft: "var(--soft)" };
  const ACOL = { accept: "var(--ok)", downweight: "var(--dw)", flag: "var(--flag)", quarantine: "var(--bad)" };

  // ------------------------------------------------------------ line chart
  const tip = document.createElement("div");
  tip.style.cssText = "position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:6px 9px;border-radius:5px;font-size:13px;line-height:1.35;display:none;z-index:9;max-width:260px";
  document.body.appendChild(tip);
  const charts = new Map();
  const chartRO = new ResizeObserver(es => es.forEach(e => charts.has(e.target) && drawLine(e.target)));
  function lineChart(svg, cfg) { charts.set(svg, cfg); drawLine(svg); chartRO.observe(svg); }
  function drawLine(svg) {
    const c = charts.get(svg), W = svg.clientWidth || 600, Hh = +svg.getAttribute("height") || 240;
    if (!c) return;
    const m = { l: 44, r: c.rightPad ?? 120, t: 12, b: 34 }, iw = Math.max(60, W - m.l - m.r), ih = Hh - m.t - m.b;
    const pts = c.series.flatMap(s => s.pts.filter(p => p[1] != null));
    const xs = pts.map(p => p[0]), logx = !!c.logx;
    let x0 = c.xMin ?? Math.min(...xs), x1 = c.xMax ?? Math.max(...xs);
    let y0 = c.yMin ?? Math.min(...pts.map(p => p[1])), y1 = c.yMax ?? Math.max(...pts.map(p => p[1]));
    if (x1 === x0) x1 = x0 + 1; if (y1 === y0) y1 = y0 + 0.01;
    const tx = v => logx ? Math.log(v) : v;
    const X = v => m.l + (tx(v) - tx(x0)) / (tx(x1) - tx(x0)) * iw, Y = v => m.t + (1 - (v - y0) / (y1 - y0)) * ih;
    let s = `<g stroke="var(--rule)" stroke-width="1">`;
    const yt = ticks(y0, y1, 4), xt = logx ? [1, 2, 5, 10, 20, 50, 100, 200, 500].filter(v => v >= x0 && v <= x1) : ticks(x0, x1, 6);
    yt.forEach(v => s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${Y(v)}" y2="${Y(v)}"/>`);
    s += `</g>`;
    yt.forEach(v => s += `<text x="${m.l - 6}" y="${Y(v) + 4}" text-anchor="end">${+v.toFixed(3)}</text>`);
    xt.forEach(v => s += `<text x="${X(v)}" y="${m.t + ih + 18}" text-anchor="middle">${+v.toFixed(2)}</text>`);
    s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${m.t + ih}" y2="${m.t + ih}" stroke="var(--soft)"/>`;
    if (c.xlab) s += `<text x="${m.l + iw}" y="${Hh - 2}" text-anchor="end">${esc(c.xlab)}</text>`;
    (c.hlines || []).forEach(h => { if (h.y < y0 || h.y > y1) return;
      s += `<line x1="${m.l}" x2="${m.l + iw}" y1="${Y(h.y)}" y2="${Y(h.y)}" stroke="${h.color || COL.soft}" stroke-dasharray="4 4" stroke-width="1.5"/><text x="${m.l + 4}" y="${Y(h.y) - 5}">${esc(h.label)}</text>`; });
    (c.vlines || []).forEach(h => s += `<line x1="${X(h.x)}" x2="${X(h.x)}" y1="${m.t}" y2="${m.t + ih}" stroke="var(--soft)" stroke-dasharray="3 4"/><text x="${X(h.x) + 4}" y="${m.t + 12}">${esc(h.label)}</text>`);
    if (c.diag) s += `<line x1="${X(x0)}" y1="${Y(x0)}" x2="${X(Math.min(x1, y1))}" y2="${Y(Math.min(x1, y1))}" stroke="var(--soft)" stroke-dasharray="4 4"/>`;
    const ends = [];
    c.series.forEach(se => {
      const p = se.pts.filter(q => q[1] != null);
      if (!p.length) return;
      if (!se.dots || se.line) s += `<path d="${p.map((q, i) => (i ? "L" : "M") + X(q[0]).toFixed(1) + " " + Y(q[1]).toFixed(1)).join("")}" fill="none" stroke="${se.color}" stroke-width="${se.w || 2}" ${se.dash ? `stroke-dasharray="${se.dash}"` : ""} stroke-linejoin="round" stroke-linecap="round"/>`;
      if (se.dots) p.forEach(q => s += `<circle cx="${X(q[0])}" cy="${Y(q[1])}" r="5" fill="${se.color}" stroke="var(--bg)" stroke-width="2"/>` + (q[2] ? `<text x="${X(q[0]) + 8}" y="${Y(q[1]) - 7}">${esc(q[2])}</text>` : ""));
      if (se.name) { const l = p[p.length - 1]; ends.push({ y: Y(l[1]), x: X(l[0]), t: se.name, c: se.color }); }
    });
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 15) ends[i].y = ends[i - 1].y + 15;
    ends.forEach(e => s += `<text class="lbl" x="${e.x + 7}" y="${e.y + 4}" style="fill:var(--ink)"><tspan fill="${e.c}" style="fill:${e.c}">■</tspan> ${esc(e.t)}</text>`);
    s += `<rect x="${m.l}" y="${m.t}" width="${iw}" height="${ih}" fill="transparent" class="hit"/>`;
    svg.innerHTML = s;
    const hit = svg.querySelector(".hit");
    hit.onpointermove = ev => {
      const r = svg.getBoundingClientRect(), px = ev.clientX - r.left;
      let best = null;
      c.series.forEach(se => se.pts.forEach(q => { if (q[1] == null) return; const d = Math.abs(X(q[0]) - px); if (!best || d < best.d - 0.5) best = { d, x: q[0] }; }));
      if (!best) return;
      const rows = c.series.filter(se => se.name || se.tipName).map(se => { const q = se.pts.find(p => p[0] === best.x); return q && q[1] != null ? `${esc(se.name || se.tipName)}: <b>${f3(q[1])}</b>${q[2] ? " (" + esc(q[2]) + ")" : ""}` : ""; }).filter(Boolean);
      tip.innerHTML = `${esc(c.xname || c.xlab || "x")}: ${+(+best.x).toFixed(3)}<br>${rows.join("<br>")}`;
      tip.style.display = "block"; tip.style.left = Math.min(ev.clientX + 14, innerWidth - 270) + "px"; tip.style.top = ev.clientY + 14 + "px";
    };
    hit.onpointerleave = () => tip.style.display = "none";
  }
  function ticks(a, b, n) {
    const st = Math.pow(10, Math.floor(Math.log10((b - a) / n))), e = (b - a) / n / st;
    const step = st * (e >= 5 ? 10 : e >= 2 ? 5 : e >= 1 ? 2 : 1), out = [];
    for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toFixed(10));
    return out;
  }
  const bars = (rows, lo, hi) => rows.map(r => {
    const w = r.v == null ? 0 : Math.max(0, Math.min(100, (r.v - lo) / (hi - lo) * 100));
    return `<div class="bar"><span>${esc(r.label)}</span><div class="tr" title="${esc(r.label)}: ${esc(r.text ?? f3(r.v))}"><div class="fl ${r.cls || ""}" style="width:${w}%"></div></div><b>${esc(r.text ?? f3(r.v))}</b></div>`;
  }).join("");

  // ================================================================ LAB
  const S = window.MedSim;
  const ctl = ["attack", "attacker", "defense", "dp", "sigma", "budget", "rounds"];
  let fed = null, base = null, running = false, timer = null;
  const PRESETS = [
    ["Poisoning vs plain averaging", { attack: "poison", defense: "fedavg", dp: false }],
    ["Poisoning vs trust engine", { attack: "poison", defense: "trust", dp: false }],
    ["Sybils vs trust v1", { attack: "sybil", defense: "trust_v1", dp: false }],
    ["Sybils vs trust v2", { attack: "sybil", defense: "trust", dp: false }],
    ["Privacy budget runs out", { attack: "none", defense: "fedavg", dp: true, sigma: "2", budget: "6", rounds: "20" }],
    ["Secure aggregation under attack", { attack: "poison", defense: "secure_agg", dp: false }],
  ];
  $("presets").innerHTML = PRESETS.map((p, i) => `<button type="button" data-p="${i}">${esc(p[0])}</button>`).join("");
  $("presets").onclick = e => {
    const b = e.target.closest("button"); if (!b) return;
    const p = PRESETS[+b.dataset.p][1];
    for (const k in p) { const el = $(k); if (el.type === "checkbox") el.checked = p[k]; else el.value = p[k]; }
    labels(); reset(); start();
  };
  function labels() {
    $("sigmaV").textContent = (+$("sigma").value).toFixed(1);
    $("budgetV").textContent = +$("budget").value >= 21 ? "no limit" : (+$("budget").value).toFixed(1);
    $("roundsV").textContent = $("rounds").value;
    const on = $("dp").checked;
    $("sigma").disabled = $("budget").disabled = !on;
    $("attacker").disabled = ["none", "sybil"].includes($("attack").value);
  }
  function opts() {
    const dp = $("dp").checked ? { sigma: +$("sigma").value, clip: 1 } : null, b = +$("budget").value;
    return { seed: 0, attack: $("attack").value, attacker: +$("attacker").value, defense: $("defense").value,
      dp, epsLimit: dp && b < 21 ? b : null, scale: 5, nSybil: 2 };
  }
  function reset() {
    stop(); fed = null; base = null;
    $("rRound").textContent = "0"; $("rAuc").textContent = "—"; $("rBase").textContent = "—";
    $("log").innerHTML = ""; drawNet(null); drawCurve(); drawTrust(null); drawEps(null);
  }
  function ensure() {
    if (fed) return;
    const o = opts();
    fed = new S.Federation(o);
    base = (o.attack === "none" && o.defense === "fedavg") ? null : new S.Federation({ ...o, attack: "none", defense: "fedavg" });
  }
  function stepOnce() {
    ensure();
    if (fed.round >= +$("rounds").value) { stop(); return false; }
    const rec = fed.step(); if (base) base.step();
    $("rRound").textContent = rec.round;
    $("rAuc").textContent = f3(rec.auc);
    $("rBase").textContent = f3((base || fed).history[rec.round].auc);
    drawNet(rec); drawCurve(); drawTrust(rec); drawEps(rec);
    const lines = [];
    rec.events.forEach(e => lines.push(`Round ${rec.round}: ${e.hid != null ? esc(nameOf(e.hid)) + " — " : ""}${esc(e.event)}`));
    Object.entries(rec.actions).forEach(([h, a]) => a !== "accept" && lines.push(`Round ${rec.round}: ${esc(nameOf(+h))} ${a === "downweight" ? "down-weighted" : a === "flag" ? "flagged for review" : "quarantined"}`));
    if (!rec.accepted) lines.push(`Round ${rec.round}: update rejected, model kept`);
    $("log").insertAdjacentHTML("afterbegin", lines.map(l => `<li>${l}</li>`).join(""));
    return fed.round < +$("rounds").value;
  }
  function start() {
    if (running) { stop(); return; }
    ensure();
    if (fed.round >= +$("rounds").value) reset(), ensure();
    running = true; $("run").textContent = "Pause";
    const tick = () => { if (!running) return; const more = stepOnce(); if (more) timer = setTimeout(tick, reduce ? 0 : 280); else stop(); };
    tick();
  }
  function stop() { running = false; clearTimeout(timer); $("run").textContent = fed && fed.round > 0 && fed.round < +$("rounds").value ? "Resume" : "Run federation"; }
  $("run").onclick = start;
  $("step").onclick = () => { stop(); stepOnce(); stop(); };
  $("reset").onclick = reset;
  ctl.forEach(id => $(id).addEventListener(id === "rounds" ? "input" : "change", () => { labels(); if (id !== "rounds") reset(); else stop(); }));
  ["sigma", "budget"].forEach(id => $(id).addEventListener("input", labels));

  // hospital positions in the 720x340 network picture
  let lastRec = null;
  const netRO = new ResizeObserver(() => drawNet(lastRec));
  netRO.observe($("net"));
  function building(x, y, label, sub, state, evil, w = 1) {
    const col = state ? ACOL[state] || "var(--soft)" : "var(--soft)";
    return `<g transform="translate(${x - 48},${y - 34})">
      <ellipse cx="50" cy="66" rx="52" ry="7" fill="var(--rule)"/>
      <rect x="0" y="12" width="96" height="52" rx="4" fill="var(--card)" stroke="var(--line)" stroke-width="2"/>
      <rect x="30" y="0" width="36" height="22" rx="3" fill="var(--card)" stroke="var(--line)" stroke-width="2"/>
      <rect x="45" y="4" width="6" height="14" fill="var(--em)"/><rect x="41" y="8" width="14" height="6" fill="var(--em)"/>
      ${[0, 1, 2, 3].map(i => `<rect x="${10 + i * 21}" y="28" width="12" height="10" fill="var(--pink)"/><rect x="${10 + i * 21}" y="44" width="12" height="10" fill="var(--pink)"/>`).join("")}
      <rect x="0" y="12" width="6" height="52" fill="${col}" opacity="${0.35 + 0.65 * w}"/>
      ${evil ? `<rect x="58" y="-10" width="52" height="18" rx="9" fill="#111"/><text x="84" y="3" text-anchor="middle" style="fill:#fff;font:700 11px sans-serif">attacker</text>` : ""}
    </g>
    <text x="${x}" y="${y + 50}" text-anchor="middle" style="fill:var(--ink);font:700 14px 'Schibsted Grotesk',sans-serif">${esc(label)}</text>
    <text x="${x}" y="${y + 66}" text-anchor="middle" style="fill:var(--soft);font:13px 'Schibsted Grotesk',sans-serif">${esc(sub)}</text>`;
  }
  function drawNet(rec) {
    lastRec = rec;
    const o = opts(), d = o.defense, sv = $("net");
    const NW = sv.clientWidth && sv.clientWidth < 600 ? 470 : 720, cx = NW / 2, cy = 180, xl = NW < 720 ? 76 : 120;
    const POS = [[xl, 82], [NW - xl, 82], [xl, 278], [NW - xl, 278]], SPOS = [[cx, 42], [cx, 318]];
    sv.setAttribute("viewBox", `0 0 ${NW} 400`);
    const hosp = (fed || { hospitals: S.makeNetwork(4, 0, 0.6) }).hospitals;
    const ids = rec ? rec.participants : [];
    const sy = ids.filter(i => i >= 1000);
    let s = "", lines = "", pk = "";
    const node = (id, x, y) => {
      const on = ids.includes(id), a = rec?.actions?.[id], sig = rec?.signals?.[id];
      const ev = rec?.events?.find(e => e.hid === id);
      const w = sig ? sig.weight : on ? 1 : 0.15;
      const col = !rec ? "var(--soft)" : !on ? "var(--soft)" : a ? ACOL[a] : "var(--em)";
      lines += `<line x1="${x}" y1="${y}" x2="${cx}" y2="${cy}" stroke="${col}" stroke-width="${1.5 + 5 * w}" ${on || !rec ? "" : 'stroke-dasharray="5 6"'} stroke-linecap="round" opacity="${on || !rec ? 0.9 : 0.5}"/>`;
      if (on && !reduce) pk += `<circle r="5" fill="${col}"><animate attributeName="cx" from="${x}" to="${cx}" dur="0.5s" fill="freeze"/><animate attributeName="cy" from="${y}" to="${cy}" dur="0.5s" fill="freeze"/><animate attributeName="opacity" values="1;1;0" dur="0.55s" fill="freeze"/></circle>`;
      const h = hosp[id];
      const sub = ev ? ev.event : a ? `${a} · score ${f2(sig.score)}` : id >= 1000 ? "fake client" : `${h.n} patients · ε ${f2(rec?.eps?.[id] ?? 0)}`;
      const evil = rec ? rec.evil.includes(id) || (o.attack === "dropout" && id === o.attacker) : (o.attack !== "none" && o.attack !== "sybil" && id === o.attacker);
      s += building(x, y, id >= 1000 ? nameOf(id) : h.name, sub, a, evil, w);
    };
    POS.forEach((p, i) => node(i, ...p));
    sy.forEach((id, j) => node(id, ...SPOS[j]));
    const cl = d === "secure_agg" ? "sees only the masked sum" : d.startsWith("trust") ? "scores every update" : d === "guard" ? "checks validation loss" : d === "fedavg" ? "averages updates" : "robust aggregation";
    sv.innerHTML = `${lines}${pk}<g transform="translate(${cx - 60},${cy - 30})"><rect width="120" height="60" rx="8" fill="#111" /><text x="60" y="27" text-anchor="middle" style="fill:#fff;font:800 15px 'Schibsted Grotesk',sans-serif">Coordinator</text><text x="60" y="45" text-anchor="middle" style="fill:#cfe6da;font:12px 'Schibsted Grotesk',sans-serif">${esc(cl)}</text></g>${s}`;
  }
  function drawCurve() {
    const R = +$("rounds").value;
    const ser = [];
    if (base) ser.push({ name: "no attack, FedAvg", color: COL.soft, dash: "5 5", pts: base.history.map(h => [h.round, h.auc]) });
    ser.push({ name: "this run", color: COL.em, w: 3, pts: fed ? fed.history.map(h => [h.round, h.auc]) : [[0, null]] });
    lineChart($("curve"), { series: ser, xMin: 0, xMax: R, yMin: 0, yMax: 1, xlab: "round", xname: "Round", rightPad: 130,
      hlines: [{ y: 0.5, label: "coin flip" }] });
  }
  function drawTrust(rec) {
    const tb = $("trustTable").tBodies[0];
    const d = opts().defense;
    if (!rec) { tb.innerHTML = `<tr><td colspan="7" class="note">Run the federation to see each round's decisions.</td></tr>`; $("trustNote").textContent = "Trust scores are signals for human review, never proof of malice."; return; }
    if (d === "secure_agg" && rec.serverView) {
      tb.innerHTML = `<tr><td colspan="7"><b>What the server receives from CityCare (first 3 values):</b> ${rec.serverView.slice(0, 3).map(v => v.toLocaleString()).join(", ")} …<br><b>The real update:</b> ${rec.plainUpdate.slice(0, 3).map(v => v.toFixed(5)).join(", ")} …<br>The masks cancel only in the sum, so the server can't inspect, score or reject any single hospital.</td></tr>`;
      $("trustNote").textContent = "Secure aggregation hides updates — which is also why no per-hospital defence can run under it.";
      return;
    }
    if (!Object.keys(rec.signals).length) {
      tb.innerHTML = rec.participants.map(id => `<tr><td>${esc(nameOf(id))}</td><td colspan="5" class="note">not scored with this defence</td><td>${rec.evil.includes(id) ? '<span class="chip evil">attacker</span>' : ""}</td></tr>`).join("");
      $("trustNote").textContent = "Pick Trust engine v1 or v2 to see compliance, consistency, update size and reliability signals.";
      return;
    }
    tb.innerHTML = rec.participants.map(id => { const g = rec.signals[id];
      return `<tr><td><b>${esc(nameOf(id))}</b>${rec.evil.includes(id) ? ' <span class="chip evil">attacker</span>' : ""}</td><td>${f2(g.C)}</td><td>${f2(g.V)}</td><td>${f2(g.P)}</td><td>${f2(g.R)}</td><td><b>${f2(g.score)}</b></td><td><span class="chip ${g.action}">${g.action}</span></td></tr>`; }).join("");
    $("trustNote").textContent = "Score = smoothed combination of the four signals (v2: weighted geometric mean). Signals for review, never proof of malice.";
  }
  function drawEps(rec) {
    const o = opts();
    if (!o.dp) { $("epsBars").innerHTML = `<p class="note">Differential privacy is off: updates carry no formal guarantee and no budget is spent. Turn it on to watch each hospital's ε grow.</p>`; return; }
    const lim = o.epsLimit, eps = rec?.eps || {}, mx = lim || Math.max(4, ...Object.values(eps)) * 1.15;
    $("epsBars").innerHTML = bars(NAMES.map((n, i) => ({ label: n, v: eps[i] || 0, text: f2(eps[i] || 0), cls: lim && (eps[i] || 0) > 0.8 * lim ? "pk" : "em" })), 0, mx) +
      `<p class="note">${lim ? `Budget ε ≤ ${lim}; a hospital is blocked before a round would push it over.` : "No budget set: ε keeps growing every round."} δ = 1e-5, RDP accountant.</p>`;
  }
  labels(); reset();

  // ============================================================ RESULTS
  const NICE = { fedavg: "FedAvg", fedprox: "FedProx", median: "Median", trimmed_mean: "Trimmed mean", clip_fedavg: "Norm clipping",
    trust: "Trust v2", trust_v1: "Trust v1", guard: "Valid. guard", secure_agg: "Secure agg.", none: "No attack", poison: "Poisoning",
    noise: "Noise", labelflip: "Label flip", freerider: "Free-rider", sybil: "Sybils", dropout: "Dropout",
    poison_2x: "Subtle poison (2×)", noise_2x: "Subtle noise (2×)", poison_10x: "Strong poison (10×)" };
  const nice = k => NICE[k] || k.replace(/_/g, " ");

  const embedded = document.getElementById("medfed-data");
  (embedded ? Promise.resolve(JSON.parse(embedded.textContent)) : fetch("data.json").then(r => r.json())).then(render).catch(err => {
    document.querySelectorAll("#federation .wrap,#privacy .wrap,#security .wrap,#consensus .wrap,#governance .wrap")
      .forEach(w => w.insertAdjacentHTML("afterbegin", `<p class="note">Results could not be loaded (${esc(err.message)}). Serve the web folder over HTTP, e.g. python -m http.server.</p>`));
  });

  function render(D) {
    if (D.meta?.disclaimer) $("disc").textContent = D.meta.disclaimer;
    // ---- federation
    const e1 = D.e1;
    if (e1) {
      const fa = e1.methods.fedavg.auc[0], lm = e1.methods.local_mean.auc[0];
      $("fedTitle").textContent = `Federation lifts AUC from ${f3(lm)} to ${f3(fa)} — small, but every hospital gains`;
      $("fedLead").textContent = `Mean over seeds of a ${e1.rounds}-round run, scored on a balanced test population from all four hospitals. Gain over training alone: ${e1.gain[0] >= 0 ? "+" : ""}${f3(e1.gain[0])} ± ${f3(e1.gain[1])} AUC.`;
      const order = ["local:CityCare", "local:RuralHealth", "local:HeartFirst", "local:MediPlus", "fedavg", "fedprox", "centralized_reference"];
      const lab = k => k.startsWith("local:") ? k.slice(6) + " alone" : k === "centralized_reference" ? "Centralised (reference)" : nice(k);
      const rows = order.filter(k => e1.methods[k]).map(k => ({ label: lab(k), v: e1.methods[k].auc[0], cls: k.startsWith("fed") ? "em" : k.startsWith("cent") ? "pk" : "" }));
      $("methodBars").innerHTML = bars(rows, 0.8, Math.max(...rows.map(r => r.v)) + 0.01);
      $("ownTable").tBodies[0].innerHTML = Object.entries(e1.own).map(([h, v]) => `<tr><td>${esc(h)}</td><td>${f3(v.local)}</td><td><b>${f3(v.fedavg)}</b></td><td>${f3(v.personalized)}</td></tr>`).join("");
    }
    if (D.e5) {
      const C = { fedavg: [COL.em, "FedAvg"], local: [COL.soft, "Alone (mean)"], "dp_sigma_1.5": [COL.bl, "FedAvg + DP σ1.5"], fedavg_under_poison: [COL.pk, "FedAvg, poisoned"], trust_under_poison: [COL.or, "Trust v2, poisoned"] };
      lineChart($("convChart"), { series: Object.entries(C).filter(([k]) => D.e5[k]).map(([k, [c, n]]) => ({ name: n, color: c, dash: k === "local" ? "5 5" : null, pts: D.e5[k].map((v, i) => [i + 1, v]) })),
        xlab: "round", xname: "Round", rightPad: 150 });
    }
    if (D.e11) {
      const a = D.e11.random, b = D.e11.representation, c = D.e11.cfg;
      $("selBox").innerHTML = `<p>Picking ${c.k} of ${c.hospitals} hospitals each round to mirror the whole network's age mix (measured on noisy histograms) gives cohorts ${Math.round(a.js[0] / b.js[0])}× closer to the network — but no accuracy gain on this data.</p>` +
        `<h3 style="font-size:16px">Cohort distance from the network (JS divergence, lower is better)</h3>` + bars([{ label: "Random", v: a.js[0], text: a.js[0].toFixed(4) }, { label: "Representation-aware", v: b.js[0], text: b.js[0].toFixed(4), cls: "em" }], 0, a.js[0] * 1.1) +
        `<h3 style="font-size:16px;margin-top:14px">AUC</h3>` + bars([{ label: "Random", v: a.auc[0] }, { label: "Representation-aware", v: b.auc[0], cls: "em" }, { label: "Worst hospital, random", v: a.worst[0] }, { label: "Worst hospital, repr.", v: b.worst[0], cls: "em" }], 0.75, 0.9);
    }
    // ---- privacy
    if (D.e2) {
      const e2 = D.e2, sig = [...new Set(e2.sweep.map(r => r.sigma))];
      const series = [...new Set(e2.sweep.map(r => r.rounds))].map((R, i) => ({ name: `${R} rounds`, line: true, dots: true, color: i ? COL.em : COL.ink, dash: i ? null : "5 4",
        pts: e2.sweep.filter(r => r.rounds === R).sort((a, b) => a.eps_max - b.eps_max).map(r => [r.eps_max, r.auc, `σ ${r.sigma}`]) }));
      const ex = e2.sweep.map(r => r.eps_max);
      lineChart($("puChart"), { series, logx: true, xMin: Math.min(...ex) * 0.8, xMax: Math.max(...ex) * 1.25, xlab: "ε (largest hospital, log scale)", xname: "ε", rightPad: 90,
        yMin: Math.floor((Math.min(...e2.sweep.map(r => r.auc)) - 0.03) * 100) / 100, yMax: Math.ceil((Math.max(e2.nonprivate[0], ...e2.sweep.map(r => r.auc)) + 0.01) * 100) / 100,
        hlines: [{ y: e2.nonprivate[0], label: `no DP, ${e2.nonprivate_rounds} rounds` }] });
      const tune = () => {
        const lim = +$("tuner").value; $("tunerV").textContent = lim.toFixed(1);
        const ok = e2.sweep.filter(r => r.eps_max <= lim).sort((a, b) => b.auc - a.auc || a.eps_max - b.eps_max);
        $("tunerOut").textContent = ok.length ? `Recommended: σ ${ok[0].sigma}, ${ok[0].rounds} rounds → AUC ${f3(ok[0].auc)}, ε up to ${f2(ok[0].eps_max)} (${(e2.nonprivate[0] - ok[0].auc >= 0 ? "−" : "+")}${f3(Math.abs(e2.nonprivate[0] - ok[0].auc))} vs no DP)`
          : `No measured setting stays under ε ${lim.toFixed(1)} — the smallest measured is ${f2(Math.min(...ex))}. Measure larger σ or fewer rounds.`;
      };
      $("tuner").min = Math.max(0.5, Math.floor(Math.min(...ex) * 0.6)); $("tuner").max = Math.ceil(Math.max(...ex) * 1.1);
      $("tuner").addEventListener("input", tune); tune();
      $("privTitle").textContent = `Privacy is nearly free on this data: even σ ${sig[sig.length - 1]} (ε ${f2(Math.min(...ex))}) ${(e2.nonprivate[0] - Math.min(...e2.sweep.map(r => r.auc))) <= 0 ? "scores no lower than training without DP" : "loses only " + f3(e2.nonprivate[0] - Math.min(...e2.sweep.map(r => r.auc))) + " AUC"}`;
    }
    if (D.e8) {
      const e8 = D.e8, cols = [COL.ink, COL.em, COL.pk, COL.bl];
      lineChart($("ledgerChart"), { series: e8.names.map((n, i) => ({ name: n, color: cols[i], pts: e8.eps[n].map((v, r) => [r + 1, v]) })), xlab: "round", xname: "Round", yMin: 0, yMax: e8.limit * 1.1, rightPad: 110,
        hlines: [{ y: e8.limit, label: `budget ε ${e8.limit}`, color: "var(--bad)" }, { y: e8.limit * e8.warn, label: `warning at ${pct(e8.warn)}` }],
        vlines: e8.reload_round ? [{ x: e8.reload_round, label: "restart" }] : [] });
      const fb = Object.entries(e8.first_block);
      $("ledgerNote").textContent = `σ ${e8.sigma}. ${fb.length ? fb.map(([h, r]) => `${h} blocked from round ${r}`).join(", ") + "; " : ""}the others stay under budget. ${e8.persisted ? `The ledger was saved, the process restarted at round ${e8.reload_round}, and every ε reloaded exactly.` : ""}`;
    }
    if (D.e3) {
      const L = { no_dp: "Federated, no DP", "dp_sigma_1.1": "Federated + DP σ 1.1", "dp_sigma_2.0": "Federated + DP σ 2.0", local_only: "One hospital alone" };
      $("miaBars").innerHTML = bars(Object.entries(L).filter(([k]) => D.e3[k]).map(([k, n]) => ({ label: n, v: D.e3[k].auc[0], cls: k.startsWith("dp") ? "em" : "pk" })), 0.45, 0.75);
      const nd = D.e3.no_dp, dp = D.e3["dp_sigma_1.1"];
      $("miaNote").textContent = `Membership-inference attack AUC; 0.5 means the attacker is guessing (bars start at 0.45). Above chance in ${nd.sig} of ${nd.n} seeds without DP and ${dp?.sig ?? "—"} of ${dp?.n ?? "—"} with DP. DP here uses a deliberately large ε (${dp?.eps ? f2(dp.eps[0]) : "—"}) on small, over-trained models to give the attack a chance.`;
      
    }
    if (D.e10) {
      const C = { fedavg: [COL.em, "FedAvg"], local_only: [COL.soft, "Alone"], "dp_sigma_1.5": [COL.pk, "DP σ 1.5"], personalized: [COL.bl, "Fine-tuned"] };
      lineChart($("calChart"), { series: Object.entries(C).filter(([k]) => D.e10[k]).map(([k, [c, n]]) => ({ name: n, color: c, pts: D.e10[k].x.map((x, i) => [x, D.e10[k].y[i]]).filter(p => p[0] != null && p[1] != null) })),
        diag: true, xMin: 0, xMax: 1, yMin: 0, yMax: 1, xlab: "predicted risk", xname: "Predicted", rightPad: 100 });
      $("calNote").textContent = `Dashed line = perfect calibration. Expected calibration error: ${Object.entries(C).filter(([k]) => D.e10[k]).map(([k, [, n]]) => `${n} ${f3(D.e10[k].ece[0])}`).join(" · ")}. DP noise hurts calibration more than accuracy. Built from per-hospital bin sums; no rows shared.`;
    }
    // ---- security
    if (D.e4) {
      const e4 = D.e4, defs = e4.defenses;
      const cell = v => { const t = Math.max(0, Math.min(1, (v - 0.5) / 0.4)); return v < 0.6 ? `background:var(--pink);color:var(--pinkink)` : `background:color-mix(in srgb,var(--em) ${Math.round(18 + 70 * t)}%,transparent)`; };
      $("heat").innerHTML = `<thead><tr><th>Attack ↓ / defence →</th>${defs.map(d => `<th>${esc(nice(d))}</th>`).join("")}</tr></thead><tbody>` +
        e4.attacks.map(a => `<tr><td>${esc(nice(a))}</td>${defs.map(d => { const v = e4.auc[a][d]; return `<td style="${cell(v)}" title="${esc(nice(a))} × ${esc(nice(d))}: AUC ${f3(v)}">${f3(v)}</td>`; }).join("")}</tr>`).join("") + "</tbody>";
      const p = e4.auc.poison;
      if (p) $("secTitle").textContent = `Under poisoning, plain averaging falls to ${f3(p.fedavg)} AUC; the trust engine keeps ${f3(p.trust)}`;
      const tr = Object.entries(e4.trust).filter(([, v]) => v.trust && v.trust_v1);
      $("dwBars").innerHTML = tr.flatMap(([a, v]) => [{ label: `${nice(a)} · v1`, v: v.trust_v1.dw, text: pct(v.trust_v1.dw), cls: "pk" }, { label: `${nice(a)} · v2`, v: v.trust.dw, text: pct(v.trust.dw), cls: "em" }]).map(r => bars([r], 0, 1)).join("");
      $("detBars").innerHTML = tr.filter(([, v]) => v.trust.det != null).flatMap(([a, v]) => [{ label: `${nice(a)} · v1`, v: v.trust_v1.det, text: pct(v.trust_v1.det), cls: "pk" }, { label: `${nice(a)} · v2`, v: v.trust.det, text: pct(v.trust.det), cls: "em" }]).map(r => bars([r], 0, 1)).join("");
    }
    if (D.e4b) {
      $("holdTitle").textContent = `Held-out check on unseen seeds (${D.e4b.seeds.join(", ")}) and attacks`;
      $("holdTable").tBodies[0].innerHTML = D.e4b.rows.map(r => `<tr><td>${esc(nice(r.attack))}</td><td>${esc(r.v)}</td><td>${r.det == null ? "—" : pct(r.det)}</td><td>${pct(r.dw)}</td><td>${f3(r.auc)}</td></tr>`).join("");
    }
    // ---- consensus
    if (D.e7) {
      const e7 = D.e7;
      $("conTitle").textContent = `${e7.improved} of ${e7.n} hospitals improve with the shared model, none regress`;
      if (e7.answers.any_hospital_regresses) $("conTitle").textContent = `${e7.improved} of ${e7.n} hospitals improve; at least one regresses`;
      $("conDisc").textContent = e7.disclaimer;
      $("conTable").tBodies[0].innerHTML = e7.rows.map(r => `<tr><td>${esc(r.h)}</td><td>${f3(r.local)}</td><td><b>${f3(r.fed)}</b></td><td>${r.drecall >= 0 ? "+" : ""}${f3(r.drecall)}</td><td>${r.reg ? '<span class="chip quarantine">yes</span>' : '<span class="chip accept">no</span>'}</td></tr>`).join("");
      const Q = { improves_across_most_hospitals: "Improves across most hospitals", any_hospital_regresses: "Any hospital regresses", any_population_disadvantaged: "Any age group disadvantaged", suitable_for_further_evaluation: "Suitable for further evaluation" };
      $("verdicts").innerHTML = `<div class="kv">${Object.entries(Q).map(([k, q]) => `<span>${esc(q)}</span><b>${e7.answers[k] ? "Yes" : "No"}</b>`).join("")}</div><p class="note" style="margin-top:8px">Seed-0 verdict; it is not stable across seeds, which is itself worth showing a review board.</p>`;
      const top = e7.importance.slice(0, 10), mx = Math.max(...top.map(t => t[1]));
      $("impBars").innerHTML = bars(top.map(([k, v]) => ({ label: k.replace(/_/g, " "), v, text: v.toFixed(3), cls: "em" })), 0, mx * 1.05) + `<p class="note">Drop in federated AUC when a feature is shuffled.</p>`;
      const feats = [...new Set(Object.values(e7.drift).flatMap(o => Object.keys(o)))];
      $("driftTable").innerHTML = `<thead><tr><th>Hospital</th>${feats.map(f => `<th>${esc(f.replace(/_/g, " "))}</th>`).join("")}</tr></thead><tbody>` +
        Object.entries(e7.drift).map(([h, o]) => `<tr><td>${esc(h)}</td>${feats.map(f => { const v = o[f]; return `<td>${v ? `${f3(v[0])} <span class="chip ${v[1] === "high" ? "quarantine" : v[1] === "moderate" ? "downweight" : "accept"}">${esc(v[1] || "")}</span>` : "—"}</td>`; }).join("")}</tr>`).join("") + "</tbody>";
    }
    // ---- governance
    if (D.e9) {
      const e9 = D.e9;
      lineChart($("govChart"), { series: [{ name: "no guard", color: COL.pk, pts: e9.noguard.map((v, i) => [i + 1, v]) }, { name: "with guard", color: COL.em, w: 3, pts: e9.guard.map((v, i) => [i + 1, v]) }],
        vlines: [{ x: e9.start, label: "attack starts" }], xlab: "round", xname: "Round", yMin: 0, yMax: 1, rightPad: 100 });
      $("govNote").textContent = `Without the guard, ${e9.flagged} model versions are flagged afterwards and the registry rolls back to ${e9.rolled_to} (AUC ${f3(e9.after_rollback)}). With the guard, ${e9.rejected} poisoned rounds are rejected before release.`;
      $("govTitle").textContent = `Poisoned rounds are rejected before release, or rolled back to ${e9.rolled_to} after`;
      const V = { genuine: "Genuine passport", tampered_metrics: "Metrics edited", modified_weights: "Weights swapped" };
      $("passport").innerHTML = `<div class="scroll"><table><thead><tr><th>Case</th><th>Signature</th><th>Weights match</th></tr></thead><tbody>${Object.entries(V).filter(([k]) => e9.verify[k]).map(([k, n]) => { const v = e9.verify[k];
        return `<tr><td>${esc(n)}</td><td><span class="chip ${v.signature_valid ? "accept" : "quarantine"}">${v.signature_valid ? "valid" : "invalid"}</span></td><td><span class="chip ${v.artifact_matches ? "accept" : "quarantine"}">${v.artifact_matches ? "yes" : "no"}</span></td></tr>`; }).join("")}</tbody></table></div>
        <p class="note">Each released model carries an HMAC-signed passport: version, SHA-256 of the weights, metrics, data and DP settings, and approval status <b>${esc(e9.passport.approval_status || "")}</b>.</p>`;
      $("passportJson").textContent = JSON.stringify(e9.passport, null, 2);
    }
    // ---- deployment
    const cards = [];
    if (D.dist) cards.push(["Hospitals as web services", `${D.dist.nodes} separate processes, each holding its own rows and privacy ledger; the coordinator only sees updates over HTTP.`, f3(D.dist.auc), `AUC after ${D.dist.rounds} rounds · ${D.dist.mb} MB sent`]);
    if (D.flower) { const dp = Object.entries(D.flower).find(([, v]) => v.eps_opacus != null);
      cards.push(["Flower + PyTorch + Opacus", "The same trust and aggregation code running over Flower's gRPC transport, with Opacus DP-SGD.", f3(D.flower.trust?.auc ?? D.flower.fedavg?.auc),
        dp ? `AUC · Opacus ε ${f2(dp[1].eps_opacus)} vs our accountant ${f2(dp[1].eps_medfed)} (independent check)` : "AUC"]); }
    if (D.e6) cards.push(["Compressed updates", `8-bit quantisation of each update: ${D.e6.mb32} MB → ${D.e6.mb8} MB per run, AUC change ${D.e6.auc_change >= 0 ? "+" : ""}${f3(D.e6.auc_change)}.`, pct(D.e6.save), "less traffic"]);
    cards.push(["Docker", "One container per hospital on an internal network, plus coordinator, API and dashboard, started with one docker compose command.", "7", "containers"]);
    $("deploy").innerHTML = cards.map(([t, p, n, s]) => `<div><div class="big">${esc(n)}</div><p class="note" style="margin:4px 0 10px">${esc(s)}</p><h3>${esc(t)}</h3><p>${esc(p)}</p></div>`).join("");
  }

  // copy buttons
  document.querySelectorAll("[data-copy]").forEach(b => b.onclick = async () => {
    try { await navigator.clipboard.writeText($(b.dataset.copy).textContent); b.textContent = "Copied"; }
    catch { b.textContent = "Select and copy"; }
    setTimeout(() => b.textContent = "Copy", 1600);
  });
}
