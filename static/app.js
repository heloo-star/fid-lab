/* FID Lab frontend: hash-routed single page, Chart.js for all graphs. */

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const view = $("#view");
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmt = (v, d = 2) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(d));
const fmtDate = (iso) => new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch {}
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json();
}

/* ---------- colours & charts ---------- */
const SERIES = ["#2f5bea", "#e0731f", "#1f9e89", "#c23b80", "#7a5af5", "#8a9a1f", "#d1453b", "#d4a72c"];
const REAL_COLOR = "#8b919b";
function colorFor(label, role) {
  if (role === "real") return REAL_COLOR;
  let h = 0;
  for (const ch of label) h = (h * 31 + ch.charCodeAt(0)) >>> 0;
  return SERIES[h % SERIES.length];
}
const alpha = (hex, a) => hex + Math.round(a * 255).toString(16).padStart(2, "0");

const charts = {};
function chart(id, cfg) {
  charts[id]?.destroy();
  Chart.defaults.color = css("--muted");
  Chart.defaults.borderColor = css("--line");
  Chart.defaults.font.family = css("--sans");
  cfg.options = { responsive: true, maintainAspectRatio: false, animation: { duration: 250 }, ...cfg.options };
  charts[id] = new Chart(document.getElementById(id), cfg);
  return charts[id];
}

// FID of held-out real images vs the FFHQ-256 reference at N (see fid_tester.FID_FLOOR)
const FID_FLOOR = [[100, 100.6], [300, 56.0], [1000, 21.6], [10000, 2.1]];
function fidFloor(n) {
  const p = FID_FLOOR;
  if (n <= p[0][0]) return (p[0][1] * p[0][0]) / Math.max(n, 1);
  for (let i = 1; i < p.length; i++) {
    if (n <= p[i][0]) {
      const t = (Math.log(n) - Math.log(p[i - 1][0])) / (Math.log(p[i][0]) - Math.log(p[i - 1][0]));
      return Math.exp(Math.log(p[i - 1][1]) + t * (Math.log(p[i][1]) - Math.log(p[i - 1][1])));
    }
  }
  return (p[p.length - 1][1] * p[p.length - 1][0]) / n;
}

// bands are for >=10k images; below that, subtract the expected small-sample bias first
function quality(fid, n) {
  if (fid == null) return ["", ""];
  const adj = n && n < 10000 ? fid - (fidFloor(n) - fidFloor(10000)) : fid;
  if (adj < 5) return ["excellent", "q-good"];
  if (adj < 15) return ["good", "q-good"];
  if (adj < 50) return ["fair", "q-warn"];
  if (adj < 150) return ["poor", "q-bad"];
  return ["very poor", "q-bad"];
}

/* ---------- compare selection (persists across views) ---------- */
const picks = { a: null, b: null }; // {ref:"set:idx", src, label} or {file, src, label}
try {
  const saved = JSON.parse(sessionStorage.getItem("fidlab-picks") || "{}");
  for (const k of ["a", "b"]) if (saved[k]?.ref) picks[k] = saved[k];
} catch {}
function savePicks() {
  try {
    const out = {};
    for (const k of ["a", "b"]) if (picks[k]?.ref) out[k] = picks[k];
    sessionStorage.setItem("fidlab-picks", JSON.stringify(out));
  } catch {}
}
function pick(slot, setId, index, label) {
  picks[slot] = { ref: `${setId}:${index}`, src: `/api/sets/${setId}/image/${index}?size=480`, label };
  savePicks();
  renderTray();
  markSelected();
}
function renderTray() {
  const tray = $("#tray");
  const onCompare = location.hash.startsWith("#/compare");
  tray.hidden = onCompare || (!picks.a && !picks.b);
  for (const k of ["a", "b"]) {
    const el = $(`.tray-slot[data-slot=${k}]`, tray);
    el.innerHTML = `<b>${k.toUpperCase()}</b>` + (picks[k] ? `<img src="${esc(picks[k].src)}" alt=""><span>${esc(picks[k].label)}</span>` : `<span class="empty">pick an image</span>`);
  }
}
function markSelected() {
  $$(".thumb").forEach((t) => {
    t.classList.toggle("sel-a", picks.a?.ref === t.dataset.ref);
    t.classList.toggle("sel-b", picks.b?.ref === t.dataset.ref);
  });
}

/* ---------- router ---------- */
let runsCache = null;
async function getRuns(force = false) {
  if (!runsCache || force) runsCache = await api("/api/runs");
  return runsCache;
}

let leaveView = null; // set by views that hold resources (the camera) and must release them on navigation
async function route() {
  const [path, query] = (location.hash || "#/").slice(1).split("?");
  const [, page, arg] = path.split("/");
  leaveView?.();
  leaveView = null;
  $$("nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === (page || "history") || (page === "run" && a.dataset.nav === "history")));
  Object.keys(charts).forEach((k) => { charts[k].destroy(); delete charts[k]; });
  renderTray();
  try {
    if (page === "run") await viewRun(Number(arg));
    else if (page === "new") await viewNew();
    else if (page === "compare") await viewCompare(new URLSearchParams(query || ""));
    else if (page === "results") await viewResults();
    else if (page === "recognize") await viewRecognize();
    else if (page === "aicheck") await viewAICheck(new URLSearchParams(query || ""));
    else await viewHistory();
  } catch (e) {
    view.innerHTML = `<div class="card error">${esc(e.message)}</div>`;
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);

/* ---------- Benchmarks (FFHQ / CelebA-HQ) ---------- */
const BENCH_NAMES = { ffhq: "FFHQ", celebahq: "CelebA-HQ" };
const METRICS = { real: "your real set", ffhq: "FFHQ", celebahq: "CelebA-HQ" };
const fidOf = (s, metric) => (metric === "real" ? s.fid : s.bench?.[metric]?.fid ?? null);
let historyMetric = "real";
try { historyMetric = localStorage.getItem("fidlab-metric") || "real"; } catch {}
const ratioText = (r) => (r == null ? "–" : `${fmt(r, 2)}×`);
const kidText = (b) => (b?.kid_mean != null ? `${fmt(b.kid_mean * 1e3)} ± ${fmt(b.kid_std * 1e3)}` : "–");
const cmmdText = (v) => (v == null ? "–" : fmt(v, 3));

async function benchBanner(el, onReady) {
  const { benchmarks, job } = await api("/api/benchmarks");
  const missing = benchmarks.filter((b) => !b.complete);
  if (!missing.length && job.state !== "running") { el.innerHTML = ""; return benchmarks; }
  const upgrade = benchmarks.every((b) => b.ready);
  const render = (j) => {
    el.innerHTML = `<div class="card bench-banner">
      <div><h2>${upgrade ? "Add KID and CMMD to the face benchmarks" : "Face benchmarks: FFHQ and CelebA-HQ"}</h2>
        <p class="hint" style="margin:0">${upgrade
          ? `FID against ${missing.map((b) => esc(b.name)).join(" and ")} already works. KID, CMMD and closest-face lookup need per-image references:
             about 10 GB of downloads and 100,000 images to process (roughly 1–2 hours, one time).`
          : `Scores every set and every image against FFHQ (70k faces) and CelebA-HQ (30k faces) with FID, KID and CMMD.
             One-time setup downloads about 10 GB and processes 100,000 images (roughly 1–2 hours).`}</p>
        ${j.state === "running" ? `<div class="progress"><div style="width:${(j.progress * 100).toFixed(1)}%"></div></div><div class="muted">${esc(j.message)}</div>` : ""}
        ${j.state === "error" ? `<div class="error">${esc(j.message)}</div>` : ""}</div>
      ${j.state === "running" ? "" : `<button class="btn primary" id="bench-setup">Set up benchmarks</button>`}</div>`;
    $("#bench-setup", el)?.addEventListener("click", async () => { render(await api("/api/benchmarks/setup", { method: "POST" })); poll(); });
  };
  const poll = async () => {
    while (true) {
      const s = await api("/api/benchmarks");
      if (!document.body.contains(el)) return;
      if (s.job.state !== "running") { if (s.job.state === "done" || s.benchmarks.every((b) => b.complete)) onReady?.(); else render(s.job); return; }
      render(s.job);
      await new Promise((r) => setTimeout(r, 1500));
    }
  };
  render(job);
  if (job.state === "running") poll();
  return benchmarks;
}

/* ---------- History ---------- */
async function viewHistory() {
  const runs = await getRuns(true);
  if (!runs.length) {
    view.innerHTML = `<div id="bench-banner"></div><div class="card empty-state">
      <h1>No runs yet</h1>
      <p class="muted">Start an evaluation from the app, or record one from the command line:</p>
      <p><code>python fid_tester.py --real data/real --fake out/model --record</code></p>
      <p><a class="btn primary" href="#/new">New run</a></p></div>`;
    benchBanner($("#bench-banner"), () => route());
    return;
  }
  const fakes = runs.flatMap((r) => r.sets.filter((s) => s.role === "fake").map((s) => ({ ...s, run: r })));
  const models = [...new Set(fakes.map((s) => s.label))];
  const bestBy = (metric) => fakes.reduce((m, s) => { const v = fidOf(s, metric); return v != null && (!m || v < m.v) ? { v, s } : m; }, null);
  const latest = runs[runs.length - 1];
  const images = runs.reduce((n, r) => n + r.sets.reduce((k, s) => k + s.n, 0), 0);
  const bestCell = (r, metric) => { const v = Math.min(...r.sets.filter((s) => s.role === "fake").map((s) => fidOf(s, metric) ?? Infinity)); return isFinite(v) ? fmt(v) : "–"; };
  const statBest = (metric, label) => { const b = bestBy(metric); return `<div class="stat"><span>${label}</span><b>${fmt(b?.v)}</b><small>${b ? esc(b.s.label) + " · run #" + b.s.run.id : "not scored yet"}</small></div>`; };

  view.innerHTML = `
    <div class="page-head"><div><h1>Evaluation history</h1><div class="muted">Every FID / KID / CMMD run recorded on this machine</div></div>
      <a class="btn primary" href="#/new">New run</a></div>
    <div id="bench-banner"></div>
    <div class="stats">
      <div class="stat"><span>Runs</span><b>${runs.length}</b><small>${images.toLocaleString()} images · latest ${fmtDate(latest.created)}</small></div>
      <div class="stat"><span>Models tracked</span><b>${models.length}</b><small>${esc(models.slice(0, 4).join(", "))}</small></div>
      ${statBest("real", "Best FID · your real set")}
      ${statBest("ffhq", "Best FID · FFHQ")}
      ${statBest("celebahq", "Best FID · CelebA-HQ")}
    </div>
    <div class="card">
      <div class="set-head"><h2>FID over time, per model</h2>
        <div class="tabs" id="metric-tabs" style="margin:0">${Object.entries(METRICS).map(([k, v]) => `<button data-metric="${k}" class="${k === historyMetric ? "active" : ""}">vs ${v}</button>`).join("")}</div></div>
      <p class="hint">Lower is better. Models are matched by name across runs.</p>
      <div class="chart-box"><canvas id="c-history"></canvas></div></div>
    <div class="card"><h2>Runs</h2><p class="hint">Tick two or more runs to compare them side by side. Click a row to open it.</p>
      <div class="table-wrap"><table>
        <thead><tr><th></th><th>Run</th><th>Date</th><th>Real set</th><th>Models</th><th class="num">Best FID<br>real set</th><th class="num">Best FID<br>FFHQ</th><th class="num">Best FID<br>CelebA-HQ</th></tr></thead>
        <tbody>${runs.slice().reverse().map((r) => {
          const f = r.sets.filter((s) => s.role === "fake");
          const real = r.sets.find((s) => s.role === "real");
          return `<tr class="clickable" data-run="${r.id}">
            <td><input type="checkbox" class="run-check" value="${r.id}" aria-label="Compare run ${r.id}"></td>
            <td><b>${esc(r.name || "Run #" + r.id)}</b> <span class="muted mono">#${r.id}</span></td>
            <td class="muted">${fmtDate(r.created)}</td>
            <td class="mono">${esc(real?.label)} <span class="muted">(${real?.n})</span></td>
            <td>${f.map((s) => `<span class="swatch" style="background:${colorFor(s.label)}"></span>${esc(s.label)}`).join("<br>")}</td>
            <td class="num">${bestCell(r, "real")}</td><td class="num">${bestCell(r, "ffhq")}</td><td class="num">${bestCell(r, "celebahq")}</td></tr>`;
        }).join("")}</tbody></table></div></div>
    <div class="card" id="cmp-card" hidden><h2>Run comparison</h2><p class="hint" id="cmp-hint"></p>
      <div class="chart-box"><canvas id="c-runcmp"></canvas></div></div>`;

  benchBanner($("#bench-banner"), () => route());

  const drawHistory = () => chart("c-history", {
    type: "line",
    data: {
      labels: runs.map((r) => `#${r.id}`),
      datasets: models.map((m) => {
        const c = colorFor(m);
        return { label: m, borderColor: c, backgroundColor: c, spanGaps: true, tension: 0.2, pointRadius: 4,
          data: runs.map((r) => { const s = r.sets.find((s) => s.role === "fake" && s.label === m); return s ? fidOf(s, historyMetric) : null; }) };
      }),
    },
    options: {
      interaction: { mode: "nearest", intersect: false },
      scales: { y: { title: { display: true, text: `FID vs ${METRICS[historyMetric]}` }, beginAtZero: true }, x: { title: { display: true, text: "Run" } } },
      plugins: { tooltip: { callbacks: { title: (items) => { const r = runs[items[0].dataIndex]; return `${r.name || "Run #" + r.id} · ${fmtDate(r.created)}`; } } } },
    },
  });
  const drawCompare = () => {
    const ids = $$(".run-check:checked").map((c) => Number(c.value));
    $("#cmp-card").hidden = ids.length < 2;
    if (ids.length < 2) return;
    $("#cmp-hint").textContent = `FID vs ${METRICS[historyMetric]} per model for the selected runs.`;
    const sel = runs.filter((r) => ids.includes(r.id));
    const labels = [...new Set(sel.flatMap((r) => r.sets.filter((s) => s.role === "fake").map((s) => s.label)))];
    chart("c-runcmp", {
      type: "bar",
      data: { labels, datasets: sel.map((r, i) => ({ label: r.name || `Run #${r.id}`, backgroundColor: SERIES[i % SERIES.length], borderRadius: 4,
        data: labels.map((l) => { const s = r.sets.find((s) => s.role === "fake" && s.label === l); return s ? fidOf(s, historyMetric) : null; }) })) },
      options: { scales: { y: { title: { display: true, text: "FID" }, beginAtZero: true } } },
    });
  };
  drawHistory();
  $$("#metric-tabs button").forEach((b) => (b.onclick = () => {
    historyMetric = b.dataset.metric;
    try { localStorage.setItem("fidlab-metric", historyMetric); } catch {}
    $$("#metric-tabs button").forEach((x) => x.classList.toggle("active", x === b));
    drawHistory();
    drawCompare();
  }));
  $$("tr[data-run]").forEach((tr) => tr.addEventListener("click", (e) => {
    if (e.target.matches("input")) return;
    location.hash = `#/run/${tr.dataset.run}`;
  }));
  $$(".run-check").forEach((cb) => cb.addEventListener("change", drawCompare));
}

/* ---------- Run detail: benchmark section ---------- */
async function renderRunBench(run) {
  const area = $("#bench-area");
  const scored = run.sets.some((s) => Object.keys(s.bench || {}).length);
  if (!scored) {
    const { benchmarks } = await api("/api/benchmarks");
    const ready = benchmarks.some((b) => b.ready);
    area.innerHTML = ready
      ? `<div class="card bench-banner"><div><h2>Face benchmarks</h2><p class="hint" style="margin:0">This run hasn't been scored against FFHQ and CelebA-HQ yet.</p><div id="rescore-status"></div></div><button class="btn primary" id="rescore">Score this run</button></div>`
      : `<div id="bench-banner"></div>`;
    if (!ready) return benchBanner($("#bench-banner"), () => route());
    $("#rescore").onclick = async () => {
      $("#rescore").disabled = true;
      const { job_id } = await api(`/api/runs/${run.id}/benchmarks`, { method: "POST" });
      while (true) {
        const j = await api(`/api/jobs/${job_id}`);
        $("#rescore-status").innerHTML = `<div class="progress"><div style="width:${(j.progress * 100).toFixed(1)}%"></div></div>`;
        if (j.state === "done") return route();
        if (j.state === "error") { $("#rescore-status").innerHTML = `<div class="error">${esc(j.message)}</div>`; return; }
        await new Promise((r) => setTimeout(r, 800));
      }
    };
    return;
  }
  const benches = Object.keys(BENCH_NAMES).filter((b) => run.sets.some((s) => s.bench?.[b]));
  const kidB = benches.filter((b) => run.sets.some((s) => s.bench?.[b]?.kid_mean != null));
  const cmmdB = benches.filter((b) => run.sets.some((s) => s.bench?.[b]?.cmmd != null));
  const small = run.sets.some((s) => s.n < 2048);
  area.innerHTML = `
    <div class="grid2" style="margin-bottom:18px">
      <div class="card"><h2>Face benchmarks</h2>
        <p class="hint">Every set scored at 256×256 against FFHQ (70k) and CelebA-HQ (30k). CMMD uses CLIP embeddings of 10k images per benchmark. Distance is per-image, averaged: 1.00× means as typical as an average benchmark image.</p>
        <div class="table-wrap"><table>
          <thead><tr><th>Set</th>${benches.map((b) => `<th class="num">FID<br>${BENCH_NAMES[b]}</th>`).join("")}${kidB.map((b) => `<th class="num">KID ×10³<br>${BENCH_NAMES[b]}</th>`).join("")}${cmmdB.map((b) => `<th class="num">CMMD<br>${BENCH_NAMES[b]}</th>`).join("")}${benches.map((b) => `<th class="num">Avg dist.<br>${BENCH_NAMES[b]}</th>`).join("")}</tr></thead>
          <tbody>${run.sets.map((s) => `<tr>
            <td><span class="swatch" style="background:${colorFor(s.label, s.role)}"></span>${esc(s.label)}${s.role === "real" ? ` <span class="tag">real</span>` : ""}</td>
            ${benches.map((b) => `<td class="num"><b>${fmt(s.bench?.[b]?.fid)}</b></td>`).join("")}
            ${kidB.map((b) => `<td class="num">${kidText(s.bench?.[b])}</td>`).join("")}
            ${cmmdB.map((b) => `<td class="num">${cmmdText(s.bench?.[b]?.cmmd)}</td>`).join("")}
            ${benches.map((b) => `<td class="num">${ratioText(s.bench?.[b]?.mean_ratio)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
        ${small ? `<p class="hint" style="margin-top:12px">Benchmark FIDs are only comparable with published numbers when a set has 50,000 images. With small sets they are inflated, so compare runs of equal size.</p>` : ""}
      </div>
      <div class="card"><h2>FID vs benchmarks, per set</h2><div class="chart-box"><canvas id="c-bench"></canvas></div></div>
    </div>
    <div class="card"><h2>Every image vs FFHQ and CelebA-HQ</h2>
      <p class="hint">One dot per image. Its distance from each benchmark's distribution: 1× is a typical benchmark face (the star). Farther up and right means less like real faces. Click a dot to see the image and its closest benchmark faces.</p>
      <div class="pca-layout"><div class="chart-box tall"><canvas id="c-bimg"></canvas></div>
        <div class="inspector" id="b-inspector"><span class="muted">Click a dot to inspect that image.</span></div></div></div>
    <div class="grid2" style="margin-bottom:18px">
      <div class="card"><h2>Closest benchmark matches</h2><p class="hint">Generated images with the most similar FFHQ or CelebA-HQ face. Near-duplicates (similarity above ~0.95) can mean the model memorised training images.</p><div class="pairs" id="closest"></div></div>
      <div class="card"><h2>Least face-like generated images</h2><p class="hint">Farthest from both benchmarks. Often artefacts, failed samples or non-face images.</p><div class="gallery" id="atypical"></div></div>
    </div>`;

  chart("c-bench", {
    type: "bar",
    data: { labels: run.sets.map((s) => s.label), datasets: benches.map((b, i) => ({ label: BENCH_NAMES[b], data: run.sets.map((s) => s.bench?.[b]?.fid ?? null), backgroundColor: i ? "#c23b80" : "#1f9e89", borderRadius: 4 })) },
    options: { scales: { y: { beginAtZero: true, title: { display: true, text: "FID (lower is better)" } } } },
  });

  const data = await api(`/api/runs/${run.id}/bench_images`);
  const both = benches.length === 2;
  const pts = (s) => s.points.filter((p) => (both ? p[0] != null && p[1] != null : (p[0] ?? p[1]) != null))
    .map((p) => (both ? { x: p[0], y: p[1], i: p[2] } : { x: p[2], y: p[0] ?? p[1], i: p[2] }));
  const c = chart("c-bimg", {
    type: "scatter",
    data: { datasets: [
      ...data.sets.map((s) => { const col = colorFor(s.label, s.role); return { label: s.label, data: pts(s), backgroundColor: alpha(col, 0.6), borderColor: "transparent", pointRadius: 3, pointHoverRadius: 6 }; }),
      both ? { label: "typical benchmark face", data: [{ x: 1, y: 1 }], pointStyle: "star", pointRadius: 12, borderColor: css("--ink"), backgroundColor: css("--ink"), borderWidth: 2 } : null,
    ].filter(Boolean) },
    options: {
      scales: both
        ? { x: { type: "logarithmic", title: { display: true, text: "Distance from FFHQ (× typical)" } }, y: { type: "logarithmic", title: { display: true, text: "Distance from CelebA-HQ (× typical)" } } }
        : { x: { title: { display: true, text: "Image index" } }, y: { type: "logarithmic", title: { display: true, text: `Distance from ${BENCH_NAMES[benches[0]]} (× typical)` } } },
      plugins: { tooltip: { callbacks: { label: (ctx) => `${ctx.dataset.label} #${ctx.raw.i ?? ""}` } } },
    },
  });
  c.options.onClick = (_, els) => {
    if (!els.length) return;
    const s = data.sets[els[0].datasetIndex];
    if (!s) return;
    inspectImage($("#b-inspector"), s.id, c.data.datasets[els[0].datasetIndex].data[els[0].index].i, s.label);
  };

  $("#closest").innerHTML = data.closest.length ? data.closest.map((m) => `
    <div class="pair" data-set="${m.set_id}" data-index="${m.index}" data-label="${esc(m.label)}">
      <img src="/api/sets/${m.set_id}/image/${m.index}?size=160" alt="${esc(m.label)} #${m.index}">
      <img src="/api/benchmarks/${m.bench}/image/${m.nn}" alt="${esc(m.bench_name)} #${m.nn}">
      <div class="mono ${m.sim > 0.95 ? "q-bad" : ""}">${fmt(m.sim, 3)}</div>
      <small class="muted">${esc(m.label)} #${m.index} ↔ ${esc(m.bench_name)} #${m.nn}</small></div>`).join("") : `<span class="muted">Needs the per-image benchmark references.</span>`;
  $$("#closest .pair").forEach((p) => (p.onclick = () => { inspectImage($("#b-inspector"), Number(p.dataset.set), Number(p.dataset.index), p.dataset.label); $("#b-inspector").scrollIntoView({ behavior: "smooth", block: "center" }); }));
  $("#atypical").innerHTML = data.atypical.map((m) => `
    <div class="thumb" data-ref="${m.set_id}:${m.index}" title="${esc(m.label)} #${m.index} · ${fmt(m.ratio, 2)}× typical">
      <img loading="lazy" src="/api/sets/${m.set_id}/image/${m.index}?size=200" alt="">
      <div class="name" style="opacity:1">${esc(m.label)} · ${fmt(m.ratio, 1)}×</div>
      <div class="pick"><button class="pa" data-slot="a">A</button><button class="pb" data-slot="b">B</button></div></div>`).join("");
  $("#atypical").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-slot]");
    if (!btn) return;
    const [sid, idx] = btn.closest(".thumb").dataset.ref.split(":").map(Number);
    const set = run.sets.find((s) => s.id === sid);
    pick(btn.dataset.slot, sid, idx, `${set.label} #${idx}`);
  });
  markSelected();
}

async function inspectImage(el, setId, index, label) {
  el.innerHTML = `<img src="/api/sets/${setId}/image/${index}?size=320" alt=""><div class="mono">${esc(label)} #${index}</div><div class="muted">Loading scores…</div>`;
  const sc = await api(`/api/sets/${setId}/image_scores/${index}`);
  el.innerHTML = `<img src="/api/sets/${setId}/image/${index}?size=320" alt="">
    <div class="mono" style="margin-bottom:6px">${esc(label)} #${index}</div>
    ${benchLines(sc)}
    <div class="row" style="gap:6px;margin-top:8px"><button class="btn small" data-slot="a">Use as A</button><button class="btn small" data-slot="b">Use as B</button></div>`;
  $$("button[data-slot]", el).forEach((b) => (b.onclick = () => pick(b.dataset.slot, setId, index, `${label} #${index}`)));
}

function benchLines(sc) {
  if (!sc || !Object.keys(sc).length) return `<div class="muted">Not scored against the benchmarks yet.</div>`;
  return Object.entries(sc).map(([k, v]) => `
    <div class="bench-line"><b>${esc(v.name)}</b> ${ratioText(v.ratio)} typical distance${v.pct != null ? `<br><span class="muted">farther than ${fmt(v.pct, 0)}% of ${esc(v.name)} images</span>` : ""}
    ${v.nn != null ? `<div class="nn"><img src="/api/benchmarks/${k}/image/${v.nn}" alt="Closest ${esc(v.name)} face"><span>Closest ${esc(v.name)} face<br><span class="mono">#${v.nn} · sim ${fmt(v.nn_sim, 3)}</span></span></div>` : ""}</div>`).join("");
}

/* ---------- Run detail ---------- */
async function viewRun(id) {
  const run = await api(`/api/runs/${id}`);
  const real = run.sets.find((s) => s.role === "real");
  const fakes = run.sets.filter((s) => s.role === "fake").sort((a, b) => a.fid - b.fid);
  const setLabel = (s) => (s.role === "real" && s.label !== "real" ? `${s.label} (real)` : s.label);

  view.innerHTML = `
    <div class="page-head"><div>
        <a href="#/" class="muted">← History</a>
        <h1>${esc(run.name || "Run #" + run.id)}</h1>
        <div class="muted">${fmtDate(run.created)} · ${esc(run.backbone)}${run.resize ? ` · resized ${run.resize}px` : ""}${run.limit_n ? ` · limit ${run.limit_n}` : ""}</div>
        <div class="muted mono" style="font-size:12px">reference: ${esc(real.path)}</div>
      </div>
      <button class="btn danger" id="del">Delete run</button></div>
    <div class="grid2" style="margin-bottom:18px">
      <div class="card"><h2>Scores</h2><div class="table-wrap"><table>
        <thead><tr><th>Set</th><th class="num">N</th><th class="num">FID</th><th class="num">KID ×10³</th><th class="num">CMMD</th><th>Quality</th></tr></thead>
        <tbody>
          <tr><td><span class="swatch" style="background:${REAL_COLOR}"></span>${esc(real.label)} <span class="tag">real</span></td><td class="num">${real.n}</td><td class="num">–</td><td class="num">–</td><td class="num">–</td><td></td></tr>
          ${fakes.map((s) => { const n = Math.min(s.n, real.n), [q, cls] = quality(s.fid, n); return `<tr>
            <td><span class="swatch" style="background:${colorFor(s.label)}"></span>${esc(s.label)}</td>
            <td class="num">${s.n}</td><td class="num"><b>${fmt(s.fid)}</b></td>
            <td class="num">${kidText(s)}</td>
            <td class="num">${cmmdText(s.cmmd)}</td>
            <td class="${cls}" title="${n < 10000 ? `A perfect generator scores about ${fmt(fidFloor(n), 1)} at N=${n}` : ""}">${q}${n < 10000 ? ` <span class="muted">(floor ≈${fidFloor(n).toFixed(0)})</span>` : ""}</td></tr>`; }).join("")}
        </tbody></table></div>
        ${run.sets.some((s) => s.n < 2048) ? `<p class="hint" style="margin-top:12px">Some sets have fewer than 2048 images, so FID is biased upward; the Quality column allows for this, and \"floor\" is what a perfect generator would score at that N. KID is unbiased and CMMD only slightly biased, so trust them more and compare FID only between runs with equal N.</p>` : ""}
      </div>
      <div class="card"><h2>FID by model</h2><div class="chart-box"><canvas id="c-fid"></canvas></div></div>
    </div>
    <div id="bench-area"></div>
    <div class="card"><h2>Feature-space map</h2>
      <p class="hint">Inception features projected to 2D (PCA, up to 400 points per set). Generated sets that overlap the grey real cloud match its distribution. Click a point to inspect it.</p>
      <div class="pca-layout"><div class="chart-box tall"><canvas id="c-pca"></canvas></div>
        <div class="inspector" id="inspector"><span class="muted">Click a point to preview the image here.</span></div></div></div>
    <div class="card"><h2>Images</h2><p class="hint">Hover a thumbnail and choose A or B to add it to the image comparison.</p>
      <div class="tabs" id="set-tabs">${run.sets.map((s, i) => `<button data-set="${s.id}" class="${i === 0 ? "active" : ""}">${esc(setLabel(s))} · ${s.n}</button>`).join("")}</div>
      <div class="gallery" id="gallery"></div>
      <div style="text-align:center;margin-top:14px"><button class="btn" id="more" hidden>Load more</button></div></div>`;

  $("#del").onclick = async () => {
    if (!confirm(`Delete run #${run.id} from history? Your image files are not touched.`)) return;
    await api(`/api/runs/${run.id}`, { method: "DELETE" });
    location.hash = "#/";
  };

  chart("c-fid", {
    type: "bar",
    data: { labels: fakes.map((s) => s.label), datasets: [{ label: "FID", data: fakes.map((s) => s.fid), backgroundColor: fakes.map((s) => colorFor(s.label)), borderRadius: 4 }] },
    options: { indexAxis: "y", plugins: { legend: { display: false } }, scales: { x: { beginAtZero: true, title: { display: true, text: "FID (lower is better)" } } } },
  });

  // Gallery
  const setsById = Object.fromEntries(run.sets.map((s) => [s.id, s]));
  let current = run.sets[0].id, offset = 0;
  async function loadGallery(reset) {
    if (reset) { offset = 0; $("#gallery").innerHTML = ""; }
    const page = await api(`/api/sets/${current}/files?offset=${offset}&limit=60`);
    const label = setsById[current].label;
    $("#gallery").insertAdjacentHTML("beforeend", page.items.map((it) => `
      <div class="thumb" data-ref="${current}:${it.index}">
        <img loading="lazy" src="/api/sets/${current}/image/${it.index}?size=200" alt="${esc(it.name)}">
        <div class="name">${esc(it.name)}</div>
        <div class="pick"><button class="pa" data-slot="a">A</button><button class="pb" data-slot="b">B</button></div>
      </div>`).join(""));
    offset += page.items.length;
    $("#more").hidden = offset >= page.total;
    markSelected();
  }
  $("#gallery").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-slot]");
    if (!btn) return;
    const [sid, idx] = btn.closest(".thumb").dataset.ref.split(":").map(Number);
    pick(btn.dataset.slot, sid, idx, `${setsById[sid].label} #${idx}`);
  });
  $("#set-tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    $$("#set-tabs button").forEach((x) => x.classList.toggle("active", x === b));
    current = Number(b.dataset.set);
    loadGallery(true);
  });
  $("#more").onclick = () => loadGallery(false);
  loadGallery(true);

  renderRunBench(run);

  // PCA map
  const pca = await api(`/api/runs/${id}/pca`);
  const pcaChart = chart("c-pca", pcaConfig(pca));
  pcaChart.options.onClick = (_, els) => {
    if (!els.length) return;
    const ds = pca.sets[els[0].datasetIndex];
    if (!ds) return;
    const idx = ds.points[els[0].index][2];
    const label = `${ds.label} #${idx}`;
    $("#inspector").innerHTML = `<img src="/api/sets/${ds.id}/image/${idx}?size=320" alt="">
      <div class="mono" style="margin-bottom:8px">${esc(label)}</div>
      <div class="row" style="gap:6px"><button class="btn small" data-slot="a">Use as A</button><button class="btn small" data-slot="b">Use as B</button></div>`;
    $$("#inspector button").forEach((b) => (b.onclick = () => pick(b.dataset.slot, ds.id, idx, label)));
  };
}

function pcaConfig(pca, extra = []) {
  const ev = pca.explained.map((v) => (v * 100).toFixed(1));
  return {
    type: "scatter",
    data: {
      datasets: [
        ...pca.sets.map((s) => {
          const c = colorFor(s.label, s.role);
          return { label: s.role === "real" && s.label !== "real" ? `${s.label} (real)` : s.label, data: s.points.map(([x, y]) => ({ x, y })),
            backgroundColor: alpha(c, s.role === "real" ? 0.5 : 0.6), borderColor: "transparent", pointRadius: 3, pointHoverRadius: 6 };
        }),
        ...extra,
      ],
    },
    options: {
      scales: { x: { title: { display: true, text: `PC1 (${ev[0]}% var)` } }, y: { title: { display: true, text: `PC2 (${ev[1]}% var)` } } },
      plugins: { tooltip: { callbacks: { label: (c) => c.dataset.label } } },
    },
  };
}

/* ---------- Uploading (any image format) ---------- */
const IMAGE_EXT = /\.(png|jpe?g|jpe|jfif|webp|bmp|dib|tiff?|gif|heic|heif|hif|avif|jp2|j2k|jpx|ico|icns|tga|ppm|pgm|pbm|pnm|pfm|dds|psd|pcx|sgi|rgb|qoi|xbm|eps|svg|svgz|cr2|cr3|nef|nrw|arw|srf|sr2|dng|raf|orf|rw2|pef|srw|x3f|3fr|iiq|rwl|erf|kdc|mrw)$/i;
const isImage = (f) => (f.type && f.type.startsWith("image/")) || IMAGE_EXT.test(f.name);
const ACCEPT = "image/*,.heic,.heif,.avif,.dng,.cr2,.cr3,.nef,.arw,.raf,.orf,.rw2,.psd,.tga,.jp2,.qoi,.svg";

// Last resort for formats the server can't decode (e.g. SVG): let the browser rasterise it.
async function browserToPng(file) {
  const url = URL.createObjectURL(file);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    const w = img.naturalWidth || 1024, h = img.naturalHeight || 1024;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
    ctx.drawImage(img, 0, 0, w, h);
    const blob = await new Promise((r) => c.toBlob(r, "image/png"));
    return new File([blob], file.name.replace(/\.[^.]+$/, "") + ".png", { type: "image/png" });
  } finally {
    URL.revokeObjectURL(url);
  }
}

// Collect files from a drop, including folders dropped from Finder.
async function filesFromDrop(dt) {
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...dt.files];
  const out = [];
  async function walk(entry) {
    if (entry.isFile) out.push(await new Promise((res, rej) => entry.file(res, rej)));
    else if (entry.isDirectory) {
      const reader = entry.createReader();
      let batch;
      do {
        batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        for (const e of batch) await walk(e);
      } while (batch.length);
    }
  }
  for (const e of entries) await walk(e);
  return out;
}

function wireDrop(el, onFiles) {
  el.addEventListener("dragover", (e) => { e.preventDefault(); el.classList.add("drag"); });
  el.addEventListener("dragleave", () => el.classList.remove("drag"));
  el.addEventListener("drop", async (e) => {
    e.preventDefault();
    el.classList.remove("drag");
    onFiles(await filesFromDrop(e.dataTransfer));
  });
}

async function uploadSingle(file) {
  const send = async (f) => {
    const fd = new FormData();
    fd.append("file", f);
    return api("/api/upload/image", { method: "POST", body: fd });
  };
  try {
    return await send(file);
  } catch (e) {
    let png;
    try { png = await browserToPng(file); } catch { throw e; }
    const r = await send(png);
    return { ...r, name: file.name };
  }
}

/* ---------- New run ---------- */
let setSeq = 0;
function setCardHTML(kind) {
  const id = `s${++setSeq}`;
  const isReal = kind === "real";
  return `
  <div class="card set-card" data-kind="${kind}" id="${id}">
    <div class="set-head">
      <h2>${isReal ? "Real images <span class=\"muted\">(reference)</span>" : "Generated images"}</h2>
      ${isReal ? "" : `<button type="button" class="btn small remove-set" aria-label="Remove this set">Remove</button>`}
    </div>
    <div class="tabs src-tabs">
      <button type="button" data-src="upload" class="active">Upload</button>
      <button type="button" data-src="previous">Reuse from history</button>
      <button type="button" data-src="path">Folder path</button>
    </div>
    <div class="src src-upload">
      <div class="field label-field"><label>Name <span class="muted">(${isReal ? "shown in the results" : "same name across runs = same line on the history chart"})</span></label>
        <input type="text" class="set-label" value="${isReal ? "real" : "model_" + setSeq}"></div>
      <div class="dropzone">
        <div><b>Drop images or a folder here</b><div class="muted">Any format: JPEG, PNG, WebP, HEIC, AVIF, TIFF, GIF, RAW, SVG…</div></div>
        <div class="row" style="justify-content:center;gap:8px">
          <label class="btn primary">Choose images<input type="file" class="pick-files" multiple accept="${ACCEPT}" hidden></label>
          <label class="btn">Choose folder<input type="file" class="pick-folder" webkitdirectory hidden></label>
        </div>
      </div>
      <div class="picked muted"></div>
      <div class="strip"></div>
    </div>
    <div class="src src-previous" hidden><select class="prev-select"></select></div>
    <div class="src src-path" hidden><input type="text" class="path-input" placeholder="/Users/you/data/${isReal ? "real" : "generated"}"></div>
  </div>`;
}

function wireSetCard(card, prevSets) {
  card._files = [];
  const setFiles = (files, folderName) => {
    const imgs = files.filter(isImage);
    card._files = imgs;
    const skipped = files.length - imgs.length;
    $(".picked", card).textContent = imgs.length
      ? `${imgs.length} image${imgs.length === 1 ? "" : "s"} selected${skipped ? ` · ${skipped} non-image file${skipped === 1 ? "" : "s"} ignored` : ""}`
      : "No images found in that selection.";
    if (folderName && card.dataset.kind === "fake") $(".set-label", card).value = folderName;
    const strip = $(".strip", card);
    strip.querySelectorAll("img").forEach((i) => URL.revokeObjectURL(i.src));
    strip.innerHTML = "";
    for (const f of imgs.slice(0, 12)) {
      const im = document.createElement("img");
      im.src = URL.createObjectURL(f);
      im.alt = f.name;
      im.onerror = () => { im.replaceWith(Object.assign(document.createElement("span"), { className: "noprev", textContent: f.name.split(".").pop().toUpperCase() })); };
      strip.appendChild(im);
    }
  };
  $(".pick-files", card).onchange = (e) => setFiles([...e.target.files]);
  $(".pick-folder", card).onchange = (e) => {
    const files = [...e.target.files];
    setFiles(files, files[0]?.webkitRelativePath.split("/")[0]);
  };
  wireDrop($(".dropzone", card), (files) => setFiles(files));
  $$(".src-tabs button", card).forEach((b) => (b.onclick = () => {
    $$(".src-tabs button", card).forEach((x) => x.classList.toggle("active", x === b));
    $$(".src", card).forEach((s) => (s.hidden = !s.classList.contains(`src-${b.dataset.src}`)));
  }));
  $(".prev-select", card).innerHTML = prevSets.length
    ? prevSets.map((s) => `<option value="${esc(s.path)}">${esc(s.label)} · ${s.n} images · ${s.role} · from ${esc(s.runName)}</option>`).join("")
    : `<option value="">No sets in history yet</option>`;
  if (card.dataset.kind === "real") {
    const firstReal = prevSets.find((s) => s.role === "real");
    if (firstReal) $(".prev-select", card).value = firstReal.path;
  }
  $(".remove-set", card)?.addEventListener("click", () => card.remove());
}

async function viewNew() {
  const runs = await getRuns(true);
  const seen = new Set();
  const prevSets = [];
  for (const r of runs.slice().reverse()) for (const s of r.sets) {
    if (seen.has(s.path)) continue;
    seen.add(s.path);
    prevSets.push({ ...s, runName: r.name || `run #${r.id}` });
  }

  view.innerHTML = `
    <div class="page-head"><div><h1>New evaluation</h1><div class="muted">Upload real images and one or more sets of generated images to score them</div></div></div>
    <form id="run-form">
      <div class="card"><div class="field" style="margin:0"><label for="f-name">Run name <span class="muted">(optional)</span></label><input type="text" id="f-name" placeholder="e.g. epoch 50, CFG 7.5"></div></div>
      <div id="sets">${setCardHTML("real")}${setCardHTML("fake")}</div>
      <p><button type="button" class="btn" id="add-set">+ Add another generated set</button></p>
      <div class="card">
        <div class="row">
          <div class="field"><label for="f-resize">Resize to N×N <span class="muted">(optional; mixed sizes are auto-resized to 299)</span></label><input type="number" id="f-resize" min="16" placeholder="auto"></div>
          <div class="field"><label for="f-limit">Max images per set</label><input type="number" id="f-limit" min="2" placeholder="all"></div>
          <div class="field"><label>&nbsp;</label><label class="check"><input type="checkbox" id="f-kid" checked> Compute KID</label></div>
          <div class="field"><label>&nbsp;</label><label class="check" title="CLIP-based metric (Jayasumana et al. 2024). Downloads a 1.7 GB model on first use."><input type="checkbox" id="f-cmmd" checked> Compute CMMD</label></div>
        </div>
        <button class="btn primary" type="submit">Run evaluation</button>
        <div id="job" style="margin-top:16px"></div>
      </div>
    </form>`;
  $$(".set-card").forEach((c) => wireSetCard(c, prevSets));
  $("#add-set").onclick = () => {
    $("#sets").insertAdjacentHTML("beforeend", setCardHTML("fake"));
    wireSetCard($("#sets").lastElementChild, prevSets);
  };

  $("#run-form").onsubmit = async (e) => {
    e.preventDefault();
    const btn = $("#run-form button[type=submit]");
    const box = $("#job");
    const status = (frac, msg) => (box.innerHTML = `<div class="progress"><div style="width:${(frac * 100).toFixed(1)}%"></div></div><div class="muted">${esc(msg)}</div>`);
    const cards = $$(".set-card");
    btn.disabled = true;
    try {
      // 1. Validate and upload what needs uploading
      const token = [...crypto.getRandomValues(new Uint8Array(8))].map((b) => b.toString(16).padStart(2, "0")).join("");
      const totalFiles = cards.reduce((n, c) => n + (srcOf(c) === "upload" ? c._files.length : 0), 0);
      let done = 0;
      const warnings = [];
      const folders = [];
      for (const [ci, card] of cards.entries()) {
        const name = ci === 0 ? "Real images" : `Generated set ${ci}`;
        const src = srcOf(card);
        if (src === "path") {
          const p = $(".path-input", card).value.trim();
          if (!p) throw new Error(`${name}: enter a folder path`);
          folders.push(p);
        } else if (src === "previous") {
          const p = $(".prev-select", card).value;
          if (!p) throw new Error(`${name}: there is nothing in history to reuse yet`);
          folders.push(p);
        } else {
          const files = card._files;
          if (files.length < 2) throw new Error(`${name}: choose at least 2 images (FID needs a set; use Compare for single images)`);
          const label = $(".set-label", card).value.trim() || (ci === 0 ? "real" : `model_${ci}`);
          let folder = null, saved = 0;
          for (let i = 0; i < files.length; i += 16) {
            const chunk = files.slice(i, i + 16);
            const res = await postSetChunk(token, label, chunk);
            let failed = res.failed;
            folder = res.folder; saved += res.saved;
            if (failed.length) {
              // Retry the ones the server couldn't decode, converted by the browser
              const retry = [];
              for (const f of chunk.filter((f) => failed.includes(f.name))) {
                try { retry.push(await browserToPng(f)); } catch { warnings.push(f.name); }
              }
              if (retry.length) {
                const r2 = await postSetChunk(token, label, retry);
                saved += r2.saved;
                warnings.push(...r2.failed);
              }
            }
            done += chunk.length;
            status((done / Math.max(1, totalFiles)) * 0.5, `Uploading ${label}: ${Math.min(i + 16, files.length)} / ${files.length}`);
          }
          if (saved < 2) throw new Error(`${name}: none of the selected files could be read as images`);
          folders.push(folder);
        }
      }
      if (folders.length < 2) throw new Error("Add at least one generated set");

      // 2. Start the evaluation
      const num = (id) => ($(id).value ? Number($(id).value) : null);
      const body = { name: $("#f-name").value.trim() || null, real: folders[0], fakes: folders.slice(1),
        resize: num("#f-resize"), limit: num("#f-limit"), kid: $("#f-kid").checked, cmmd: $("#f-cmmd").checked };
      const { job_id } = await api("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      const base = totalFiles ? 0.5 : 0;
      while (true) {
        const j = await api(`/api/jobs/${job_id}`);
        status(base + j.progress * (1 - base), j.message + (warnings.length ? ` · skipped ${warnings.length} unreadable file(s)` : ""));
        if (j.state === "done") { location.hash = `#/run/${j.run_id}`; return; }
        if (j.state === "error") throw new Error(j.message);
        await new Promise((r) => setTimeout(r, 700));
      }
    } catch (err) {
      box.innerHTML = `<div class="error">${esc(err.message)}</div>`;
      btn.disabled = false;
    }
  };
}
const srcOf = (card) => $(".src-tabs button.active", card).dataset.src;
async function postSetChunk(token, label, files) {
  const fd = new FormData();
  fd.append("token", token);
  fd.append("label", label);
  for (const f of files) fd.append("files", f, f.name);
  return api("/api/upload/set", { method: "POST", body: fd });
}

/* ---------- Compare ---------- */
async function viewCompare(params) {
  const runs = await getRuns(true);
  // Deep link: #/compare?a=<set>:<index>&b=<set>:<index>&run=<id>
  for (const k of ["a", "b"]) {
    const m = /^(\d+):(\d+)$/.exec(params.get(k) || "");
    if (!m) continue;
    const set = runs.flatMap((r) => r.sets).find((s) => s.id === Number(m[1]));
    picks[k] = { ref: params.get(k), src: `/api/sets/${m[1]}/image/${m[2]}?size=480`, label: `${set?.label ?? "set " + m[1]} #${m[2]}` };
  }
  savePicks();
  const refRun = (slot) => {
    const sid = picks[slot]?.ref && Number(picks[slot].ref.split(":")[0]);
    return sid ? runs.find((r) => r.sets.some((s) => s.id === sid)) : null;
  };
  const linked = runs.find((r) => r.id === Number(params.get("run")));
  const defaultRun = linked || refRun("a") || refRun("b") || runs[runs.length - 1];

  view.innerHTML = `
    <div class="page-head"><div><h1>Compare two images</h1>
      <div class="muted">Upload any two images, or pick them from a run's gallery or feature map. You can also drag files in or paste with ⌘V.</div></div></div>
    <div class="slots">${["a", "b"].map((k) => `
      <div class="slot ${k}" data-slot="${k}"><h3>Image ${k.toUpperCase()}</h3>
        <label class="preview dropzone-slot" id="pv-${k}" title="Click to upload">
          ${picks[k] ? `<img src="${esc(picks[k].src)}" alt="">` : `<span><b>Click to upload</b><br>or drop an image here</span>`}
          <input type="file" accept="${ACCEPT}" id="file-${k}" hidden>
        </label>
        <div class="meta" id="meta-${k}">${esc(picks[k]?.label || "")}</div>
        <div class="row" style="gap:8px">
          <label class="btn primary small" for="file-${k}">Upload image</label>
          ${picks[k] ? `<button type="button" class="btn small" data-clear="${k}">Clear</button>` : ""}
        </div>
      </div>`).join("")}</div>
    <div class="card" style="margin-top:18px"><div class="row" style="align-items:flex-end">
      <div class="field" style="margin:0"><label for="ctx">Reference run <span class="muted">(for the feature map and real-pair baseline)</span></label>
        <select id="ctx"><option value="">None</option>${runs.slice().reverse().map((r) => `<option value="${r.id}" ${r.id === defaultRun?.id ? "selected" : ""}>${esc(r.name || "Run #" + r.id)} · #${r.id}</option>`).join("")}</select></div>
      <div style="flex:0"><button class="btn primary" id="go">Compare</button></div></div></div>
    <div id="results"></div>`;

  async function setSlot(k, file) {
    if (!file) return;
    $(`#pv-${k}`).innerHTML = `<span class="muted">Reading ${esc(file.name)}…</span>`;
    try {
      const r = await uploadSingle(file);
      const uid = r.ref.slice(2);
      picks[k] = { ref: r.ref, src: `/api/uploads/${uid}/image?size=480`, label: `${r.name} · ${r.width}×${r.height}` };
      savePicks();
      viewCompare(new URLSearchParams());
    } catch (e) {
      $(`#pv-${k}`).innerHTML = `<span class="error">${esc(e.message)}</span>`;
    }
  }
  for (const k of ["a", "b"]) {
    $(`#file-${k}`).onchange = (e) => setSlot(k, e.target.files[0]);
    wireDrop($(`.slot.${k}`), (files) => setSlot(k, files.find(isImage) || files[0]));
  }
  $$("[data-clear]").forEach((b) => (b.onclick = () => { picks[b.dataset.clear] = null; savePicks(); viewCompare(new URLSearchParams()); }));
  document.onpaste = (e) => {
    if (!location.hash.startsWith("#/compare")) return;
    const file = [...(e.clipboardData?.files || [])].find(isImage);
    if (file) setSlot(!picks.a ? "a" : !picks.b ? "b" : "b", file);
  };
  $("#go").onclick = runCompare;
  if (picks.a && picks.b) runCompare();
}

async function runCompare() {
  const out = $("#results");
  if (!picks.a || !picks.b) { out.innerHTML = `<div class="card error">Choose both image A and image B first.</div>`; return; }
  const fd = new FormData();
  for (const k of ["a", "b"]) fd.append(`${k}_ref`, picks[k].ref);
  if ($("#ctx").value) fd.append("run_id", $("#ctx").value);
  $("#go").disabled = true;
  out.innerHTML = `<div class="card muted">Extracting features…</div>`;
  try {
    const r = await api("/api/compare", { method: "POST", body: fd });
    renderCompare(r);
  } catch (e) {
    out.innerHTML = `<div class="card error">${esc(e.message)}</div>`;
  } finally {
    $("#go").disabled = false;
  }
}

function renderCompare(r) {
  const m = r.metrics;
  const A = css("--a"), B = css("--b");
  const tile = (name, value, frac, note, digits = 3) => `
    <div class="tile"><span>${name}</span><b>${value == null ? "–" : fmt(value, digits)}</b>
      ${frac != null ? `<div class="bar"><div style="width:${Math.max(0, Math.min(1, frac)) * 100}%"></div></div>` : ""}
      <small>${note}</small></div>`;

  let verdict;
  if (r.reference) {
    const p = r.reference.percentile;
    verdict = `In Inception feature space this pair is <b>more similar than ${p.toFixed(1)}%</b> of random pairs of real images from <span class="mono">${esc(r.reference.set_label)}</span>. ` +
      (p > 95 ? "That is unusually close, which can point to near-duplicates or memorization." : p < 5 ? "That is unusually far apart." : "That is within the normal range of variation.");
  } else {
    verdict = `Feature cosine similarity is <b>${fmt(m.feature_cosine, 3)}</b>. Choose a reference run to see how this compares with typical real-image pairs.`;
  }

  $("#results").innerHTML = `
    <div class="verdict">${verdict}</div>
    <div class="tiles">
      ${tile("Feature cosine", m.feature_cosine, m.feature_cosine, "Inception-V3 2048-d embedding similarity. 1 means identical as the FID network sees them.")}
      ${tile("Feature Pearson r", m.feature_pearson, m.feature_pearson, "Linear correlation of the two feature vectors (the scatter plot below).")}
      ${tile("SSIM", m.ssim, m.ssim, "Structural similarity of pixel layout and luminance at 256×256.")}
      ${tile("Colour overlap", m.hist_overlap, m.hist_overlap, "Mean RGB histogram intersection. 1 means identical colour distributions.")}
      ${tile("Feature L2", m.feature_l2, null, "Euclidean distance between embeddings. Lower is more similar.", 2)}
      ${tile("PSNR (dB)", m.psnr, null, "Pixel fidelity. Above 30 dB is near-identical; most different images score under 15.", 1)}
    </div>
    ${benchCompareHTML(r)}
    <div class="grid2" style="margin-bottom:18px">
      <div class="card"><h2>Feature scatter: A vs B</h2><p class="hint">Each dot is one of 2048 Inception features. Points on the diagonal mean the images agree.</p><div class="chart-box"><canvas id="c-scatter"></canvas></div></div>
      <div class="card"><h2>Colour distributions</h2><p class="hint">RGB histograms. A is solid and B is dashed.</p><div class="chart-box"><canvas id="c-hist"></canvas></div></div>
      ${r.reference ? `<div class="card"><h2>Where this pair sits</h2><p class="hint">Cosine similarity of 3000 random real-image pairs. The highlighted bin contains A↔B (${fmt(m.feature_cosine, 3)}).</p><div class="chart-box"><canvas id="c-ref"></canvas></div></div>` : ""}
      ${r.pca ? `<div class="card"><h2>Position in feature space</h2><p class="hint">A and B as stars on the reference run's PCA map.</p><div class="chart-box"><canvas id="c-cpca"></canvas></div></div>` : ""}
    </div>`;

  drawBenchCompare(r);
  const fa = r.features.a, fb = r.features.b;
  const maxv = Math.max(...fa, ...fb);
  chart("c-scatter", {
    type: "scatter",
    data: { datasets: [
      { label: "features", data: fa.map((x, i) => ({ x, y: fb[i] })), backgroundColor: alpha(css("--accent").length === 7 ? css("--accent") : "#2f5bea", 0.45), pointRadius: 2 },
      { label: "y = x", type: "line", data: [{ x: 0, y: 0 }, { x: maxv, y: maxv }], borderColor: css("--muted"), borderDash: [4, 4], pointRadius: 0, borderWidth: 1 },
    ] },
    options: { plugins: { legend: { display: false }, tooltip: { enabled: false } },
      scales: { x: { title: { display: true, text: "Image A activation" }, min: 0 }, y: { title: { display: true, text: "Image B activation" }, min: 0 } } },
  });

  const bins = r.histograms.r.a.length;
  const chColors = { r: "#d1453b", g: "#2e9e57", b: "#3a6fd8" };
  chart("c-hist", {
    type: "line",
    data: {
      labels: Array.from({ length: bins }, (_, i) => Math.round(((i + 0.5) / bins) * 255)),
      datasets: ["r", "g", "b"].flatMap((c) => [
        { label: `${c.toUpperCase()} · A`, data: r.histograms[c].a, borderColor: chColors[c], pointRadius: 0, borderWidth: 2, tension: 0.3 },
        { label: `${c.toUpperCase()} · B`, data: r.histograms[c].b, borderColor: chColors[c], borderDash: [5, 4], pointRadius: 0, borderWidth: 2, tension: 0.3 },
      ]),
    },
    options: { interaction: { mode: "index", intersect: false },
      scales: { x: { title: { display: true, text: "Intensity" }, ticks: { maxTicksLimit: 8 } }, y: { title: { display: true, text: "Fraction of pixels" }, beginAtZero: true } } },
  });

  if (r.reference) {
    const { counts, edges } = r.reference;
    const hit = edges.findIndex((e, i) => i < counts.length && m.feature_cosine >= e && m.feature_cosine <= edges[i + 1]);
    chart("c-ref", {
      type: "bar",
      data: { labels: counts.map((_, i) => ((edges[i] + edges[i + 1]) / 2).toFixed(3)),
        datasets: [{ label: "real pairs", data: counts, backgroundColor: counts.map((_, i) => (i === hit ? B : alpha(REAL_COLOR, 0.6))), barPercentage: 1, categoryPercentage: 1 }] },
      options: { plugins: { legend: { display: false }, title: { display: hit < 0, text: m.feature_cosine > edges[edges.length - 1] ? "A↔B is more similar than every sampled pair →" : "← A↔B is less similar than every sampled pair" } },
        scales: { x: { title: { display: true, text: "Cosine similarity" }, ticks: { maxTicksLimit: 8 } }, y: { title: { display: true, text: "Pairs" } } } },
    });
  }

  if (r.pca) {
    const star = (label, color, pt) => ({ label, data: [{ x: pt[0], y: pt[1] }], pointStyle: "star", pointRadius: 14, pointHoverRadius: 16, borderColor: color, backgroundColor: color, borderWidth: 3 });
    chart("c-cpca", pcaConfig(r.pca, [star("Image A", A, r.pca.a), star("Image B", B, r.pca.b)]));
  }
}

route();

/* ---------- Compare: benchmark section ---------- */
function benchCompareHTML(r) {
  const keys = Object.keys(r.bench?.a || {});
  if (!keys.length) return `<div class="card muted" style="margin-bottom:18px">Set up the FFHQ / CelebA-HQ benchmarks (History page) to also score both images against them.</div>`;
  return `<div class="grid2" style="margin-bottom:18px">
    <div class="card"><h2>Against the face benchmarks</h2>
      <p class="hint">Each image's distance from FFHQ and CelebA-HQ. 1× is a typical benchmark face (dashed line).</p>
      <div class="chart-box"><canvas id="c-bcmp"></canvas></div></div>
    <div class="card"><h2>Benchmark details</h2><div class="slots">
      ${["a", "b"].map((k) => `<div><h3 class="mono" style="margin:0 0 8px;color:var(--${k})">Image ${k.toUpperCase()}</h3>${benchLines(r.bench[k])}</div>`).join("")}
    </div></div></div>`;
}
function drawBenchCompare(r) {
  const keys = Object.keys(r.bench?.a || {});
  if (!keys.length) return;
  chart("c-bcmp", {
    type: "bar",
    data: { labels: keys.map((k) => BENCH_NAMES[k]),
      datasets: [
        { label: "Image A", data: keys.map((k) => r.bench.a[k].ratio), backgroundColor: css("--a"), borderRadius: 4 },
        { label: "Image B", data: keys.map((k) => r.bench.b[k].ratio), backgroundColor: css("--b"), borderRadius: 4 },
        { label: "typical benchmark face", type: "line", data: keys.map(() => 1), borderColor: css("--muted"), borderDash: [5, 4], pointRadius: 0, borderWidth: 1.5 },
      ] },
    options: { scales: { y: { type: "logarithmic", title: { display: true, text: "Distance (× typical, log)" } } } },
  });
}

/* ---------- Results from the command-line tools (tools/*.py) ---------- */
const FMR_MODELS = { "arcface-r50": "ArcFace R50", "arcface-mbf": "ArcFace MobileFace", sface: "OpenCV SFace" };
const FMR_POINTS = { "fmr_0.001": "FMR 1e-3", "fmr_0.0001": "FMR 1e-4", opencv_default: "OpenCV default 0.363" };
const CONDITIONS = { clean: "Clean", "cctv-lowres": "CCTV low-res", "cctv-blur": "CCTV blur", "night-ir": "Night IR" };
const pct = (v, d = 1) => (v == null ? "–" : `${(v * 100).toFixed(d)}%`);
const tsText = (t) => (t ? new Date(t * 1000).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "–");
let resState = { model: "arcface-r50", point: "fmr_0.001", coll: "all", sort: "ffhq", match: null };
try { resState = { ...resState, ...JSON.parse(localStorage.getItem("fidlab-results") || "{}") }; } catch {}
const saveRes = () => { try { localStorage.setItem("fidlab-results", JSON.stringify(resState)); } catch {} };

async function viewResults() {
  const r = await api("/api/results");
  const fmr = r.face_fmr;
  if (!r.rows.length && !fmr && !r.perturbation) {
    view.innerHTML = `<div class="card empty-state"><h1>No tool results yet</h1>
      <p class="muted">Results from <code>tools/ingest_reference_sets.py</code> and <code>tools/face_fmr.py</code> show up here.</p></div>`;
    return;
  }
  const fmrSets = fmr ? Object.keys(fmr.sets) : [];
  const aiSets = fmrSets.filter((s) => !/real|stranger/i.test(s));
  view.innerHTML = `
    <div class="page-head"><div><h1>Tool results</h1>
      <div class="muted">Reference-set benchmarks, perturbation tests and the face false-match test, read from <span class="mono">data/</span></div></div></div>
    <div class="stats">
      <div class="stat"><span>Reference collections</span><b>${r.collections.length}</b><small>${esc(r.collections.map((c) => c.name).join(", "))}</small></div>
      <div class="stat"><span>Models scored</span><b>${r.rows.length}</b><small>FID / KID / CMMD vs FFHQ and CelebA-HQ</small></div>
      ${fmr ? `<div class="stat"><span>Face sets tested</span><b>${fmrSets.length}</b><small>${aiSets.length} AI · ${fmrSets.length - aiSets.length} real · ${tsText(r.face_fmr_updated)}</small></div>` : ""}
    </div>
    ${fmr ? `<div class="card" id="res-fmr"></div>` : ""}
    ${r.rows.length ? `<div class="card" id="res-bench"></div>` : ""}
    ${r.perturbation ? `<div class="card" id="res-pert"></div>` : ""}`;
  if (fmr) renderFmr(fmr, r.face_fmr_matches);
  if (r.rows.length) renderRefBench(r);
  if (r.perturbation) renderPerturb(r.perturbation);
}

function renderFmr(fmr, matches) {
  const el = $("#res-fmr");
  const sets = Object.keys(fmr.sets);
  const points = Object.keys(fmr.thresholds[resState.model] || {});
  if (!points.includes(resState.point)) resState.point = points[0];
  const cell = (set, cond) => fmr.sets[set][cond]?.[resState.model]?.[resState.point];
  const isReal = (s) => /real|stranger/i.test(s);
  const matchKey = (s) => `${s.replace("/", "__").replace(/ \(.*\)$/, "")}__${resState.model}.jpg`;
  const available = sets.filter((s) => matches.includes(matchKey(s)));
  if (!available.includes(resState.match)) resState.match = available.find((s) => !isReal(s)) || available[0] || null;
  saveRes();

  el.innerHTML = `
    <div class="set-head"><h2>Face false-match test</h2><span class="muted mono" style="font-size:12px">tools/face_fmr.py</span></div>
    <p class="hint">Do AI-generated faces set off a face-recognition watchlist (1,000 real FFHQ people) more often than real strangers do?
      Alarm rate = share of probe faces that match anyone on the watchlist. The threshold is fixed on real strangers, so their row is the baseline.</p>
    <details style="margin:-4px 0 14px"><summary class="muted" style="cursor:pointer;font-size:13px">Protocol</summary>
      <pre class="mono" style="font-size:12px;white-space:pre-wrap;color:var(--muted)">${esc(fmr.protocol)}</pre></details>
    <div class="row" style="gap:12px;margin-bottom:6px">
      <div class="tabs" id="fmr-model">${Object.entries(FMR_MODELS).map(([k, v]) => `<button data-v="${k}" class="${k === resState.model ? "active" : ""}">${v}</button>`).join("")}</div>
      <div class="tabs" id="fmr-point">${points.map((k) => `<button data-v="${k}" class="${k === resState.point ? "active" : ""}">${FMR_POINTS[k] || k} · ${fmt(fmr.thresholds[resState.model][k], 3)}</button>`).join("")}</div>
    </div>
    <div class="chart-box"><canvas id="c-fmr"></canvas></div>
    <div class="table-wrap" style="margin-top:14px"><table>
      <thead><tr><th>Probe set</th><th class="num">Detected</th>${Object.values(CONDITIONS).map((c) => `<th class="num">${c}<br>alarm · × real</th>`).join("")}<th class="num">Mean top-1<br>similarity</th></tr></thead>
      <tbody>${sets.map((s) => `<tr${isReal(s) ? ' class="muted"' : ""}>
        <td><span class="swatch" style="background:${isReal(s) ? REAL_COLOR : colorFor(s)}"></span>${esc(s)}</td>
        <td class="num">${pct(fmr.sets[s].clean?.detected)}</td>
        ${Object.keys(CONDITIONS).map((c) => { const v = cell(s, c); const x = v?.alarm_vs_real_strangers;
          return `<td class="num">${pct(v?.alarm_rate)} <span class="${x > 1.5 ? "q-bad" : x > 1.1 ? "q-warn" : "muted"}">${x == null ? "" : fmt(x, 2) + "×"}</span></td>`; }).join("")}
        <td class="num">${fmt(fmr.sets[s].clean?.[resState.model]?.mean_top1_sim, 3)}</td></tr>`).join("")}</tbody></table></div>
    <p class="hint" style="margin-top:10px">${fmr.gallery_detected} watchlist faces enrolled · ${fmr.strangers_dropped_as_same_person} strangers dropped as likely the same person as a watchlist face.</p>
    ${available.length ? `<h2 style="margin-top:18px">Closest matches</h2>
      <p class="hint">The 8 highest-similarity probe → watchlist pairs for the selected set under ${FMR_MODELS[resState.model]}.</p>
      <select id="fmr-match" style="max-width:420px;margin-bottom:10px">${available.map((s) => `<option ${s === resState.match ? "selected" : ""}>${esc(s)}</option>`).join("")}</select>
      <img id="fmr-match-img" alt="Closest probe and watchlist face pairs" style="width:100%;border-radius:8px;display:block" src="/api/results/face_fmr/match/${encodeURIComponent(matchKey(resState.match))}">
      <div class="mono muted" id="fmr-match-sims" style="font-size:12px;margin-top:6px"></div>` : ""}`;

  const sims = () => { const t = fmr.sets[resState.match]?.clean?.[resState.model]?.top_pairs_sim; $("#fmr-match-sims") && ($("#fmr-match-sims").textContent = t ? "similarity: " + t.map((v) => fmt(v, 3)).join(" · ") : ""); };
  sims();
  chart("c-fmr", {
    type: "bar",
    data: { labels: sets.map((s) => s.replace(/ \(.*\)$/, "")),
      datasets: Object.entries(CONDITIONS).map(([c, name], i) => ({ label: name, backgroundColor: SERIES[i], borderRadius: 3,
        data: sets.map((s) => { const v = cell(s, c)?.alarm_rate; return v == null ? null : v * 100; }) })) },
    options: { scales: { y: { title: { display: true, text: "Alarm rate (%)" }, beginAtZero: true } },
      plugins: { tooltip: { callbacks: { label: (it) => `${it.dataset.label}: ${fmt(it.raw, 2)}%` } } } },
  });
  $$("#fmr-model button").forEach((b) => (b.onclick = () => { resState.model = b.dataset.v; renderFmr(fmr, matches); }));
  $$("#fmr-point button").forEach((b) => (b.onclick = () => { resState.point = b.dataset.v; renderFmr(fmr, matches); }));
  $("#fmr-match")?.addEventListener("change", (e) => {
    resState.match = e.target.value; saveRes();
    $("#fmr-match-img").src = `/api/results/face_fmr/match/${encodeURIComponent(matchKey(resState.match))}`;
    sims();
  });
}

function renderRefBench(r) {
  const el = $("#res-bench");
  const colls = r.collections.filter((c) => c.models);
  if (resState.coll !== "all" && !colls.some((c) => c.name === resState.coll)) resState.coll = "all";
  const key = (row) => (resState.sort === "celebahq" ? row.celebahq?.fid_10k : row.ffhq?.fid_10k) ?? Infinity;
  const rows = r.rows.filter((x) => resState.coll === "all" || x.collection === resState.coll).sort((a, b) => key(a) - key(b));
  const coll = colls.find((c) => c.name === resState.coll);
  saveRes();
  const m = (b) => (b ? `${fmt(b.fid_10k)}` : "–");
  el.innerHTML = `
    <div class="set-head"><h2>Reference-set benchmarks</h2><span class="muted mono" style="font-size:12px">tools/ingest_reference_sets.py</span></div>
    <p class="hint">Public generated-face datasets scored with FID Lab's own extractors (10k images each). Lower is closer to the benchmark.</p>
    <div class="row" style="gap:12px">
      <div class="tabs" id="ref-coll"><button data-v="all" class="${resState.coll === "all" ? "active" : ""}">All (${r.rows.length})</button>${colls.map((c) => `<button data-v="${esc(c.name)}" class="${c.name === resState.coll ? "active" : ""}">${esc(c.name)} (${c.models})</button>`).join("")}</div>
      <div class="tabs" id="ref-sort">${Object.entries(BENCH_NAMES).map(([k, v]) => `<button data-v="${k}" class="${k === resState.sort ? "active" : ""}">Sort by FID vs ${v}</button>`).join("")}</div>
    </div>
    ${coll?.note ? `<p class="hint">${esc(coll.note)}</p>` : ""}${coll?.caution ? `<p class="hint q-warn">${esc(coll.caution)}</p>` : ""}
    <div class="chart-box tall"><canvas id="c-ref"></canvas></div>
    <div class="table-wrap" style="margin-top:14px"><table>
      <thead><tr><th>Model</th><th>Collection</th><th>Family</th><th class="num">FID 10k<br>FFHQ</th><th class="num">KID ×1e3<br>FFHQ</th><th class="num">CMMD<br>FFHQ</th>
        <th class="num">FID 10k<br>CelebA-HQ</th><th class="num">KID ×1e3<br>CelebA-HQ</th><th class="num">CMMD<br>CelebA-HQ</th><th class="num">FID vs<br>own real</th><th class="num">Published<br>FID</th></tr></thead>
      <tbody>${rows.map((x) => `<tr title="${esc(x.note || "")}">
        <td><b>${esc(x.model)}</b>${x.copy_flag_rate != null ? ` <span class="tag" title="share flagged as near-copies of FFHQ">copies ${pct(x.copy_flag_rate)}</span>` : ""}</td>
        <td class="muted" style="white-space:nowrap">${esc(x.collection)}</td><td class="muted">${esc(x.family || "")}</td>
        <td class="num">${m(x.ffhq)}</td><td class="num">${fmt(x.ffhq?.kid_x1e3)}</td><td class="num">${cmmdText(x.ffhq?.cmmd)}</td>
        <td class="num">${m(x.celebahq)}</td><td class="num">${fmt(x.celebahq?.kid_x1e3)}</td><td class="num">${cmmdText(x.celebahq?.cmmd)}</td>
        <td class="num">${m(x.baseline)}</td><td class="num">${fmt(x.fid_reported ?? x.fid_dgm_eval)}</td></tr>`).join("")}</tbody></table></div>`;
  chart("c-ref", {
    type: "bar",
    data: { labels: rows.map((x) => (resState.coll === "all" ? `${x.model} · ${x.collection}` : x.model)),
      datasets: Object.entries(BENCH_NAMES).map(([k, v], i) => ({ label: `FID vs ${v}`, backgroundColor: SERIES[i], borderRadius: 3, data: rows.map((x) => x[k]?.fid_10k ?? null) })) },
    options: { indexAxis: "y", scales: { x: { title: { display: true, text: "FID (10k images)" }, beginAtZero: true }, y: { ticks: { autoSkip: false, font: { size: 11 } } } } },
  });
  $("#c-ref").parentElement.style.height = `${Math.max(300, rows.length * 26 + 60)}px`;
  charts["c-ref"].resize();
  $$("#ref-coll button").forEach((b) => (b.onclick = () => { resState.coll = b.dataset.v; renderRefBench(r); }));
  $$("#ref-sort button").forEach((b) => (b.onclick = () => { resState.sort = b.dataset.v; renderRefBench(r); }));
}

function renderPerturb(p) {
  const el = $("#res-pert");
  const copy = p.copy || {};
  const disturb = p.disturb || {};
  el.innerHTML = `
    <h2>Perturbation tests</h2>
    <p class="hint">How robust the closest-face (copy) lookup and the set metrics are to common edits. Stored in <span class="mono">data/reference_sets/perturbation_tests.json</span>.</p>
    <div class="grid2">
      <div><h2>Copy detection under edits</h2><div class="table-wrap"><table>
        <thead><tr><th>Edit</th><th class="num">Found original</th><th class="num">Median similarity</th><th class="num">Similarity ≥ 0.95</th></tr></thead>
        <tbody>${Object.entries(copy).map(([k, v]) => `<tr><td>${esc(k)}</td><td class="num ${v.hit_rate >= 0.9 ? "q-good" : v.hit_rate >= 0.7 ? "q-warn" : "q-bad"}">${pct(v.hit_rate)}</td>
          <td class="num">${fmt(v.sim_p50, 3)}</td><td class="num">${pct(v.above_095)}</td></tr>`).join("")}</tbody></table></div></div>
      <div><h2>Set metrics under degradation</h2>
        <div class="tabs" id="pert-tabs">${Object.keys(disturb).map((k, i) => `<button data-v="${esc(k)}" class="${i === 0 ? "active" : ""}">${esc(k)}</button>`).join("")}</div>
        <div class="chart-box"><canvas id="c-pert"></canvas></div></div>
    </div>`;
  const draw = (k) => {
    const pts = disturb[k] || [];
    chart("c-pert", {
      type: "line",
      data: { labels: pts.map((x) => x.level),
        datasets: [
          { label: "FID", data: pts.map((x) => x.fid), borderColor: SERIES[0], backgroundColor: SERIES[0], yAxisID: "y", tension: 0.2 },
          { label: "KID ×1e3", data: pts.map((x) => x.kid_x1e3), borderColor: SERIES[1], backgroundColor: SERIES[1], yAxisID: "y", tension: 0.2 },
          { label: "CMMD", data: pts.map((x) => x.cmmd), borderColor: SERIES[2], backgroundColor: SERIES[2], yAxisID: "y2", tension: 0.2 }] },
      options: { interaction: { mode: "index", intersect: false },
        scales: { x: { title: { display: true, text: k } }, y: { title: { display: true, text: "FID / KID×1e3" } }, y2: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "CMMD" } } } },
    });
  };
  const keys = Object.keys(disturb);
  if (keys.length) draw(keys[0]);
  $$("#pert-tabs button").forEach((b) => (b.onclick = () => { $$("#pert-tabs button").forEach((x) => x.classList.toggle("active", x === b)); draw(b.dataset.v); }));
}

/* ---------- Recognize: live object / face recognition from any camera ---------- */
const VIS_FRAME_MAX = 800; // frames sent for detection are scaled to this longest side
const OBJ_COLOR = "#2f5bea", FACE_COLOR = "#e0731f";
let visOpts = { camera: "", objects: true, faces: true, mine: true, minScore: 0.5, threshold: 0.8, remoteUrl: "",
                model: "fast", everyday: true, steady: true };
try { visOpts = { ...visOpts, ...JSON.parse(localStorage.getItem("fidlab-vision") || "{}") }; } catch {}
const saveVis = () => { try { localStorage.setItem("fidlab-vision", JSON.stringify(visOpts)); } catch {} };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let vis = null; // live state while the Recognize view is open

async function viewRecognize() {
  const st = await api("/api/vision/status");
  vis = { running: false, stream: null, source: null, last: null, selected: null, gen: 0, fps: [], classes: st.classes,
          streamId: Math.random().toString(16).slice(2, 10), grab: document.createElement("canvas"), objectUrl: null };
  leaveView = stopCamera;
  const notes = [
    !st.detector_downloaded && "The object model (COCO, about 75 MB) downloads the first time you start a camera.",
    !st.faces && "Face detection is off: data/face_models/face_detection_yunet_2023mar.onnx is missing.",
    !st.clip && "Your classes need CLIP (the transformers package), which isn't installed.",
    !st.everyday && "The everyday-objects model (keys, wallets, water bottles, glasses, earbuds…) isn't trained yet: run tools/everyday_data.py, then tools/train_everyday.py.",
  ].filter(Boolean);
  view.innerHTML = `
    <div class="page-head"><div><h1>Recognize</h1>
      <div class="muted">Point any camera at a scene. Objects and faces are found live, then named with your own training data.</div></div></div>
    ${notes.length ? `<div class="card hint" style="margin:0 0 18px">${notes.map(esc).join("<br>")}</div>` : ""}
    <div class="vision-layout">
      <div class="card vision-main">
        <div class="vision-bar">
          <select id="v-cam" aria-label="Camera"></select>
          <button class="btn primary" id="v-start">Start camera</button>
          <span class="muted mono vision-rate" id="v-rate"></span>
        </div>
        <div class="vision-remote" id="v-remote" hidden>
          <input type="text" id="v-url" placeholder="rtsp://user:pass@192.168.1.20:554/stream  or  http://camera.local/mjpeg" value="${esc(visOpts.remoteUrl)}">
        </div>
        <input type="file" id="v-video" accept="video/*" hidden>
        <div class="vision-stage" id="v-stage">
          <video id="v-vid" playsinline muted></video>
          <img id="v-img" alt="" hidden>
          <canvas id="v-overlay"></canvas>
          <div class="vision-placeholder" id="v-ph">Choose a camera and press <b>Start camera</b></div>
        </div>
        <div class="vision-controls">
          <label class="check"><input type="checkbox" id="v-objects" ${visOpts.objects ? "checked" : ""}> Objects</label>
          <label class="check"><input type="checkbox" id="v-faces" ${visOpts.faces ? "checked" : ""} ${st.faces ? "" : "disabled"}> Faces</label>
          <label class="check"><input type="checkbox" id="v-everyday" ${visOpts.everyday && st.everyday ? "checked" : ""} ${st.everyday ? "" : "disabled"}> Everyday objects</label>
          <label class="check"><input type="checkbox" id="v-mine" ${visOpts.mine ? "checked" : ""}> Your classes</label>
          <label class="check" title="Track objects across frames: hides one-frame false alarms and stops boxes flickering"><input type="checkbox" id="v-steady" ${visOpts.steady ? "checked" : ""}> Steady boxes</label>
          <select id="v-model" aria-label="Object model" title="Accurate is ResNet50-FPN v2 (COCO box mAP 46.7 vs 32.8), about 5× slower">
            <option value="fast" ${visOpts.model === "fast" ? "selected" : ""}>Fast model</option>
            <option value="accurate" ${visOpts.model === "accurate" ? "selected" : ""}>Accurate model</option></select>
          <label class="vision-slider">Min. confidence <b class="mono" id="v-ms-v">${fmt(visOpts.minScore)}</b>
            <input type="range" id="v-ms" min="0.2" max="0.95" step="0.05" value="${visOpts.minScore}"></label>
          <label class="vision-slider">Class match <b class="mono" id="v-th-v">${fmt(visOpts.threshold)}</b>
            <input type="range" id="v-th" min="0.6" max="0.98" step="0.01" value="${visOpts.threshold}"></label>
        </div>
        <p class="hint" style="margin:10px 0 0">Click any box to look it up in the training data or teach it as one of your classes.
          Objects come from a COCO-trained detector (80 types)${st.everyday ? ` plus the everyday-objects model (${st.everyday.classes?.length || ""} types from Open Images + LVIS${st.everyday.map50 != null ? `, held-out mAP@0.5 ${fmt(st.everyday.map50, 2)}` : ""}${st.everyday.hidden?.length ? `; ${st.everyday.hidden.map(esc).join(", ")} hidden as too unreliable — teach your own as a class instead` : ""}), each type taken from whichever model measured more accurate`  : ""}.
          Faces are compared with FFHQ / CelebA-HQ and with faces you teach.</p>
      </div>
      <div class="vision-side">
        <div class="card"><h2>In view</h2><div id="v-scene"></div><div id="v-list" class="vision-list"><span class="muted">Nothing yet.</span></div></div>
        <div class="card" id="v-inspect"><h2>Inspect</h2><p class="muted" style="margin:0">Click a box or a row above.</p></div>
      </div>
    </div>
    <div class="card" id="v-train"></div>`;

  await fillCameras();
  if (navigator.mediaDevices) navigator.mediaDevices.ondevicechange = fillCameras;
  $("#v-cam").onchange = () => {
    visOpts.camera = $("#v-cam").value; saveVis();
    $("#v-remote").hidden = visOpts.camera !== "remote";
    if (visOpts.camera === "file") $("#v-video").click();
    else if (vis.running) startCamera();
  };
  $("#v-video").onchange = () => { if ($("#v-video").files[0]) startCamera(); };
  $("#v-start").onclick = () => (vis.running ? stopCamera() : startCamera());
  $("#v-model").onchange = (e) => { visOpts.model = e.target.value; saveVis(); };
  for (const [id, key] of [["v-objects", "objects"], ["v-faces", "faces"], ["v-mine", "mine"], ["v-everyday", "everyday"], ["v-steady", "steady"]])
    $("#" + id).onchange = (e) => { visOpts[key] = e.target.checked; saveVis(); };
  for (const [id, key] of [["v-ms", "minScore"], ["v-th", "threshold"]])
    $("#" + id).oninput = (e) => { visOpts[key] = Number(e.target.value); $(`#${id}-v`).textContent = fmt(visOpts[key]); saveVis(); };
  $("#v-overlay").onclick = (e) => {
    const hit = boxAt(e.offsetX, e.offsetY);
    if (hit) inspectDetection(hit);
  };
  new ResizeObserver(drawOverlay).observe($("#v-stage"));
  renderTraining(st);
}

// camera picker: every video input the browser can see (built-in, USB, iPhone Continuity Camera, capture cards,
// virtual cameras), plus network cameras read by the server and local video files
async function fillCameras() {
  let devs = [];
  try { devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput"); } catch {}
  const sel = $("#v-cam");
  if (!sel) return;
  sel.innerHTML = (devs.length ? devs.map((d, i) => `<option value="dev:${esc(d.deviceId)}">${esc(d.label || `Camera ${i + 1}`)}</option>`).join("")
                               : `<option value="dev:">Default camera</option>`)
    + `<option value="remote">Network camera (URL)…</option><option value="file">Video file…</option>`;
  if ([...sel.options].some((o) => o.value === visOpts.camera)) sel.value = visOpts.camera;
  $("#v-remote").hidden = sel.value !== "remote";
}

async function startCamera() {
  stopCamera(true);
  const gen = ++vis.gen;
  const choice = $("#v-cam").value;
  const vid = $("#v-vid"), img = $("#v-img");
  $("#v-ph").textContent = "Starting…";
  $("#v-ph").hidden = false;
  try {
    if (choice === "remote") {
      const url = $("#v-url").value.trim();
      if (!url) throw new Error("Enter the network camera's stream URL first");
      visOpts.remoteUrl = url; saveVis();
      await api("/api/vision/remote", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }) });
      vis.source = "remote";
    } else if (choice === "file") {
      const f = $("#v-video").files[0];
      if (!f) { $("#v-video").click(); throw new Error("Pick a video file"); }
      vis.objectUrl = URL.createObjectURL(f);
      vid.srcObject = null;
      vid.src = vis.objectUrl;
      vid.loop = true;
      await vid.play();
      vis.source = "video";
    } else {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser doesn't allow camera access here");
      const id = choice.slice(4);
      vis.stream = await navigator.mediaDevices.getUserMedia({ audio: false,
        video: { ...(id ? { deviceId: { exact: id } } : {}), width: { ideal: 1280 }, height: { ideal: 720 } } });
      vid.removeAttribute("src");
      vid.srcObject = vis.stream;
      await vid.play();
      vis.source = "video";
      // camera names (and real device ids) only become visible after the first permission grant
      const used = vis.stream.getVideoTracks()[0]?.getSettings().deviceId;
      if (used) visOpts.camera = `dev:${used}`;
      await fillCameras();
      visOpts.camera = $("#v-cam").value; saveVis();
    }
  } catch (e) {
    if (gen !== vis.gen) return;
    stopCamera(true);
    const msg = e.name === "NotAllowedError" ? "Camera access was denied. Allow it in System Settings → Privacy & Security → Camera, then try again."
      : e.name === "NotFoundError" ? "That camera isn't connected." : e.message;
    $("#v-ph").innerHTML = `<span class="error">${esc(msg)}</span>`;
    return;
  }
  vid.hidden = vis.source !== "video";
  img.hidden = vis.source !== "remote";
  $("#v-ph").hidden = vis.source === "video";
  if (vis.source === "remote") $("#v-ph").textContent = "Connecting to the network camera…";
  vis.running = true;
  $("#v-start").textContent = "Stop";
  if (!vis.last) $("#v-rate").textContent = "Loading the recognition models…";
  detectLoop(gen);
}

function stopCamera(keepPlaceholder) {
  if (!vis) return;
  vis.gen++;
  vis.running = false;
  vis.stream?.getTracks().forEach((t) => t.stop());
  vis.stream = null;
  if (vis.source === "remote") fetch("/api/vision/remote", { method: "DELETE" }).catch(() => {});
  if (vis.objectUrl) URL.revokeObjectURL(vis.objectUrl);
  vis.objectUrl = null;
  vis.source = null;
  vis.last = null;
  const vid = $("#v-vid");
  if (!vid) return; // view already gone
  vid.pause(); vid.srcObject = null; vid.removeAttribute("src");
  $("#v-start").textContent = "Start camera";
  $("#v-rate").textContent = "";
  if (!keepPlaceholder) { $("#v-ph").hidden = false; $("#v-ph").innerHTML = "Camera stopped. Press <b>Start camera</b> to resume."; }
  drawOverlay();
}

async function grabFrame() {
  if (vis.source === "remote") {
    const r = await fetch("/api/vision/remote/frame", { cache: "no-store" });
    if (r.status === 204) return null;
    if (!r.ok) { let d = r.statusText; try { d = (await r.json()).detail; } catch {} throw new Error(d); }
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const img = $("#v-img");
    await new Promise((res) => { img.onload = img.onerror = res; img.src = url; });
    URL.revokeObjectURL(img.dataset.url || "");
    img.dataset.url = url;
    $("#v-ph").hidden = true;
    return { blob, w: img.naturalWidth, h: img.naturalHeight };
  }
  const vid = $("#v-vid");
  if (!vid.videoWidth || vid.readyState < 2) return null;
  const s = Math.min(1, VIS_FRAME_MAX / Math.max(vid.videoWidth, vid.videoHeight));
  const c = vis.grab;
  c.width = Math.round(vid.videoWidth * s); c.height = Math.round(vid.videoHeight * s);
  c.getContext("2d").drawImage(vid, 0, 0, c.width, c.height);
  const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.85));
  return blob && { blob, w: c.width, h: c.height };
}

async function detectLoop(gen) {
  while (vis && vis.running && gen === vis.gen) {
    const t0 = performance.now();
    let frame;
    try {
      frame = await grabFrame();
      if (!frame) { await sleep(80); continue; }
      const fd = new FormData();
      fd.append("frame", frame.blob, "frame.jpg");
      fd.append("stream", vis.streamId);
      fd.append("objects", visOpts.objects);
      fd.append("faces", visOpts.faces);
      fd.append("mine", visOpts.mine);
      fd.append("min_score", visOpts.minScore);
      fd.append("threshold", visOpts.threshold);
      fd.append("model", visOpts.model);
      fd.append("everyday", visOpts.everyday);
      fd.append("steady", visOpts.steady);
      const r = await api("/api/vision/detect", { method: "POST", body: fd });
      if (gen !== vis.gen) return;
      vis.last = { ...r, blob: frame.blob };
      vis.fps.push(performance.now()); vis.fps = vis.fps.filter((t) => t > performance.now() - 2000);
      $("#v-rate").textContent = `${(vis.fps.length / 2).toFixed(1)} fps · ${r.ms} ms${r.device ? " · " + r.device : ""}`;
      drawOverlay();
      renderInView();
    } catch (e) {
      if (gen !== vis.gen) return;
      $("#v-rate").innerHTML = `<span class="error">${esc(e.message)}</span>`;
      await sleep(1000);
    }
    if (vis.source === "video" && $("#v-vid")?.paused) await sleep(200);
    await sleep(Math.max(0, 33 - (performance.now() - t0))); // at most ~30 fps
  }
}

const detName = (d) => d.mine?.label || d.label;
const detColor = (d) => (d.mine && vis.classes.find((c) => c.name === d.mine.label)?.color) || (d.kind === "face" ? FACE_COLOR : OBJ_COLOR);

// where the frame is drawn inside the stage (video/img use object-fit: contain)
function frameRect() {
  const stage = $("#v-stage");
  const { width: W, height: H } = stage.getBoundingClientRect();
  const fw = vis.last?.width || 16, fh = vis.last?.height || 9;
  const s = Math.min(W / fw, H / fh);
  return { s, x: (W - fw * s) / 2, y: (H - fh * s) / 2, W, H };
}

function drawOverlay() {
  const cv = $("#v-overlay");
  if (!cv || !vis) return;
  const { s, x, y, W, H } = frameRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  if (!vis.last) return;
  ctx.font = "500 12px 'IBM Plex Sans', system-ui, sans-serif";
  ctx.textBaseline = "top";
  vis.last.detections.forEach((d, i) => {
    const [bx, by, bw, bh] = d.box;
    const rx = x + bx * s, ry = y + by * s, rw = bw * s, rh = bh * s;
    const col = detColor(d);
    const sel = vis.selected?.i === i;
    ctx.lineWidth = sel ? 3 : d.mine ? 2.5 : 1.5;
    ctx.strokeStyle = col;
    ctx.setLineDash(d.pending ? [5, 4] : []);
    ctx.strokeRect(rx, ry, rw, rh);
    ctx.setLineDash([]);
    const text = `${detName(d)} ${Math.round((d.mine?.sim ?? d.score) * 100)}%`;
    const tw = ctx.measureText(text).width + 10;
    const ty = ry > 20 ? ry - 19 : ry + 1;
    ctx.fillStyle = col;
    ctx.fillRect(rx - (ctx.lineWidth / 2), ty, tw, 18);
    ctx.fillStyle = "#fff";
    ctx.fillText(text, rx + 5 - ctx.lineWidth / 2, ty + 2);
  });
}

function boxAt(px, py) {
  if (!vis.last) return null;
  const { s, x, y } = frameRect();
  const fx = (px - x) / s, fy = (py - y) / s;
  let best = null;
  vis.last.detections.forEach((d, i) => {
    const [bx, by, bw, bh] = d.box;
    if (fx >= bx && fx <= bx + bw && fy >= by && fy <= by + bh && (!best || bw * bh < best.area)) best = { i, area: bw * bh };
  });
  return best && { i: best.i, det: vis.last.detections[best.i], blob: vis.last.blob, width: vis.last.width, height: vis.last.height };
}

function renderInView() {
  const r = vis.last;
  const list = $("#v-list");
  if (!list) return;
  $("#v-scene").innerHTML = r.scene ? `<div class="vision-scene">Scene looks like <b>${esc(r.scene.label)}</b> <span class="mono muted">${fmt(r.scene.sim, 2)}</span></div>` : "";
  if (!r.detections.length) { list.innerHTML = `<span class="muted">Nothing detected.</span>`; return; }
  const counts = {};
  r.detections.forEach((d) => (counts[detName(d)] = (counts[detName(d)] || 0) + 1));
  list.innerHTML = `<div class="vision-counts">${Object.entries(counts).map(([k, n]) => `<span class="tag">${n} × ${esc(k)}</span>`).join(" ")}</div>`
    + r.detections.slice(0, 14).map((d, i) => `
      <button type="button" class="vision-row ${vis.selected?.i === i ? "sel" : ""}" data-i="${i}">
        <span class="swatch" style="background:${detColor(d)}"></span>
        <span class="vision-row-name">${d.mine ? `<b>${esc(d.mine.label)}</b> <span class="muted">${esc(d.label)}</span>` : esc(d.label)}</span>
        <span class="mono muted">${Math.round(d.score * 100)}%${d.mine ? ` · ${fmt(d.mine.sim, 2)}` : ""}</span>
      </button>`).join("");
  // pointerdown, not click: the list is redrawn every frame, so a click's target can vanish before mouseup
  list.onpointerdown = (e) => {
    const row = e.target.closest(".vision-row");
    if (!row) return;
    const i = Number(row.dataset.i);
    inspectDetection({ i, det: r.detections[i], blob: r.blob, width: r.width, height: r.height });
  };
}

async function cropURL(blob, box, size = 240) {
  const bmp = await createImageBitmap(blob);
  let [x, y, w, h] = box;
  const pad = 0.1 * Math.max(w, h);
  x = Math.max(0, x - pad); y = Math.max(0, y - pad);
  w = Math.min(bmp.width - x, w + 2 * pad); h = Math.min(bmp.height - y, h + 2 * pad);
  const c = document.createElement("canvas");
  const s = size / Math.max(w, h);
  c.width = Math.round(w * s); c.height = Math.round(h * s);
  c.getContext("2d").drawImage(bmp, x, y, w, h, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.9);
}

function simBars(items, max = 1) {
  return items.map((c) => `<div class="vision-bar-row"><span>${esc(c.label)}</span>
    <div class="bar"><div style="width:${Math.max(0, Math.min(100, (c.sim / max) * 100))}%"></div></div><b class="mono">${fmt(c.sim, 2)}</b></div>`).join("");
}

async function inspectDetection(hit) {
  vis.selected = { i: hit.i };
  drawOverlay();
  if (vis.last) renderInView();
  const d = hit.det;
  const el = $("#v-inspect");
  const crop = await cropURL(hit.blob, d.box);
  const names = vis.classes.map((c) => c.name);
  el.innerHTML = `<h2>Inspect</h2>
    <div class="vision-inspect-head"><img src="${crop}" alt="">
      <div><b style="font-size:16px">${esc(detName(d))}</b>
        <div class="muted" style="font-size:13px">${esc(d.kind === "face" ? "Face (YuNet)" : `${d.label} (COCO detector)`)} · ${Math.round(d.score * 100)}% confident</div>
        ${d.mine ? `<div style="font-size:13px">Matches your class <b>${esc(d.mine.label)}</b> at ${fmt(d.mine.sim, 2)}</div>` : ""}
      </div></div>
    <div class="vision-teach"><label for="v-teach-name">Teach this as</label>
      <div class="row" style="gap:8px;flex-wrap:nowrap"><input type="text" id="v-teach-name" list="v-class-names" placeholder="e.g. My mug" value="${esc(d.mine?.label || "")}">
        <button class="btn primary small" id="v-teach">Add</button></div>
      <datalist id="v-class-names">${names.map((n) => `<option value="${esc(n)}">`).join("")}</datalist>
      <div class="hint" id="v-teach-msg" style="margin:6px 0 0"></div></div>
    <div id="v-inspect-body"><p class="muted">Looking this up in the training data…</p></div>`;
  $("#v-teach").onclick = async () => {
    const name = $("#v-teach-name").value.trim();
    if (!name) return $("#v-teach-name").focus();
    const fd = new FormData();
    fd.append("name", name); fd.append("frame", hit.blob, "frame.jpg");
    fd.append("box", d.box.join(",")); fd.append("kind", d.kind); fd.append("label", d.label);
    $("#v-teach").disabled = true;
    try {
      const r = await api("/api/vision/classes/teach", { method: "POST", body: fd });
      $("#v-teach-msg").textContent = `Added to “${name}”${r.added.face ? " (with face ID)" : ""}. A few examples from different angles work best.`;
      renderTraining({ classes: r.classes });
    } catch (e) { $("#v-teach-msg").innerHTML = `<span class="error">${esc(e.message)}</span>`; }
    $("#v-teach").disabled = false;
  };
  $("#v-teach-name").onkeydown = (e) => { if (e.key === "Enter") $("#v-teach").click(); };

  const fd = new FormData();
  fd.append("frame", hit.blob, "frame.jpg"); fd.append("box", d.box.join(","));
  fd.append("kind", d.kind); fd.append("label", d.label);
  let r;
  try { r = await api("/api/vision/inspect", { method: "POST", body: fd }); }
  catch (e) { $("#v-inspect-body").innerHTML = `<p class="error">${esc(e.message)}</p>`; return; }
  if (vis.selected?.i !== hit.i || !$("#v-inspect-body")) return;
  const bench = Object.entries(r.benchmarks || {});
  $("#v-inspect-body").innerHTML = `
    ${r.face_classes?.length ? `<h3 class="vision-h3">Face ID vs your classes <span class="muted">(same person ≥ 0.36)</span></h3>${simBars(r.face_classes)}` : ""}
    ${r.classes.length ? `<h3 class="vision-h3">Your classes <span class="muted">(CLIP similarity)</span></h3>${simBars(r.classes)}` : ""}
    ${bench.length ? `<h3 class="vision-h3">Closest training faces</h3>
      <div class="vision-matches">${bench.filter(([, b]) => b.nn != null).map(([k, b]) => `
        <div class="vision-match"><img src="/api/benchmarks/${k}/image/${b.nn}" alt="" loading="lazy">
          <div><b>${esc(b.name)}</b> #${b.nn}<br><span class="mono">sim ${fmt(b.nn_sim, 3)}</span><br>
          <span class="muted">${fmt(b.ratio, 2)}× typical · ${fmt(b.pct, 0)}th pct</span></div></div>`).join("")}</div>
      <p class="hint" style="margin:4px 0 0">Typicality is the Mahalanobis distance to the benchmark's Inception statistics: 1.0× is an average training face.</p>` : ""}
    ${r.sets.length ? `<h3 class="vision-h3">Closest images in your recorded sets</h3>
      <div class="vision-set-hits">${r.sets.map((h) => `<a href="#/run/${h.run_id}" title="${esc(h.run)} · ${esc(h.label)} #${h.index}">
        <img src="/api/sets/${h.set_id}/image/${h.index}?size=160" alt="" loading="lazy"><small>${esc(h.label)} · ${fmt(h.sim, 2)}</small></a>`).join("")}</div>` : ""}
    ${!bench.length && !r.sets.length && !r.classes.length ? `<p class="muted">No training data to compare with yet.</p>` : ""}`;
}

function renderTraining(st) {
  if (st.classes) vis.classes = st.classes;
  if (st.sets) vis.sets = st.sets;
  const el = $("#v-train");
  if (!el) return;
  const sets = vis.sets || [];
  el.innerHTML = `
    <div class="set-head"><h2 style="margin:0">Your training data</h2><span class="muted" style="font-size:13px">${vis.classes.length} class${vis.classes.length === 1 ? "" : "es"} · stored in <span class="mono">data/vision/</span></span></div>
    <p class="hint" style="margin:6px 0 14px">Classes you teach are matched against every detection: objects by CLIP image similarity, faces by SFace face ID.
      Add examples by clicking a box above, by snapshotting the whole view, from image files, or from any image set recorded in History.</p>
    <div class="vision-add">
      <input type="text" id="v-new-name" list="v-class-names2" placeholder="Class name, e.g. Front door">
      <datalist id="v-class-names2">${vis.classes.map((c) => `<option value="${esc(c.name)}">`).join("")}</datalist>
      <button class="btn small" id="v-snap">Snapshot whole view</button>
      <label class="btn small" for="v-upl">Upload images</label><input type="file" id="v-upl" accept="${ACCEPT}" multiple hidden>
      ${sets.length ? `<select id="v-set" aria-label="Recorded image set">${sets.map((s) => `<option value="${s.id}">${esc(s.run)} · ${esc(s.label)} (${s.n ?? "?"} images)</option>`).join("")}</select>
        <button class="btn small" id="v-import">Import set</button>` : ""}
    </div>
    <div class="hint" id="v-add-msg" style="margin:8px 0 0"></div>
    <div class="vision-classes">${vis.classes.length ? vis.classes.map((c) => `
      <div class="vision-class">
        <div class="vision-class-head"><span class="swatch" style="background:${c.color}"></span><b>${esc(c.name)}</b>
          <span class="muted mono">${c.count} example${c.count === 1 ? "" : "s"}${c.faces ? ` · ${c.faces} face${c.faces === 1 ? "" : "s"}` : ""}</span>
          <button class="btn small danger" data-del-class="${esc(c.name)}">Delete</button></div>
        <div class="strip">${c.examples.map((e) => `<span class="vision-ex"><img src="${esc(e.src)}" alt="" loading="lazy" title="${esc(e.source)}"><button title="Remove example" data-del-ex="${e.id}">×</button></span>`).join("")}
          ${c.count > c.examples.length ? `<span class="noprev">+${c.count - c.examples.length}</span>` : ""}</div>
      </div>`).join("") : `<p class="muted" style="margin:14px 0 0">No classes yet. Start a camera, click something, and teach it a name.</p>`}</div>`;

  const nameOrAsk = () => {
    const n = $("#v-new-name").value.trim();
    if (!n) { $("#v-new-name").focus(); $("#v-add-msg").textContent = "Type a class name first."; }
    return n;
  };
  const busy = (msg) => ($("#v-add-msg").textContent = msg);
  const done = (r, msg) => { renderTraining({ classes: r.classes }); $("#v-add-msg").textContent = msg; };
  const fail = (e) => ($("#v-add-msg").innerHTML = `<span class="error">${esc(e.message)}</span>`);
  $("#v-snap").onclick = async () => {
    const name = nameOrAsk();
    if (!name) return;
    if (!vis.last) return busy("Start a camera first.");
    const fd = new FormData();
    fd.append("name", name); fd.append("frame", vis.last.blob, "frame.jpg");
    busy("Learning…");
    try { done(await api("/api/vision/classes/teach", { method: "POST", body: fd }), `Added a snapshot to “${name}”.`); } catch (e) { fail(e); }
  };
  $("#v-upl").onchange = async (ev) => {
    const name = nameOrAsk();
    const files = [...ev.target.files];
    ev.target.value = "";
    if (!name || !files.length) return;
    let r, added = 0, failed = [];
    for (let i = 0; i < files.length; i += 16) {
      busy(`Learning ${Math.min(i + 16, files.length)} / ${files.length} images…`);
      const fd = new FormData();
      fd.append("name", name);
      files.slice(i, i + 16).forEach((f) => fd.append("files", f, f.name));
      try { r = await api("/api/vision/classes/upload", { method: "POST", body: fd }); added += r.added; failed.push(...r.failed); }
      catch (e) { return fail(e); }
    }
    done(r, `Added ${added} image${added === 1 ? "" : "s"} to “${name}”.${failed.length ? ` Couldn't read: ${failed.join(", ")}` : ""}`);
  };
  if ($("#v-import")) $("#v-import").onclick = async () => {
    const set = sets.find((s) => s.id === Number($("#v-set").value));
    const name = $("#v-new-name").value.trim() || `${set.run} · ${set.label}`;
    busy(`Importing up to 200 images from ${set.label}…`);
    try {
      const r = await api("/api/vision/classes/import_set", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, set_id: set.id, limit: 200 }) });
      done(r, `Imported ${r.added} images into “${name}”.`);
    } catch (e) { fail(e); }
  };
  $$("[data-del-class]", el).forEach((b) => (b.onclick = async () => {
    if (!confirm(`Delete the class “${b.dataset.delClass}” and all its examples?`)) return;
    try { done(await api(`/api/vision/classes/${encodeURIComponent(b.dataset.delClass)}`, { method: "DELETE" }), "Class deleted."); } catch (e) { fail(e); }
  }));
  $$("[data-del-ex]", el).forEach((b) => (b.onclick = async () => {
    try { done(await api(`/api/vision/examples/${b.dataset.delEx}`, { method: "DELETE" }), "Example removed."); } catch (e) { fail(e); }
  }));
}

/* ---------- AI check: how likely an image / video is AI-generated (aidetect.py) ---------- */
const AI_VIDEO_FRAMES = 6; // frames sampled across a dropped video
const aiColor = (p) => (p >= 0.7 ? "var(--bad)" : p < 0.3 ? "var(--good)" : "var(--warn)");

async function viewAICheck(params) {
  const st = await api("/api/aicheck/status");
  const acc = st.accuracy?.levels || {};
  view.innerHTML = `
    <div class="page-head"><div><h1>AI check</h1>
      <div class="muted">How likely an image or video is AI-generated. In the Mac app, press <b class="mono">⌃⌥F</b> anywhere to check what's on screen
        (<b class="mono">⌃⌥⇧F</b> picks the area first).</div></div></div>
    ${st.ready ? "" : `<div class="card hint" style="margin:0 0 18px">${esc(!st.clip ? "The AI check needs CLIP (the transformers package), which isn't installed."
      : "The detector isn't trained yet: run tools/aidetect_data.py, then tools/train_aidetect.py.")}</div>`}
    <div class="ai-layout">
      <div>
        <div class="card dropzone" id="ai-drop">
          <div>Drop an image or a video here</div>
          <label class="btn primary">Choose file<input type="file" id="ai-file" accept="image/*,video/*,${ACCEPT}" hidden></label>
          <div class="muted" id="ai-busy"></div>
        </div>
        <div id="ai-result"></div>
      </div>
      <div>
        <div class="card"><h2>How accurate is it?</h2>${aiAccuracyHTML(st, acc)}</div>
        <div class="card"><h2>Recent checks</h2><div id="ai-recent" class="ai-recent"><span class="muted">None yet.</span></div></div>
      </div>
    </div>`;
  const run = async (files) => {
    const f = files.find((x) => isImage(x) || x.type.startsWith("video/"));
    if (!f) return;
    $("#ai-busy").textContent = "Checking…";
    try {
      const frames = f.type.startsWith("video/") ? await videoFrames(f, AI_VIDEO_FRAMES) : [f];
      const fd = new FormData();
      frames.forEach((b, i) => fd.append("frames", b, b.name || `frame${i}.png`));
      fd.append("source", f.type.startsWith("video/") ? "video" : "image");
      fd.append("label", f.name);
      const r = await api("/api/aicheck/check", { method: "POST", body: fd });
      location.hash = `#/aicheck?id=${r.id}`;
    } catch (e) {
      $("#ai-busy").textContent = e.message;
    }
  };
  wireDrop($("#ai-drop"), run);
  $("#ai-file").onchange = (e) => run([...e.target.files]);
  const recent = await api("/api/aicheck/results");
  if (recent.length) {
    $("#ai-recent").innerHTML = recent.map((r) => `<a class="ai-recent-row" href="#/aicheck?id=${r.id}">
      <img src="${r.thumb}" alt=""><span><b style="color:${aiColor(r.likelihood)}">${Math.round(r.likelihood * 100)}%</b>
      ${esc(r.label || r.source)}<br><small class="muted">${esc(r.source)} · ${new Date(r.time * 1000).toLocaleTimeString()}</small></span></a>`).join("");
  }
  const id = params.get("id") || (recent.length ? recent[0].id : null);
  if (id) {
    try { renderAIResult(await api(`/api/aicheck/result/${id}`), st); } catch (e) { $("#ai-result").innerHTML = `<div class="card error">${esc(e.message)}</div>`; }
  }
}

function aiAccuracyHTML(st, acc) {
  if (!acc.reel) return `<p class="muted" style="margin:0">Measured once the detector is trained.</p>`;
  const row = (k, name) => acc[k] ? `<tr><td>${name}</td><td class="num">${pct(acc[k].accuracy)}</td><td class="num">${pct(acc[k].false_alarm)}</td></tr>` : "";
  const unseen = Object.entries(st.accuracy.unseen_caught || {});
  return `<table class="ai-table"><thead><tr><th>Held-out images</th><th>Correct</th><th>Real flagged</th></tr></thead><tbody>
    ${row("clean", "Original quality")}${row("reel", "Reel-like (720p, JPEG 70)")}${row("heavy", "Heavily compressed")}</tbody></table>
    ${unseen.length ? `<p class="hint" style="margin:10px 0 4px">Generators it was <b>not</b> trained on (caught, reel quality):</p>
      <div class="ai-unseen">${unseen.map(([g, v]) => `<span class="tag">${esc(g)} ${pct(v, 0)}</span>`).join(" ")}</div>` : ""}
    <p class="hint" style="margin:10px 0 0">A likelihood, not proof. Filters, screenshots of screenshots and brand-new generators lower accuracy.</p>`;
}

// Sample n frames evenly across a video file (as PNG blobs).
async function videoFrames(file, n) {
  const url = URL.createObjectURL(file);
  const v = document.createElement("video");
  v.muted = true; v.src = url; v.preload = "auto";
  await new Promise((res, rej) => { v.onloadeddata = res; v.onerror = () => rej(new Error("This video format can't be read here.")); });
  const c = document.createElement("canvas");
  c.width = v.videoWidth; c.height = v.videoHeight;
  const out = [];
  try {
    for (let i = 0; i < n; i++) {
      v.currentTime = (v.duration || 0) * (i + 0.5) / n;
      await new Promise((r) => (v.onseeked = r));
      c.getContext("2d").drawImage(v, 0, 0);
      out.push(await new Promise((r) => c.toBlob(r, "image/png")));
    }
  } finally { URL.revokeObjectURL(url); }
  return out;
}

function renderAIResult(r, st) {
  const p = r.likelihood, ev = r.evidence, ref = st.accuracy?.evidence_reference;
  const typical = (k) => ref?.[k] ? ` <small class="muted">(typical real ${fmt(ref[k].real, 3)}, AI ${fmt(ref[k].ai, 3)})</small>` : "";
  const regions = r.regions || [];
  const cells = (r.grid || []).flat().map((g) => `<div style="background:${aiColor(g)};opacity:${(0.08 + 0.5 * Math.abs(g - 0.5)).toFixed(2)}" title="${Math.round(g * 100)}%"></div>`).join("");
  const word = (q) => (q >= 0.7 ? "AI" : q < 0.3 ? "Real" : "Unsure");
  const boxes = regions.map((g, i) => { const [x0, y0, x1, y1] = g.box; return `<div class="ai-box" style="left:${x0 * 100}%;top:${y0 * 100}%;width:${(x1 - x0) * 100}%;height:${(y1 - y0) * 100}%;--c:${aiColor(g.likelihood)}">
    <span>${i + 1} · ${word(g.likelihood)} ${Math.round(g.likelihood * 100)}%</span></div>`; }).join("");
  $("#ai-result").innerHTML = `
    <div class="card">
      <div class="ai-head">
        <div class="ai-score" style="color:${aiColor(p)}">${Math.round(p * 100)}%</div>
        <div><b style="font-size:18px">${esc(r.summary || r.verdict)}</b><div class="muted">${esc(r.label || r.source)} · ${r.frames.length} frame${r.frames.length > 1 ? "s" : ""} · ${fmt(r.seconds, 1)} s</div></div>
      </div>
      <div class="ai-meter"><div style="width:${(p * 100).toFixed(1)}%;background:${aiColor(p)}"></div></div>
      ${r.frames.length > 1 ? `<p class="hint" style="margin:8px 0 0">Per frame: ${r.frames.map((x) => `${Math.round(x * 100)}%`).join(" · ")}</p>` : ""}
    </div>
    <div class="grid2">
      <div class="card"><h2>${regions.length ? "What was marked" : "Where it looks generated"}</h2>
        <div class="ai-frame"><img src="${r.thumb}" alt="">${regions.length ? boxes : `<div class="ai-grid">${cells}</div>`}</div>
        ${regions.length ? `<p class="hint" style="margin:8px 0 0">${regions.length} picture${regions.length > 1 ? "s" : ""} found on screen, each checked on its own;
          the headline score is the most AI-looking one. Text, buttons and page backgrounds aren't checked.</p>`
          : `<p class="hint" style="margin:8px 0 0">The detector run on 9 overlapping regions. Red regions score as AI-made, green as real.
          ${st.accuracy?.regions?.accuracy != null ? `Single regions are less reliable than the whole frame: ${pct(st.accuracy.regions.accuracy)} correct on held-out crops.` : ""}</p>`}</div>
      <div class="card"><h2>The math</h2>
        <div class="ai-evidence">
          <figure><img src="${ev.spectrum_png}" alt="Frequency spectrum"><figcaption>Frequency spectrum</figcaption></figure>
          <figure><img src="${ev.noise_png}" alt="Noise map"><figcaption>Noise residual</figcaption></figure>
        </div>
        <table class="ai-table"><tbody>
          <tr><td>High-frequency energy</td><td class="num">${fmt(ev.high_freq_share, 4)}${typical("high_freq_share")}</td></tr>
          <tr><td>Periodic spectral peaks</td><td class="num">${fmt(ev.spectral_peaks, 3)}${typical("spectral_peaks")}</td></tr>
          <tr><td>Noise-free area</td><td class="num">${pct(ev.noise_flat_share)}${typical("noise_flat_share")}</td></tr>
          <tr><td>Noise unevenness</td><td class="num">${fmt(ev.noise_unevenness, 3)}${typical("noise_unevenness")}</td></tr>
        </tbody></table>
        <p class="hint" style="margin:8px 0 0">Generators upsample in steps, which can leave bright dots or a grid in the spectrum. Camera sensors add even noise
          everywhere, so large noise-free (dark) areas in the noise map are a warning sign. These are shown as evidence; the score comes from the trained detector.
          Compression blurs both clues.</p></div>
    </div>`;
}
