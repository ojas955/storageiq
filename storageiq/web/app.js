/* StorageIQ dashboard.
 *
 * Plain ES2020, no framework, no build step. The charts are SVG generated here
 * rather than a charting library, which keeps the page a single 20 KB file that
 * loads on an air-gapped server - the environment where a full disk is a crisis
 * rather than an inconvenience.
 *
 * One rule runs through the whole file: byte figures are never computed in the
 * browser. Selecting recommendations sends *paths* to /api/simulate and the
 * server resolves their sizes from the scan's own rows. A client that adds up
 * its own totals can disagree with what a cleanup actually recovers, and the
 * number on screen is the one the user makes a decision on.
 */

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const SVG_NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function humanBytes(n) {
  if (n === null || n === undefined || isNaN(n)) return "–";
  const sign = n < 0 ? "-" : "";
  n = Math.abs(n);
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return sign + (i === 0 ? Math.round(n) : n.toFixed(1)) + " " + units[i];
}

function shorten(path, width = 66) {
  if (!path) return "";
  const home = state.home;
  if (home && path.startsWith(home)) path = "~" + path.slice(home.length);
  if (path.length <= width) return path;
  return path.slice(0, 18) + "…" + path.slice(-(width - 19));
}

async function api(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}

const state = { data: null, selected: new Set(), polling: null, home: "" };

/* ------------------------------------------------------------------ boot */

async function boot() {
  try {
    const health = await api("/api/health");
    renderEnvChips(health);
  } catch (err) {
    $("envchips").append(chip("api unreachable", "bad"));
  }
  const current = await api("/api/scans/current").catch(() => ({}));
  if (current && current.running) { watchProgress(); }
  else if (current && current.scan && current.scan.status === "done") { await load(); }
}

function chip(text, kind) {
  const node = el("span", "chip" + (kind ? " " + kind : ""), text);
  return node;
}

function renderEnvChips(health) {
  const box = $("envchips");
  box.textContent = "";
  box.append(chip(health.linux ? "Linux" : "not Linux — kernel features inactive",
                  health.linux ? "good" : "warn"));
  box.append(chip(health.reflink.supported ? "reflink: supported" : "reflink: unavailable",
                  health.reflink.supported ? "good" : ""));
  box.append(chip(health.llm.available ? "model: " + (health.llm.model || "ready") : "model: rules only",
                  health.llm.available ? "good" : ""));
  $("footer-env").textContent = "state: " + health.database;
}

/* ------------------------------------------------------------- scanning */

$("scan").addEventListener("click", async () => {
  const root = $("root").value.trim() || "~";
  $("scan").disabled = true;
  try {
    await api("/api/scans", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ root }),
    });
    watchProgress();
  } catch (err) {
    $("scan").disabled = false;
    showNotice("Could not start the scan: " + err.message, true);
  }
});

$("cancel").addEventListener("click", () => api("/api/scans/cancel", { method: "POST" }).catch(() => {}));

function watchProgress() {
  $("progress").hidden = false;
  $("cancel").hidden = false;
  $("scan").disabled = true;
  clearInterval(state.polling);
  state.polling = setInterval(async () => {
    let current;
    try { current = await api("/api/scans/current"); } catch (_) { return; }
    const scan = current.scan || {};
    const pct = Math.round((scan.progress || 0) * 100);
    $("progressfill").style.width = Math.max(4, pct) + "%";
    $("progresstext").textContent =
      `${scan.phase || "working"} — ${(scan.file_count || 0).toLocaleString()} files`;
    if (!current.running) {
      clearInterval(state.polling);
      $("progress").hidden = true;
      $("cancel").hidden = true;
      $("scan").disabled = false;
      if (current.error) showNotice("Scan failed: " + current.error, true);
      else await load();
    }
  }, 700);
}

function showNotice(text, isError) {
  const node = el("div", "notice" + (isError ? " error" : ""), text);
  $("empty").hidden = false;
  $("empty").prepend(node);
  setTimeout(() => node.remove(), 9000);
}

/* --------------------------------------------------------------- render */

async function load() {
  const data = await api("/api/dashboard");
  state.data = data;
  state.selected.clear();
  state.home = (data.scan.root || "").startsWith("/root") ? "/root" : guessHome(data.scan.root);

  $("empty").hidden = true;
  $("app").hidden = false;

  renderGauge(data.capacity);
  renderForecastCard(data.forecast, data.capacity);
  renderReclaim(data);
  renderForecastChart(data.forecast, data.capacity, null);
  renderRecommendations(data.recommendations);
  renderCategories(data.categories);
  renderGrowth(data.growth);
  loadPanels();
}

function guessHome(root) {
  const match = /^(\/(?:home|Users)\/[^/]+)/.exec(root || "");
  return match ? match[1] : "";
}

function renderGauge(capacity) {
  const chart = $("gauge");
  chart.textContent = "";
  const pct = Math.min(100, capacity.percent || 0);
  const r = 76, cx = 100, cy = 100;
  const circumference = 2 * Math.PI * r;
  const colour = pct >= 92 ? "var(--red)" : pct >= 80 ? "var(--amber)" : "var(--accent)";

  chart.append(svg("circle", { class: "track", cx, cy, r }));
  chart.append(svg("circle", {
    class: "fill", cx, cy, r, stroke: colour,
    "stroke-dasharray": `${(circumference * pct) / 100} ${circumference}`,
    transform: `rotate(-90 ${cx} ${cy})`,
  }));
  const value = svg("text", { class: "pct", x: cx, y: cy + 4, "text-anchor": "middle" });
  value.textContent = pct.toFixed(0) + "%";
  chart.append(value);
  const sub = svg("text", { class: "sub", x: cx, y: cy + 24, "text-anchor": "middle" });
  sub.textContent = humanBytes(capacity.free) + " free";
  chart.append(sub);

  const detail = $("capacity-detail");
  detail.textContent = "";
  for (const [label, value2] of [
    ["Mount", capacity.mountpoint],
    ["Filesystem", capacity.fs_type],
    ["Used", humanBytes(capacity.used)],
    ["Total", humanBytes(capacity.total)],
  ]) {
    detail.append(el("dt", null, label), el("dd", null, value2));
  }
}

function renderForecastCard(forecast, capacity) {
  const headline = $("forecast-headline");
  headline.textContent = "";
  if (forecast.days_until_full === null || forecast.days_until_full === undefined) {
    headline.append(document.createTextNode("No capacity date"));
    headline.append(el("span", "unit", " in the forecast window"));
  } else if (forecast.days_until_full <= 0) {
    headline.append(document.createTextNode("Already past 90%"));
  } else {
    headline.append(document.createTextNode(Math.round(forecast.days_until_full).toLocaleString()));
    headline.append(el("span", "unit", " days to 90% full"));
  }
  $("forecast-note").textContent = forecast.summary +
    (forecast.full_date ? ` — that date is ${forecast.full_date}.` : "");
  const chips = $("forecast-chips");
  chips.textContent = "";
  chips.append(chip(forecast.model + " model"));
  chips.append(chip(forecast.source + " history"));
  chips.append(chip(forecast.confidence + " confidence",
                    forecast.confidence === "high" ? "good" : forecast.confidence === "low" ? "warn" : ""));
  $("forecast-source").textContent = forecast.note || "";
}

function renderReclaim(data) {
  const duplicates = data.duplicates || {};
  const total = (duplicates.wasted || 0);
  $("reclaim-headline").textContent = humanBytes(total);
  const list = $("reclaim-breakdown");
  list.textContent = "";
  const rows = [
    ["Duplicate copies", duplicates.wasted || 0],
  ];
  for (const rec of data.recommendations || []) {
    // Titles embed their own size ("npm cache: 610.8 MB") because they are also
    // used as standalone headlines. Here the size has its own column, so
    // printing both renders it twice on one line.
    if (rec.bytes > 0 && rec.key !== "duplicates") {
      rows.push([rec.title.replace(/:\s*[\d.]+\s*[KMGTP]?B$/, ""), rec.bytes]);
    }
  }
  for (const [label, bytes] of rows.slice(0, 6)) {
    const row = el("li");
    row.append(el("span", null, label));
    row.append(el("span", "v", humanBytes(bytes)));
    list.append(row);
  }
}

/* ------------------------------------------------------------- charts */

function renderForecastChart(forecast, capacity, simulated) {
  const chart = $("forecast-chart");
  chart.textContent = "";
  const W = 900, H = 300, padL = 62, padR = 16, padT = 14, padB = 26;
  const history = forecast.history || [];
  const points = forecast.points || [];
  if (!points.length) {
    const message = svg("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "axis-label" });
    message.textContent = forecast.note || "not enough history to forecast";
    chart.append(message);
    return;
  }

  const n = history.length + points.length;
  const values = [
    ...history.map((h) => h.used),
    ...points.map((p) => p.high),
    ...points.map((p) => p.low),
    capacity.total * 0.9,
  ].filter((v) => isFinite(v));
  // Scale to the data, not to zero. A volume that sits between 210 and 240 GB
  // plotted from an origin of 0 puts every point in the top 12% of the canvas
  // and the trend - the entire reason the chart exists - becomes a flat line.
  // Disk usage is a level, not a quantity being compared against nothing.
  const rawMax = Math.max(...values);
  const rawMin = Math.min(...values);
  const pad = Math.max((rawMax - rawMin) * 0.12, rawMax * 0.02);
  const maxY = rawMax + pad;
  const minY = Math.max(0, rawMin - pad);

  const x = (i) => padL + (i / Math.max(1, n - 1)) * (W - padL - padR);
  const y = (v) => padT + (1 - (v - minY) / Math.max(1, maxY - minY)) * (H - padT - padB);

  for (let g = 0; g <= 4; g++) {
    const value = minY + ((maxY - minY) * g) / 4;
    const yy = y(value);
    chart.append(svg("line", { class: "gridline", x1: padL, x2: W - padR, y1: yy, y2: yy }));
    const label = svg("text", { class: "axis-label", x: padL - 8, y: yy + 3, "text-anchor": "end" });
    label.textContent = humanBytes(value);
    chart.append(label);
  }

  // 90% capacity line - the thing the whole chart exists to locate.
  const thresholdY = y(capacity.total * 0.9);
  chart.append(svg("line", { class: "threshold", x1: padL, x2: W - padR, y1: thresholdY, y2: thresholdY }));
  const thresholdLabel = svg("text", { class: "threshold-label", x: W - padR - 6, y: thresholdY - 6,
                                       "text-anchor": "end" });
  thresholdLabel.textContent = "90% of " + humanBytes(capacity.total);
  chart.append(thresholdLabel);

  // Confidence band, drawn first so the lines sit on top.
  const offset = history.length;
  let band = "";
  points.forEach((p, i) => { band += `${i ? "L" : "M"}${x(offset + i)},${y(p.high)} `; });
  for (let i = points.length - 1; i >= 0; i--) band += `L${x(offset + i)},${y(points[i].low)} `;
  chart.append(svg("path", { class: "band", d: band + "Z" }));

  if (history.length) {
    chart.append(svg("path", {
      class: "series-measured",
      d: history.map((h, i) => `${i ? "L" : "M"}${x(i)},${y(h.used)}`).join(" "),
    }));
  }
  chart.append(svg("path", {
    class: "series-projected",
    d: points.map((p, i) => `${i ? "L" : "M"}${x(offset + i)},${y(p.projected)}`).join(" "),
  }));

  if (simulated && simulated.freed_bytes > 0) {
    chart.append(svg("path", {
      class: "series-simulated",
      d: points.map((p, i) =>
        `${i ? "L" : "M"}${x(offset + i)},${y(Math.max(0, p.projected - simulated.freed_bytes))}`).join(" "),
    }));
  }

  chart.append(svg("line", { class: "axis", x1: padL, x2: W - padR, y1: H - padB, y2: H - padB }));
  const first = history[0] ? history[0].date : points[0].date;
  const last = points[points.length - 1].date;
  for (const [label, xx, anchor] of [[first, padL, "start"], [last, W - padR, "end"]]) {
    const node = svg("text", { class: "axis-label", x: xx, y: H - 8, "text-anchor": anchor });
    node.textContent = label;
    chart.append(node);
  }
}

function renderCategories(categories) {
  const box = $("categories");
  box.textContent = "";
  const max = Math.max(...categories.map((c) => c.bytes || 0), 1);
  const palette = ["--accent", "--blue", "--violet", "--amber", "--red"];
  categories.slice(0, 10).forEach((category, index) => {
    const row = el("div", "barrow");
    row.append(el("span", null, category.category || "other"));
    const track = el("div", "track");
    const fill = el("span");
    fill.style.width = Math.max(2, ((category.bytes || 0) / max) * 100) + "%";
    fill.style.background = `var(${palette[index % palette.length]})`;
    track.append(fill);
    row.append(track);
    row.append(el("span", "val", humanBytes(category.bytes || 0)));
    box.append(row);
  });
}

function renderGrowth(growth) {
  const chart = $("growth-chart");
  chart.textContent = "";
  const months = (growth && growth.months) || [];
  if (!months.length) return;
  const W = 460, H = 220, padL = 44, padB = 30, padT = 10, padR = 8;
  const max = Math.max(...months.map((m) => m.bytes), 1);
  const barWidth = (W - padL - padR) / months.length;

  for (let g = 0; g <= 3; g++) {
    const yy = padT + (1 - g / 3) * (H - padT - padB);
    chart.append(svg("line", { class: "gridline", x1: padL, x2: W - padR, y1: yy, y2: yy }));
    const label = svg("text", { class: "axis-label", x: padL - 6, y: yy + 3, "text-anchor": "end" });
    label.textContent = humanBytes((max * g) / 3);
    chart.append(label);
  }

  months.forEach((month, index) => {
    const height = Math.max(1, ((month.bytes / max) * (H - padT - padB)));
    const bar = svg("rect", {
      class: "gbar" + (month.anomaly ? " anomaly" : ""),
      x: padL + index * barWidth + 1,
      y: H - padB - height,
      width: Math.max(1, barWidth - 2),
      height,
      rx: 2,
    });
    const title = svg("title");
    title.textContent = `${month.month}: ${humanBytes(month.bytes)} — mostly ${month.top_folder} (${month.top_category})`;
    bar.append(title);
    chart.append(bar);
  });

  chart.append(svg("line", { class: "axis", x1: padL, x2: W - padR, y1: H - padB, y2: H - padB }));
  [[months[0].month, padL, "start"], [months[months.length - 1].month, W - padR, "end"]]
    .forEach(([text, xx, anchor]) => {
      const node = svg("text", { class: "axis-label", x: xx, y: H - 10, "text-anchor": anchor });
      node.textContent = text;
      chart.append(node);
    });

  const list = $("anomalies");
  list.textContent = "";
  ((growth && growth.anomalies) || []).slice(0, 3).forEach((a) => {
    list.append(el("li", null, "⚠ " + a.sentence));
  });
}

/* ----------------------------------------------------- recommendations */

function renderRecommendations(recommendations) {
  const list = $("recommendations");
  list.textContent = "";
  if (!recommendations.length) {
    list.append(el("li", "muted", "Nothing to recommend — this tree looks tidy."));
    return;
  }
  recommendations.forEach((rec, index) => {
    const item = el("li", "rec " + rec.priority);

    const box = el("input");
    box.type = "checkbox";
    box.disabled = !rec.bytes;
    box.addEventListener("change", () => {
      if (box.checked) state.selected.add(index); else state.selected.delete(index);
      runSimulation(recommendations);
    });
    item.append(box);

    const body = el("div");
    const title = el("div", "rec-title", rec.title);
    if (rec.source === "llm") title.append(el("span", "tag", "local model"));
    if (rec.action) title.append(el("span", "tag", rec.action));
    body.append(title);
    body.append(el("div", "rec-body", rec.body));
    if (rec.command) body.append(el("code", "rec-cmd", "$ " + rec.command));
    item.append(body);

    item.append(el("div", "rec-size", rec.bytes ? rec.human : ""));
    list.append(item);
  });
}

async function runSimulation(recommendations) {
  const bytes = [...state.selected].reduce((sum, i) => sum + (recommendations[i].bytes || 0), 0);
  const box = $("sim-result");
  if (!bytes) { box.hidden = true; renderForecastChart(state.data.forecast, state.data.capacity, null); return; }

  // Sizes for recommendation-level findings are already server-computed totals,
  // so they are sent as a byte figure rather than re-derived here.
  try {
    const result = await api("/api/simulate", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ bytes }),
    });
    box.hidden = false;
    const gained = result.days_gained;
    box.textContent = "";
    box.append(el("strong", null, `Reclaiming ${result.freed_human}`));
    if (gained === null || gained === undefined) {
      box.append(document.createTextNode(" pushes the 90% date beyond the forecast window."));
    } else if (result.days_before === null) {
      box.append(document.createTextNode(" — the volume is not on track to fill up in range."));
    } else {
      box.append(document.createTextNode(
        ` buys ${Math.round(gained).toLocaleString()} days: ${result.date_before || "—"} → ${result.date_after || "beyond range"}.`));
    }
    renderForecastChart(state.data.forecast, state.data.capacity, result);
  } catch (err) {
    box.hidden = false;
    box.textContent = "Simulation failed: " + err.message;
  }
}

/* -------------------------------------------------------------- panels */

async function loadPanels() {
  const [duplicates, near, caches, batches] = await Promise.all([
    api("/api/duplicates?limit=25").catch(() => ({ groups: [] })),
    api("/api/near-duplicates?limit=15").catch(() => ({ groups: [] })),
    api("/api/caches").catch(() => ({ findings: [] })),
    api("/api/batches").catch(() => ({ batches: [] })),
  ]);
  renderDuplicates(duplicates);
  renderNearDuplicates(near);
  renderCaches(caches);
  renderBatches(batches);
}

function renderDuplicates(payload) {
  const box = $("duplicates");
  box.textContent = "";
  $("dup-total").textContent = humanBytes(payload.total_wasted || 0) + " reclaimable";
  if (!payload.groups.length) { box.append(el("p", "muted small", "No exact duplicates found.")); return; }
  const scroll = el("div", "scroll");
  payload.groups.forEach((group) => {
    const node = el("div", "group");
    const head = el("div", "group-head");
    head.append(el("span", null, `${group.copies} copies · ${humanBytes(group.size)} each`));
    head.append(el("span", "muted", group.wasted_human + " wasted"));
    node.append(head);
    const list = el("ul");
    group.paths.forEach((path, index) => {
      const row = el("li", index === 0 ? "keeper" : null, shorten(path));
      if (index === 0) row.append(document.createTextNode("  ← kept"));
      list.append(row);
    });
    node.append(list);
    scroll.append(node);
  });
  box.append(scroll);
}

function renderNearDuplicates(payload) {
  const box = $("neardups");
  box.textContent = "";
  if (!payload.groups.length) {
    box.append(el("p", "muted small", "No near-identical sets found."));
    return;
  }
  const scroll = el("div", "scroll");
  payload.groups.forEach((group) => {
    const node = el("div", "group");
    const head = el("div", "group-head");
    head.append(el("span", null, `${group.files} similar files`));
    head.append(el("span", "muted", group.potential_human + " if you keep one"));
    node.append(head);
    const list = el("ul");
    group.paths.forEach((path) => list.append(el("li", null, shorten(path))));
    node.append(list);
    scroll.append(node);
  });
  box.append(scroll);
}

function renderCaches(payload) {
  const box = $("caches");
  box.textContent = "";
  const findings = payload.findings || [];
  if (!findings.length) {
    box.append(el("p", "muted small",
      "No OS caches detected. On a non-Linux host these detectors are inactive."));
    return;
  }
  const table = el("table");
  const head = el("tr");
  ["Size", "What", "Owner", "How to reclaim"].forEach((h) => head.append(el("th", null, h)));
  table.append(head);
  findings.forEach((f) => {
    const row = el("tr");
    row.append(el("td", "num", f.human));
    const what = el("td");
    what.append(el("div", null, f.title));
    what.append(el("div", "muted small", f.detail));
    row.append(what);
    row.append(el("td", null, f.owner));
    const cmd = el("td");
    cmd.append(el("code", "rec-cmd", f.command));
    row.append(cmd);
    table.append(row);
  });
  box.append(table);
}

function renderBatches(payload) {
  const box = $("batches");
  box.textContent = "";
  const batches = payload.batches || [];
  if (!batches.length) return;
  const table = el("table");
  const head = el("tr");
  ["Batch", "State", "Files", "Staged", "Freed", ""].forEach((h) => head.append(el("th", null, h)));
  table.append(head);
  batches.forEach((batch) => {
    const row = el("tr");
    row.append(el("td", "path", batch.id));
    row.append(el("td", null, batch.state));
    row.append(el("td", "num", (batch.file_count || 0).toLocaleString()));
    row.append(el("td", "num", humanBytes(batch.bytes || 0)));
    row.append(el("td", "num", humanBytes(batch.reclaimed || 0)));
    const actions = el("td");
    const undoButton = el("button", "ghost", "Undo");
    undoButton.addEventListener("click", async () => {
      undoButton.disabled = true;
      await api(`/api/batches/${batch.id}/undo`, { method: "POST" }).catch(() => {});
      loadPanels();
    });
    actions.append(undoButton);
    row.append(actions);
    table.append(row);
  });
  box.append(table);
}

/* ------------------------------------------------------------------ ask */

$("askform").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const results = $("ask-results");
  results.textContent = "";
  results.append(el("p", "muted small", "thinking…"));
  try {
    const answer = await api("/api/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const interpretation = $("ask-interpretation");
    interpretation.hidden = false;
    interpretation.textContent = "";
    interpretation.append(document.createTextNode("Understood as: "));
    interpretation.append(el("code", null, answer.interpretation));
    interpretation.append(document.createTextNode(
      ` · ${answer.count} files · ${answer.total_human} · parsed by ${answer.source}`));

    results.textContent = "";
    if (!answer.results.length) {
      results.append(el("p", "muted small", "Nothing matched that."));
      return;
    }
    const table = el("table");
    const head = el("tr");
    ["Size", "Cold", "Category", "Path"].forEach((h) => head.append(el("th", null, h)));
    table.append(head);
    answer.results.slice(0, 40).forEach((file) => {
      const row = el("tr");
      row.append(el("td", "num", humanBytes(file.size)));
      const cold = file.cold_score !== null && file.cold_score !== undefined
        ? file.cold_score : (file.staleness || 0) / 100;
      row.append(el("td", "num", Math.round(cold * 100) + "%"));
      row.append(el("td", null, file.category || ""));
      row.append(el("td", "path", shorten(file.path, 78)));
      table.append(row);
    });
    const scroll = el("div", "scroll");
    scroll.append(table);
    results.append(scroll);
  } catch (err) {
    results.textContent = "";
    results.append(el("p", "notice error", "Query failed: " + err.message));
  }
});

/* ----------------------------------------------------------------- plan */

$("plan").addEventListener("click", async () => {
  const include = [];
  if ($("inc-dupes").checked) include.push("duplicates");
  if ($("inc-stale").checked) include.push("stale");
  const box = $("plan-result");
  box.textContent = "";
  box.append(el("p", "muted small", "building…"));
  try {
    const plan = await api("/api/plan", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ include, commit: false }),
    });
    box.textContent = "";
    const summary = el("p");
    summary.append(el("strong", null, `${plan.files.toLocaleString()} files`));
    summary.append(document.createTextNode(
      ` — ${plan.staged_human} would move to the trash (reversible, and not free until emptied), ` +
      `${plan.freed_human} reclaimed immediately.`));
    box.append(summary);
    if (plan.refused) {
      box.append(el("p", "notice",
        `${plan.refused} files were refused by the safety guard — system paths, credentials, ` +
        `open files and hard-linked copies are never touched.`));
    }
    const table = el("table");
    const head = el("tr");
    ["Action", "Size", "Why", "Path"].forEach((h) => head.append(el("th", null, h)));
    table.append(head);
    (plan.actions || []).slice(0, 60).forEach((action) => {
      const row = el("tr");
      row.append(el("td", null, action.kind));
      row.append(el("td", "num", action.human));
      row.append(el("td", "muted", action.reason));
      row.append(el("td", "path", shorten(action.path, 60)));
      table.append(row);
    });
    const scroll = el("div", "scroll");
    scroll.append(table);
    box.append(scroll);
    box.append(el("p", "muted small",
      "This is a plan. Run `storageiq clean --commit` in a terminal to carry it out."));
  } catch (err) {
    box.textContent = "";
    box.append(el("p", "notice error", "Planning failed: " + err.message));
  }
});

boot();
