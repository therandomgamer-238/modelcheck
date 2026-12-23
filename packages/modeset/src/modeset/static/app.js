const state = {
  deliveries: [],
  session: {},
  loadPoints: [],
  preparedKey: "",
};

const $ = (id) => document.getElementById(id);

function showTab(name) {
  document.querySelectorAll("#tabs button").forEach((button) => {
    button.classList.toggle("active", button.dataset.tab === name);
  });
  document.querySelectorAll(".panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `panel-${name}`);
  });
}

function setStatus(text) {
  $("status").textContent = text;
}

function setError(message) {
  const box = $("error");
  box.hidden = !message;
  box.textContent = message || "";
}

function setEmpty(visible) {
  $("empty").hidden = !visible;
}

function isPair() {
  return $("type-pair").checked;
}

function fillSelect(select, deliveries, preferred) {
  select.innerHTML = "";
  deliveries.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.path;
    option.textContent = item.name;
    select.appendChild(option);
  });
  if (preferred) {
    const match = deliveries.find((item) => item.name === preferred);
    if (match) select.value = match.path;
  }
}

function selectedPath(selectId, pathId) {
  const override = $(pathId).value.trim();
  return override || $(selectId).value;
}

function keepGridList(text) {
  return text.split(",").map((item) => item.trim()).filter(Boolean);
}

function setupKey() {
  if (isPair()) {
    return [
      "pair",
      selectedPath("couple-left", "couple-left-path"),
      selectedPath("couple-right", "couple-right-path"),
      $("reduce-modes").value,
      $("couple-map").value.trim(),
      $("reduce-check").checked,
    ].join("|");
  }
  return [
    "single",
    selectedPath("reduce-delivery", "reduce-path"),
    $("reduce-modes").value,
    $("reduce-keep").value,
    $("reduce-patch").value,
    $("reduce-residual").value,
    $("reduce-check").checked,
    $("reduce-cutoff").value,
  ].join("|");
}

async function api(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok || payload.ok === false) {
    throw new Error(payload.error || `request failed: ${path}`);
  }
  return payload;
}

function updateSession(session) {
  state.session = session || {};
  if (!session.kind) {
    $("session").textContent = "No model loaded";
    return;
  }
  const name = session.kind === "coupled" ? "Two components" : "One model";
  $("session").textContent = `${name} · ${session.model}`;
}

function cards(entries) {
  return `<div class="metrics">${entries
    .filter((item) => item[1] !== undefined && item[1] !== null && item[1] !== "")
    .map(([label, value]) => `<div class="metric"><span>${label}</span><b>${value}</b></div>`)
    .join("")}</div>`;
}

function formatNumber(value) {
  if (typeof value !== "number") return value;
  if (!Number.isFinite(value)) return String(value);
  if (Math.abs(value) >= 1000 || (Math.abs(value) > 0 && Math.abs(value) < 1e-3)) return value.toExponential(4);
  return value.toFixed(5);
}

function table(headers, rows) {
  const head = headers.map((item) => `<th>${item}</th>`).join("");
  const body = rows.map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`).join("");
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function hideChart() {
  $("chart-figure").hidden = true;
}

function drawChart(values, labels) {
  const figure = $("chart-figure");
  const canvas = $("chart");
  if (!values || !values.length) {
    hideChart();
    return;
  }
  figure.hidden = false;
  $("chart-title").textContent = labels.title;
  $("chart-y").textContent = labels.y;
  $("chart-x").textContent = labels.x;
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  const left = 46;
  const right = 12;
  const top = 12;
  const bottom = 28;
  const plotW = width - left - right;
  const plotH = height - top - bottom;
  const magnitudes = values.map((item) => Math.abs(item));
  const max = Math.max(...magnitudes, 1e-30);
  ctx.strokeStyle = "#5a5a5a";
  ctx.fillStyle = "#a0a0a0";
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.beginPath();
  ctx.moveTo(left, top);
  ctx.lineTo(left, top + plotH);
  ctx.lineTo(left + plotW, top + plotH);
  ctx.stroke();
  [0, 0.5, 1].forEach((tick) => {
    const y = top + plotH - tick * plotH;
    ctx.fillText(formatNumber(max * tick), 4, y + 3);
    ctx.strokeStyle = "#3a3a3a";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(left + plotW, y);
    ctx.stroke();
    ctx.strokeStyle = "#5a5a5a";
  });
  const gap = 2;
  const bar = Math.max(2, plotW / values.length - gap);
  magnitudes.forEach((value, index) => {
    const h = (value / max) * plotH;
    ctx.fillStyle = "#c8c8c8";
    ctx.fillRect(left + 4 + index * (bar + gap), top + plotH - h, bar, h);
  });
  ctx.fillStyle = "#a0a0a0";
  ctx.fillText("1", left, height - 8);
  ctx.fillText(String(values.length), left + plotW - 16, height - 8);
}

function renderCheck(check) {
  if (!check) return "";
  const status = check.passed ? `<span class="pass">passed</span>` : `<span class="fail">failed</span>`;
  return cards([["Full-model check", status], ["Reduced size", check.reduced_dof]]);
}

function renderBset(rows, title) {
  if (!rows || !rows.length) return "";
  return `<h3>${title}</h3>` + table(
    ["Index", "Grid", "Component", "Real", "Magnitude"],
    rows.slice(0, 16).map((row) => [row.index, row.grid ?? "", row.component ?? "", formatNumber(row.real), formatNumber(row.mag)]),
  );
}

function renderForce(rows, title) {
  if (!rows || !rows.length) return "";
  return `<h3>${title}</h3>` + table(
    ["Index", "Real", "Imag", "Magnitude"],
    rows.slice(0, 16).map((row) => [row.index, formatNumber(row.real), formatNumber(row.imag), formatNumber(row.mag)]),
  );
}

function renderResult(result) {
  $("summary").innerHTML = "";
  $("tables").innerHTML = "";
  setEmpty(!result);
  if (!result) {
    hideChart();
    return;
  }

  if (result.command === "modal") {
    const directions = Object.keys(result.mass_fraction_sum || {});
    $("summary").innerHTML = cards([
      ["View", "Modes"],
      ["Reduced size", result.reduced_dof],
      ["Interface size", result.physical_bset],
      ["Damping ratio", formatNumber(result.damping_ratio)],
      ["Damping", result.loss],
    ]) + renderCheck(result.check);
    const headers = ["Mode", "Frequency, Hz", "Damping ratio", ...directions.map((name) => `Mass ${name}`)];
    const rows = (result.modes || []).map((row) => [
      row.mode,
      formatNumber(row.frequency_hz),
      formatNumber(row.damping_ratio),
      ...directions.map((name) => formatNumber(row.mass_fraction[name])),
    ]);
    let html = table(headers, rows);
    if (result.shape) {
      html += cards([
        ["Mode shape", result.shape.mode],
        ["Frequency, Hz", formatNumber(result.shape.frequency_hz)],
        ["Interface motion", formatNumber(result.shape.bset_norm)],
        ["Interface force", result.shape.force_norm !== undefined ? formatNumber(result.shape.force_norm) : ""],
        ["Component A force", result.shape.left_force_norm !== undefined ? formatNumber(result.shape.left_force_norm) : ""],
        ["Component C force", result.shape.right_force_norm !== undefined ? formatNumber(result.shape.right_force_norm) : ""],
      ]);
      html += renderBset(result.shape.bset, "Mode shape on the interface");
      html += renderForce(result.shape.force, "Interface force");
      html += renderForce(result.shape.left_force, "Component A interface force");
      html += renderForce(result.shape.right_force, "Component C interface force");
      $("tables").innerHTML = html;
      drawChart((result.shape.bset || []).map((row) => row.mag), {
        title: `Mode ${result.shape.mode} shape`,
        y: "Interface displacement magnitude",
        x: "Interface degree of freedom",
      });
    } else {
      $("tables").innerHTML = html;
      drawChart((result.modes || []).map((row) => row.frequency_hz), {
        title: "Natural frequencies",
        y: "Frequency, Hz",
        x: "Mode number",
      });
    }
    return;
  }

  if (result.command === "contribution") {
    $("summary").innerHTML = cards([
      ["View", "Response"],
      ["Frequency", result.static ? "Static" : `${result.freq_hz} Hz`],
      ["Load point", result.load_point && result.load_point.name],
      ["Interface motion", formatNumber(result.bset_norm)],
      ["Interface force", result.force_norm !== undefined ? formatNumber(result.force_norm) : ""],
      ["Component A force", result.left_force_norm !== undefined ? formatNumber(result.left_force_norm) : ""],
      ["Component C force", result.right_force_norm !== undefined ? formatNumber(result.right_force_norm) : ""],
    ]) + renderCheck(result.check);
    const coupled = result.kind === "coupled";
    const headers = coupled
      ? ["Mode", "Hz", "Load", "Interface", "Component A force", "Component C force"]
      : ["Mode", "Hz", "Load", "Interface", "Force"];
    const rows = (result.modes || []).map((row) => coupled
      ? [row.mode, formatNumber(row.frequency_hz), formatNumber(row.load_point_fraction), formatNumber(row.bset_fraction), formatNumber(row.left_force_fraction), formatNumber(row.right_force_fraction)]
      : [row.mode, formatNumber(row.frequency_hz), formatNumber(row.load_point_fraction), formatNumber(row.bset_fraction), formatNumber(row.force_fraction ?? 0)]);
    $("tables").innerHTML =
      `<h3>Mode contributions</h3>` +
      table(headers, rows) +
      renderBset(result.bset, "Interface displacement") +
      renderForce(result.force, "Interface force") +
      renderForce(result.left_force, "Component A interface force") +
      renderForce(result.right_force, "Component C interface force");
    drawChart((result.modes || []).map((row) => row.force_fraction ?? row.left_force_fraction ?? row.bset_fraction), {
      title: "Mode contribution to the response",
      y: "Contribution fraction",
      x: "Mode number",
    });
  }
}

async function run(path, body) {
  const payload = await api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  updateSession(payload.session);
  return payload.result;
}

async function prepareModel() {
  const key = setupKey();
  if (state.preparedKey === key && state.session.model) return;
  if (isPair()) {
    await run("/api/couple", {
      left: selectedPath("couple-left", "couple-left-path"),
      right: selectedPath("couple-right", "couple-right-path"),
      modes: Number($("reduce-modes").value),
      bset_map: $("couple-map").value.trim(),
      check: $("reduce-check").checked,
    });
    await loadDeliveryInfo(
      selectedPath("couple-left", "couple-left-path"),
      selectedPath("couple-right", "couple-right-path"),
    );
  } else {
    await run("/api/reduce", {
      delivery: selectedPath("reduce-delivery", "reduce-path"),
      modes: Number($("reduce-modes").value),
      keep_grid: keepGridList($("reduce-keep").value),
      patch_grids: $("reduce-patch").value,
      load_residual: $("reduce-residual").value,
      check: $("reduce-check").checked,
      cutoff: $("reduce-cutoff").value,
      loss: Number($("modal-loss").value),
    });
    await loadDeliveryInfo(selectedPath("reduce-delivery", "reduce-path"));
  }
  state.preparedKey = key;
}

async function withWork(action) {
  setError("");
  setStatus("Working");
  try {
    await prepareModel();
    const result = await action();
    renderResult(result);
    setStatus("Done");
  } catch (error) {
    setError(error.message);
    setStatus("Error");
  }
}

async function loadDeliveryInfo(path, extraPath) {
  if (!path) return;
  const info = await api(`/api/delivery?path=${encodeURIComponent(path)}`);
  let points = info.load_points || [];
  if (extraPath) {
    const extra = await api(`/api/delivery?path=${encodeURIComponent(extraPath)}`);
    const seen = new Set(points.map((point) => point.name));
    (extra.load_points || []).forEach((point) => {
      if (!seen.has(point.name)) points.push(point);
    });
  }
  state.loadPoints = points;
  fillLoadSelect($("contrib-load"), points);
  if (!isPair() && info.n_bset) {
    $("reduce-modes").max = Math.max(1, info.n_bset - 1);
  }
}

function fillLoadSelect(select, points) {
  const current = select.value;
  select.innerHTML = "";
  points.forEach((point) => {
    const option = document.createElement("option");
    option.value = point.name;
    option.textContent = point.name;
    select.appendChild(option);
  });
  if ([...select.options].some((option) => option.value === current)) select.value = current;
}

function syncModelType() {
  const pair = isPair();
  $("single-fields").hidden = pair;
  $("pair-fields").hidden = !pair;
  $("side-field").hidden = !pair;
  if (pair && Number($("reduce-modes").value) === 6) $("reduce-modes").value = "13";
  if (!pair && Number($("reduce-modes").value) === 13) $("reduce-modes").value = "6";
  const path = pair
    ? selectedPath("couple-right", "couple-right-path")
    : selectedPath("reduce-delivery", "reduce-path");
  const extra = pair ? selectedPath("couple-left", "couple-left-path") : null;
  loadDeliveryInfo(pair ? extra : path, pair ? path : null).catch((error) => setError(error.message));
}

async function boot() {
  document.querySelectorAll("#tabs button").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.tab));
  });
  $("type-single").addEventListener("change", syncModelType);
  $("type-pair").addEventListener("change", syncModelType);
  $("reduce-delivery").addEventListener("change", () => loadDeliveryInfo($("reduce-delivery").value));
  $("couple-left").addEventListener("change", () => syncModelType());
  $("couple-right").addEventListener("change", () => syncModelType());

  const listed = await api("/api/deliveries");
  state.deliveries = listed.deliveries || [];
  fillSelect($("reduce-delivery"), state.deliveries, "pyyeti_outboard");
  fillSelect($("couple-left"), state.deliveries, "plate1_cb");
  fillSelect($("couple-right"), state.deliveries, "plate2_cb");
  await loadDeliveryInfo($("reduce-delivery").value);
  $("side-field").hidden = !isPair();
  updateSession(await api("/api/session"));

  $("run-modal").onclick = () => withWork(() => run("/api/modal", {
    model: state.session.model,
    mode: Number($("modal-mode").value),
    loss: Number($("modal-loss").value),
    check: $("modal-check").checked,
  }));
  $("run-contribution").onclick = () => withWork(() => run("/api/contribution", {
    model: state.session.model,
    load_point: $("contrib-load").value || (state.loadPoints[0] && state.loadPoints[0].name) || null,
    side: $("contrib-side").value,
    freq: $("contrib-static").checked ? null : Number($("contrib-freq").value),
    static: $("contrib-static").checked,
    loss: Number($("contrib-loss").value),
    amplitude: Number($("solve-amp").value),
    check: $("contrib-check").checked,
  }));
}

boot().catch((error) => setError(error.message));
