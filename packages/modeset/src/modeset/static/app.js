const state = {
  deliveries: [],
  session: {},
  loadPoints: [],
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
  if (!message) {
    box.hidden = true;
    box.textContent = "";
    return;
  }
  box.hidden = false;
  box.textContent = message;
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
  const override = $(pathId) ? $(pathId).value.trim() : "";
  return override || $(selectId).value;
}

function keepGridList(text) {
  return text.split(",").map((item) => item.trim()).filter(Boolean);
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
  const bits = [];
  if (session.kind) bits.push(session.kind);
  if (session.model) bits.push(session.model);
  $("session").textContent = bits.length ? bits.join(" · ") : "No model yet";
  if (session.model) {
    $("solve-model").placeholder = session.model;
    $("modal-model").placeholder = session.model;
    $("contrib-model").placeholder = session.model;
  }
}

function cards(entries) {
  return `<div class="metrics">${entries
    .filter((item) => item[1] !== undefined && item[1] !== null && item[1] !== "")
    .map(([label, value]) => `<div class="metric"><span>${label}</span><b>${value}</b></div>`)
    .join("")}</div>`;
}

function setEmpty(visible) {
  $("empty").hidden = !visible;
}

function formatNumber(value) {
  if (typeof value !== "number") return value;
  if (!Number.isFinite(value)) return String(value);
  if (Math.abs(value) >= 1000 || (Math.abs(value) > 0 && Math.abs(value) < 1e-3)) return value.toExponential(4);
  return value.toFixed(5);
}

function table(headers, rows) {
  const head = headers.map((item) => `<th>${item}</th>`).join("");
  const body = rows
    .map((row) => `<tr>${row.map((cell) => `<td>${cell}</td>`).join("")}</tr>`)
    .join("");
  return `<div class="table-wrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

function drawBars(values, color) {
  const canvas = $("chart");
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  if (!values || !values.length) {
    canvas.hidden = true;
    return;
  }
  canvas.hidden = false;
  const magnitudes = values.map((item) => Math.abs(item));
  const max = Math.max(...magnitudes, 1e-30);
  const positives = magnitudes.filter((item) => item > 0);
  const minPositive = positives.length ? Math.min(...positives) : max;
  const useLog = max / minPositive > 80;
  const scaled = magnitudes.map((item) => {
    if (!useLog) return item / max;
    if (item <= 0) return 0;
    const top = Math.log10(max);
    const bottom = Math.log10(minPositive);
    return (Math.log10(item) - bottom) / Math.max(top - bottom, 1e-12);
  });
  const gap = 2;
  const bar = Math.max(2, (width - 20) / values.length - gap);
  ctx.strokeStyle = "#ddd8cc";
  ctx.beginPath();
  ctx.moveTo(8, height - 12);
  ctx.lineTo(width - 8, height - 12);
  ctx.stroke();
  scaled.forEach((value, index) => {
    const h = Math.max(value, 0) * (height - 28);
    ctx.fillStyle = color;
    ctx.fillRect(10 + index * (bar + gap), height - 12 - h, bar, h);
  });
}

function renderCheck(check) {
  if (!check) return "";
  const status = check.passed ? `<span class="pass">passed</span>` : `<span class="fail">failed</span>`;
  const cases = (check.cases || [])
    .map((item) => `${item.name}: ${item.passed ? "pass" : "fail"}`)
    .join(" · ");
  return cards([["checker", status], ["reduced dof", check.reduced_dof]]) + (cases ? `<p>${cases}</p>` : "");
}

function renderBset(rows, title) {
  if (!rows || !rows.length) return "";
  const shown = rows.slice(0, 16);
  return `<h3>${title}</h3>` + table(
    ["index", "grid", "comp", "real", "mag"],
    shown.map((row) => [row.index, row.grid ?? "", row.component ?? "", formatNumber(row.real), formatNumber(row.mag)]),
  );
}

function renderForce(rows, title) {
  if (!rows || !rows.length) return "";
  const shown = rows.slice(0, 16);
  return `<h3>${title}</h3>` + table(
    ["index", "real", "imag", "mag"],
    shown.map((row) => [row.index, formatNumber(row.real), formatNumber(row.imag), formatNumber(row.mag)]),
  );
}

function renderResult(result) {
  const summary = $("summary");
  const tables = $("tables");
  summary.innerHTML = "";
  tables.innerHTML = "";
  setEmpty(!result);
  if (!result) {
    drawBars([]);
    return;
  }

  if (result.command === "reduce" || result.command === "couple") {
    summary.innerHTML = cards([
      ["command", result.command],
      ["reduced dof", result.reduced_dof],
      ["physical B-set", result.physical_bset || result.bset],
      ["interface modes", result.interface_modes],
      ["output", result.out],
    ]) + renderCheck(result.check);
    drawBars([]);
    return;
  }

  if (result.command === "solve") {
    summary.innerHTML = cards([
      ["command", "solve"],
      ["kind", result.kind],
      ["frequency Hz", result.static ? "static" : result.freq_hz],
      ["response norm", formatNumber(result.response_norm)],
      ["load", result.load_point && result.load_point.name],
      ["output", result.out],
    ]);
    drawBars([]);
    return;
  }

  if (result.command === "expand") {
    summary.innerHTML = cards([
      ["command", "expand"],
      ["physical B-set", result.physical_bset],
      ["B-set norm", formatNumber(result.bset_norm)],
      ["output", result.out],
    ]);
    tables.innerHTML = renderBset(result.bset, "Physical B-set displacement");
    drawBars((result.bset || []).map((row) => row.mag), "#1f4e79");
    return;
  }

  if (result.command === "recover") {
    summary.innerHTML = cards([
      ["command", "recover"],
      ["physical B-set", result.physical_bset],
      ["B-set norm", formatNumber(result.bset_norm)],
      ["force norm", result.force_norm !== undefined ? formatNumber(result.force_norm) : ""],
      ["left force", result.left_force_norm !== undefined ? formatNumber(result.left_force_norm) : ""],
      ["right force", result.right_force_norm !== undefined ? formatNumber(result.right_force_norm) : ""],
      ["output", result.out],
    ]);
    tables.innerHTML =
      renderBset(result.bset, "Physical B-set displacement") +
      renderForce(result.force, "Interface force") +
      renderForce(result.left_force, "Left interface force") +
      renderForce(result.right_force, "Right interface force");
    drawBars((result.force || result.left_force || result.bset || []).map((row) => row.mag), "#1f4e79");
    return;
  }

  if (result.command === "modal") {
    const directions = Object.keys(result.mass_fraction_sum || {});
    summary.innerHTML = cards([
      ["command", "modal"],
      ["reduced dof", result.reduced_dof],
      ["physical B-set", result.physical_bset],
      ["damping ratio", formatNumber(result.damping_ratio)],
      ["loss", result.loss],
    ]) + renderCheck(result.check);
    const headers = ["mode", "frequency Hz", "damping", ...directions];
    const rows = (result.modes || []).map((row) => [
      row.mode,
      formatNumber(row.frequency_hz),
      formatNumber(row.damping_ratio),
      ...directions.map((name) => formatNumber(row.mass_fraction[name])),
    ]);
    let html = table(headers, rows);
    html += `<p>mass fraction sum: ${directions.map((name) => `${name}=${formatNumber(result.mass_fraction_sum[name])}`).join(" · ")}</p>`;
    if (result.shape) {
      html += cards([
        ["shape mode", result.shape.mode],
        ["shape Hz", formatNumber(result.shape.frequency_hz)],
        ["B-set norm", formatNumber(result.shape.bset_norm)],
        ["force norm", result.shape.force_norm !== undefined ? formatNumber(result.shape.force_norm) : ""],
        ["left force", result.shape.left_force_norm !== undefined ? formatNumber(result.shape.left_force_norm) : ""],
        ["right force", result.shape.right_force_norm !== undefined ? formatNumber(result.shape.right_force_norm) : ""],
      ]);
      html += renderBset(result.shape.bset, "Recovered physical B-set shape");
      html += renderForce(result.shape.force, "Recovered interface force");
      html += renderForce(result.shape.left_force, "Left recovered force");
      html += renderForce(result.shape.right_force, "Right recovered force");
      drawBars((result.shape.bset || []).map((row) => row.mag), "#1f4e79");
    } else {
      drawBars((result.modes || []).map((row) => row.frequency_hz), "#1f4e79");
    }
    tables.innerHTML = html;
    return;
  }

  if (result.command === "contribution") {
    summary.innerHTML = cards([
      ["command", "contribution"],
      ["frequency", result.static ? "static" : `${result.freq_hz} Hz`],
      ["load", result.load_point && result.load_point.name],
      ["reconstruction", formatNumber(result.reconstruction_error)],
      ["B-set norm", formatNumber(result.bset_norm)],
      ["force norm", result.force_norm !== undefined ? formatNumber(result.force_norm) : ""],
      ["left force", result.left_force_norm !== undefined ? formatNumber(result.left_force_norm) : ""],
      ["right force", result.right_force_norm !== undefined ? formatNumber(result.right_force_norm) : ""],
    ]) + renderCheck(result.check);
    const coupled = result.kind === "coupled";
    const headers = coupled
      ? ["mode", "Hz", "load", "B-set", "left force", "right force"]
      : ["mode", "Hz", "load", "B-set", "force"];
    const rows = (result.modes || []).map((row) => coupled
      ? [row.mode, formatNumber(row.frequency_hz), formatNumber(row.load_point_fraction), formatNumber(row.bset_fraction), formatNumber(row.left_force_fraction), formatNumber(row.right_force_fraction)]
      : [row.mode, formatNumber(row.frequency_hz), formatNumber(row.load_point_fraction), formatNumber(row.bset_fraction), formatNumber(row.force_fraction ?? 0)]);
    tables.innerHTML =
      table(headers, rows) +
      renderBset(result.bset, "Physical B-set displacement") +
      renderForce(result.force, "Interface force") +
      renderForce(result.left_force, "Left interface force") +
      renderForce(result.right_force, "Right interface force");
    drawBars((result.modes || []).map((row) => row.force_fraction ?? row.left_force_fraction ?? row.bset_fraction), "#1f4e79");
  }
}

async function run(path, body) {
  setError("");
  setStatus("Running…");
  try {
    const payload = await api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    updateSession(payload.session);
    renderResult(payload.result);
    setStatus("Done");
    document.querySelector(".results").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    setError(error.message);
    setStatus("Error");
  }
}

async function loadDeliveryInfo(path, extraPath) {
  if (!path) return;
  try {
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
    fillLoadSelect($("solve-load"), state.loadPoints);
    fillLoadSelect($("contrib-load"), state.loadPoints);
    if (info.default_patch_grids) $("reduce-patch").placeholder = String(info.default_patch_grids);
  } catch (error) {
    setError(error.message);
  }
}

function modelRequest(modelField, modesField) {
  const typed = $(modelField).value.trim();
  if (typed) return { model: typed, modes: $(modesField).value };
  if (state.session.model) return { model: state.session.model, modes: $(modesField).value };
  return {
    delivery: selectedPath("reduce-delivery", "reduce-path"),
    modes: $(modesField).value || $("reduce-modes").value,
  };
}

function fillLoadSelect(select, points) {
  const current = select.value;
  select.innerHTML = `<option value="">first available</option>`;
  points.forEach((point) => {
    const option = document.createElement("option");
    option.value = point.name;
    option.textContent = `${point.name} · grid ${point.grid}.${point.component}`;
    select.appendChild(option);
  });
  if ([...select.options].some((option) => option.value === current)) select.value = current;
}

async function boot() {
  document.querySelectorAll("#tabs button").forEach((button) => {
    button.addEventListener("click", () => showTab(button.dataset.tab));
  });
  const listed = await api("/api/deliveries");
  state.deliveries = listed.deliveries || [];
  fillSelect($("reduce-delivery"), state.deliveries, "pyyeti_outboard");
  fillSelect($("couple-left"), state.deliveries, "plate1_cb");
  fillSelect($("couple-right"), state.deliveries, "plate2_cb");
  $("reduce-delivery").addEventListener("change", () => loadDeliveryInfo($("reduce-delivery").value));
  $("couple-right").addEventListener("change", () => loadDeliveryInfo($("couple-right").value));
  await loadDeliveryInfo($("reduce-delivery").value);
  const session = await api("/api/session");
  updateSession(session);

  $("run-reduce").onclick = () => run("/api/reduce", {
    delivery: selectedPath("reduce-delivery", "reduce-path"),
    modes: Number($("reduce-modes").value),
    keep_grid: keepGridList($("reduce-keep").value),
    patch_grids: $("reduce-patch").value,
    load_residual: $("reduce-residual").value,
    check: $("reduce-check").checked,
    cutoff: $("reduce-cutoff").value,
  });
  $("run-couple").onclick = () => run("/api/couple", {
    left: $("couple-left-path").value.trim() || $("couple-left").value,
    right: $("couple-right-path").value.trim() || $("couple-right").value,
    modes: Number($("couple-modes").value),
    bset_map: $("couple-map").value.trim(),
    check: $("couple-check").checked,
  }).then(() => loadDeliveryInfo(
    $("couple-left-path").value.trim() || $("couple-left").value,
    $("couple-right-path").value.trim() || $("couple-right").value,
  ));
  $("run-solve").onclick = () => run("/api/solve", {
    model: $("solve-model").value.trim(),
    load_point: $("solve-load").value,
    side: $("solve-side").value,
    freq: $("solve-static").checked ? null : Number($("solve-freq").value),
    static: $("solve-static").checked,
    loss: Number($("solve-loss").value),
    amplitude: Number($("solve-amp").value),
  });
  $("run-expand").onclick = () => run("/api/expand", { solution: $("expand-solution").value.trim() });
  $("run-recover").onclick = () => run("/api/recover", { result: $("recover-result").value.trim() });
  $("run-modal").onclick = () => run("/api/modal", {
    ...modelRequest("modal-model", "modal-modes"),
    mode: Number($("modal-mode").value),
    loss: Number($("modal-loss").value),
    check: $("modal-check").checked,
  });
  $("run-contribution").onclick = () => run("/api/contribution", {
    ...modelRequest("contrib-model", "contrib-modes"),
    load_point: $("contrib-load").value,
    side: $("contrib-side").value,
    freq: $("contrib-static").checked ? null : Number($("contrib-freq").value),
    static: $("contrib-static").checked,
    loss: Number($("contrib-loss").value),
    check: $("contrib-check").checked,
  });
}

boot().catch((error) => setError(error.message));
