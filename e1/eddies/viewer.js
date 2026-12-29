// Offline only. All slices have layout [time][y][x], starting at the bottom left.
const $ = (id) => document.getElementById(id);
const [nx, ny, nz] = config.dims;
const N = nx * ny,
  steps = config.steps,
  H = config.history;
const maps = Array.from(document.querySelectorAll(".plane canvas"));
const labels = Array.from(document.querySelectorAll(".map-title small"));
const option = (id, value, text) => $(id).add(new Option(text, value));
const sign = (v) => (v < 0 ? "−" : v > 0 ? "+" : "") + Math.abs(v);
const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
const fmt = (v) => (Number.isFinite(v) ? Number(v.toPrecision(4)).toString().replace("-", "−") : "—");
const sup = (n) =>
  String(n)
    .split("")
    .map((v) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[Number(v)])
    .join("");
// Payload: H inputs + solver targets, then free/reset pairs per model.
const offset = (k, mode, model = 0) =>
  mode === "obs" || k <= 0 ? H - 1 + k : H + (model * 2 + (mode === "free" ? 1 : 2)) * steps + k - 1;
const [primary, baseline] = config.models;
const frameCount = H + (1 + 2 * config.models.length) * steps;
document.title = `Gkeyll vs FAFT ${primary.label}`;
$("modelName").textContent = primary.label;
$("forecastName").textContent = baseline ? primary.label : primary.size;
$("seedFrames").textContent = `${config.start - H + 1}–${config.start}`;
$("syntheticLead").textContent = `+${2 * (H + 1)} µs`;
$("inputCount").textContent = H;
maps[1].setAttribute("aria-label", `FAFT zero-shift ${primary.label} forecast`);
$("modelInfo").textContent = config.models
  .map(
    (m) =>
      `${m.label} targets (${(m.parameters / 1e6).toFixed(2)}M parameters, ${m.depth} blocks, ${m.loss}, batch ${m.batch}, ${m.trainingRuns} training runs)`,
  )
  .join(" / ");
if (baseline) {
  option("third", "model", baseline.label);
  $("modelHelp").hidden = false;
  $("baselineLabel").textContent = baseline.label;
  $("primaryLabel").textContent = primary.label;
  if (primary.trainingRuns !== baseline.trainingRuns) {
    $("modelDifference").textContent =
      `The models trained on ${primary.trainingRuns} and ${baseline.trainingRuns} runs respectively. Size, budget and startup sampling also differ. Each forecast uses its own training scales.`;
  } else if (primary.depth !== baseline.depth) {
    $("modelDifference").textContent =
      `Both trained on the same ${primary.trainingRuns} runs. Depth, training loss, batch size and target count differ. This comparison does not isolate depth.`;
  } else {
    $("modelDifference").textContent =
      primary.size === baseline.size
        ? "The architecture is the same. Each model trained from scratch on its own schedule."
        : "Model size and training budget both differ.";
  }
}
let mode = "free",
  frame = 4,
  timer = null,
  probe = null,
  current = null,
  request = "";

for (const c of config.cases) option("case", c.id, `${c.id}   ·   ${c.k.toFixed(1)}   ·   ${sign(c.d)}`);
// Links may select only a packaged run and a sampled time, never an arbitrary map path.
const params = new URLSearchParams(location.search);
const runId = params.get("run"),
  us = params.get("us");
if (config.cases.some((c) => c.id === runId)) $("case").value = runId;
if (us && /^\d+$/.test(us) && Number(us) % 2 === 0 && Number(us) <= 2 * steps) frame = Number(us) / 2;
for (const [key, values] of Object.entries(config.fields)) option("field", key, values[0]);
for (let i = 0; i < nz; i++) {
  if (!Object.keys(config.inline).length || i === config.middle) {
    option("z", i, `${i + 1} / ${nz}   ·   ${sign(((i + 0.5) * 360) / nz - 180)}°`);
  }
}
$("z").value = config.middle;
$("z").disabled = $("z").length === 1;
$("seek").min = 1 - H;
$("seek").max = steps;
for (const map of document.querySelectorAll(".map")) {
  const tics = document.createElement("div");
  tics.className = "tics";
  tics.innerHTML = "<span>−4 cm</span><span>0</span><span>+8 cm</span>";
  map.append(tics);
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${nx} ${ny}`);
  svg.setAttribute("preserveAspectRatio", "none");
  for (const kind of ["reference", "forecast"]) {
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("class", kind + "-path");
    svg.append(path);
  }
  map.querySelector(".plane").append(svg);
}
function selectComparison() {
  let right = "error";
  if (location.hash === "#models" && baseline) right = "model";
  if (location.hash === "#forecasts") right = "other";
  if (location.hash === "#outlines") right = "outlines";
  $("third").value = right;
  if (current) draw();
}
selectComparison();
window.addEventListener("hashchange", selectComparison);
for (const t of [0, 2, 4, 8, 16, 32, 64, 128, 200]) {
  const b = document.createElement("button");
  b.textContent = t ? `+${t} µs` : "Last input";
  b.dataset.frame = t / 2;
  b.onclick = () => jump(t / 2);
  $("jumps").append(b);
}

// The graph and metrics always use unsmoothed values on the chosen plane.
function prepare(base64) {
  const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
  const raw = new Float32Array(bytes.buffer);
  if (raw.length !== N * frameCount) throw Error("Wrong field dimensions");
  const [name, exponent, unit] = config.fields[$("field").value];
  const units = exponent === 0 ? unit : `×10${sup(exponent)} ${unit}`;
  const factor = 10 ** exponent;
  const full = [],
    fluct = [];
  for (let t = 0; t < frameCount; t++) {
    const values = new Float64Array(N),
      deviations = new Float64Array(N);
    for (let x = 0; x < nx; x++) {
      let sum = 0;
      for (let i = x; i < N; i += nx) {
        values[i] = raw[t * N + i] / factor;
        sum += values[i];
      }
      for (let i = x; i < N; i += nx) deviations[i] = values[i] - sum / ny;
    }
    full.push(values);
    fluct.push(deviations);
  }
  const energy = fluct.slice(0, H + steps).reduce((s, a) => s + a.reduce((b, v) => b + v * v, 0), 0);
  return {
    name,
    units,
    full,
    fluct,
    scores: alignment(fluct, 0),
    baseline: baseline ? alignment(fluct, 1) : null,
    level: 1.5 * Math.sqrt(energy / ((H + steps) * N)),
    run: config.cases.find((c) => c.id === $("case").value),
  };
}
function alignment(fluct, model) {
  const scores = { free: [], reset: [] };
  for (let k = 1; k <= steps; k++) {
    const truth = fluct[offset(k, "obs")];
    for (const which of ["free", "reset"]) {
      const forecast = fluct[offset(k, which, model)];
      let xy = 0,
        xx = 0,
        yy = 0;
      for (let j = 0; j < N; j++) {
        xy += forecast[j] * truth[j];
        xx += forecast[j] ** 2;
        yy += truth[j] ** 2;
      }
      scores[which][k] = {
        cor: xx * yy ? xy / Math.sqrt(xx * yy) : NaN,
        rms: yy ? Math.sqrt(xx / yy) : NaN,
      };
    }
  }
  return scores;
}
function displayScale() {
  const data = $("view").value === "fluct" ? current.fluct : current.full;
  let max = 0,
    power = 0;
  for (let k = 1 - H; k <= steps; k++) {
    const truth = data[offset(k, "obs")];
    for (const value of truth) power += value * value;
    for (let model = 0; model < config.models.length; model++) {
      for (const which of ["free", "reset"]) {
        const forecast = data[offset(k, which, model)];
        for (let j = 0; j < N; j++) {
          max = Math.max(
            max,
            Math.abs(truth[j]),
            Math.abs(forecast[j]),
            Math.abs(forecast[j] - truth[j]),
          );
        }
      }
    }
  }
  if (!Number.isFinite(max)) throw Error("Nonfinite map");
  const knee = Math.sqrt(power / (N * (H + steps))) * 0.56 || 1;
  current.data = data;
  current.knee = knee;
  current.range = Math.asinh(max / knee) || 1;
  $("units").textContent = current.units;
  $("negative").textContent = "−" + fmt(max);
  $("positive").textContent = "+" + fmt(max);
}
function loadSlice() {
  stop();
  probe = null;
  document.body.classList.add("loading");
  $("warning").hidden = true;
  delete document.body.dataset.ready;
  request = [$("case").value, $("field").value, $("z").value].join("-");
  if (config.inline[request]) return window.receive(request, config.inline[request]);
  const script = document.createElement("script"),
    key = request;
  script.src = `maps/${key}.js`;
  script.onload = () => script.remove();
  script.onerror = () => {
    if (request === key)
      warn("Missing local map. Keep index.html beside the maps folder, or open midplane.html.");
    script.remove();
  };
  document.head.append(script);
}
function warn(text) {
  stop();
  $("warning").textContent = text;
  $("warning").hidden = false;
  $("content").hidden = true;
  document.body.classList.remove("loading");
}
window.receive = (key, payload) => {
  if (key !== request) return;
  try {
    current = prepare(payload);
    displayScale();
    $("content").hidden = false;
    document.body.classList.remove("loading");
    draw();
    document.body.dataset.ready = key;
  } catch (e) {
    warn("Unable to render this slice: " + e.message);
  }
};

// Negative and positive excursions share a dark zero and a fixed, symmetric asinh range.
const stops = [
  [190, 248, 255],
  [43, 203, 235],
  [20, 102, 157],
  [10, 20, 36],
  [155, 58, 51],
  [251, 141, 54],
  [255, 240, 165],
];
const palette = [];
for (let k = 0; k <= 4096; k++) {
  const u = (k * 6) / 4096,
    i = Math.min(5, Math.floor(u)),
    f = u - i;
  palette.push(stops[i].map((c, j) => Math.round(c + f * (stops[i + 1][j] - c))));
}
// Keep the scale visible even if a background tab discards its canvas buffers.
$("bar").style.background =
  `linear-gradient(to right, ${stops.map((rgb) => `rgb(${rgb.join(",")})`).join(",")})`;
function raster(canvas, data) {
  const mag = $("sampling").value === "native" ? 1 : 8;
  const w = nx * mag,
    h = ny * mag;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    canvas.style.imageRendering = mag === 1 ? "pixelated" : "auto";
  }
  const ctx = canvas.getContext("2d"),
    img = ctx.createImageData(w, h);
  // Interpolate scalar cell centers, wrapping only the periodic binormal axis.
  for (let j = 0, t = 0; j < h; j++) {
    const y = ny - (j + 0.5) / mag - 0.5,
      b = Math.floor(y),
      fy = y - b;
    const low = ((b + ny) % ny) * nx,
      high = ((b + 1) % ny) * nx;
    for (let i = 0; i < w; i++) {
      const x = clamp((i + 0.5) / mag - 0.5, 0, nx - 1),
        a = Math.floor(x),
        fx = x - a,
        c = Math.min(a + 1, nx - 1);
      const v =
        ((1 - fx) * data[low + a] + fx * data[low + c]) * (1 - fy) +
        ((1 - fx) * data[high + a] + fx * data[high + c]) * fy;
      const rgb = palette[Math.round(2048 * (1 + Math.asinh(v / current.knee) / current.range))];
      img.data[t++] = rgb[0];
      img.data[t++] = rgb[1];
      img.data[t++] = rgb[2];
      img.data[t++] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}
// Marching squares on a single fluctuation field. Wrap y only.
function isolines(field, level) {
  const segments = [];
  const value = (i, j) => field[((j + ny) % ny) * nx + i];
  for (let y = -1; y < ny; y++)
    for (let x = 0; x < nx - 1; x++) {
      const v = [value(x, y), value(x + 1, y), value(x + 1, y + 1), value(x, y + 1)];
      const X = [x + 0.5, x + 1.5, x + 1.5, x + 0.5],
        Y = [ny - y - 0.5, ny - y - 0.5, ny - y - 1.5, ny - y - 1.5];
      for (const threshold of [-level, level]) {
        const points = [];
        for (let i = 0; i < 4; i++) {
          const j = (i + 1) % 4;
          if (v[i] >= threshold === v[j] >= threshold) continue;
          const f = (threshold - v[i]) / (v[j] - v[i]);
          points.push(`${X[i] + f * (X[j] - X[i])},${Y[i] + f * (Y[j] - Y[i])}`);
        }
        if (points.length === 4 && v[0] >= threshold !== v[0] + v[1] + v[2] + v[3] >= 4 * threshold) {
          points.push(points.shift());
        }
        for (let i = 0; i < points.length; i += 2) segments.push("M" + points[i] + "L" + points[i + 1]);
      }
    }
  return segments.join("");
}
function drawMaps(comparison) {
  const right = $("third").value;
  const compare = right === "outlines";
  const solver = $("contours").checked;
  const neural = $("predicted").checked && frame > 0;
  // Use one physical threshold derived from Gkeyll. Never renormalize the forecast.
  const contour = (which, model = 0) =>
    isolines(current.fluct[offset(frame, which, model)], current.level);
  const truth = solver || compare ? contour("obs") : "";
  const prediction = frame > 0 && (neural || compare) ? contour(mode) : "";
  const alternate = neural && comparison ? contour(...comparison) : "";
  const overlay = [
    [solver ? truth : "", ""],
    [solver ? truth : "", neural ? prediction : ""],
    compare ? [truth, prediction] : [comparison && solver ? truth : "", alternate],
  ];
  $("outlineKey").hidden = !compare;
  $("outlineKey").querySelector(".forecast-line").hidden = frame <= 0;
  labels[2].hidden = compare;
  maps[2].parentElement.classList.toggle("outlines-only", compare);
  maps[2].setAttribute(
    "aria-label",
    compare ? "Gkeyll and forecast outlines" : $("third").selectedOptions[0].textContent,
  );
  maps.forEach((canvas, i) => {
    if (i !== 2 || !compare) raster(canvas, current.shown[i]);
    const plane = canvas.parentElement;
    plane.querySelector(".reference-path").setAttribute("d", overlay[i][0]);
    plane.querySelector(".forecast-path").setAttribute("d", overlay[i][1]);
  });
}
function trace() {
  if (!current) return;
  const canvas = $("trace"),
    ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth,
    height = canvas.clientHeight;
  const L = 33,
    R = width - 24,
    T = 13,
    B = height - 23;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const x = (k) => L + ((R - L) * k) / steps,
    y = (v) => T + ((B - T) * (1 - v)) / 2;
  ctx.font = "11px -apple-system, system-ui, sans-serif";
  const line = (x1, y1, x2, y2, c) => {
    ctx.strokeStyle = c;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };
  for (const v of [-1, 0, 1]) {
    line(L, y(v), R, y(v), v ? "#263645" : "#536374");
    ctx.fillStyle = "#a5b7cd";
    ctx.textAlign = "right";
    ctx.fillText(sign(v), L - 9, y(v) + 4);
  }
  for (let k = 0; k <= steps; k += width < 550 ? 25 : 10) {
    ctx.textAlign = "center";
    ctx.fillText(k === steps ? `${2 * k} µs` : 2 * k, x(k), height - 4);
  }
  const models = $("third").value === "model";
  $("primaryTrace").textContent = models ? `${primary.label} · ${mode}` : "Free rollout";
  $("secondaryTrace").textContent = models ? `${baseline.label} · ${mode}` : "Reset every 2 µs";
  const series = [
    [models ? current.baseline[mode] : current.scores.reset, "#ffbd75", !models && mode === "reset"],
    [models ? current.scores[mode] : current.scores.free, "#63ddcd", models || mode === "free"],
  ];
  for (const [curve, color, active] of series) {
    ctx.beginPath();
    ctx.lineWidth = active ? 2.3 : 1.55;
    ctx.strokeStyle = color;
    for (let k = 1; k <= steps; k++) {
      const v = curve[k].cor;
      if (Number.isFinite(v)) ctx.lineTo(x(k), y(v));
    }
    ctx.stroke();
  }
  if (frame > 0) {
    line(x(frame), T - 3, x(frame), B + 3, "#e1edf9a9");
    for (const [curve, color, active] of series) {
      const v = curve[frame].cor;
      if (!Number.isFinite(v)) continue;
      ctx.beginPath();
      ctx.arc(x(frame), y(v), active ? 4 : 3, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
      ctx.strokeStyle = "#101a28";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
}
function inspect() {
  $("maps").classList.toggle("hover", !!probe);
  if (!probe) {
    labels[0].textContent = "Solver";
    if (frame <= 0) {
      labels[1].textContent = "Input";
      labels[2].textContent = "No forecast";
    } else if (["model", "other"].includes($("third").value)) {
      const correlation = (curve) => {
        const r = curve[frame].cor;
        return Number.isFinite(r) ? `r = ${r.toFixed(3)}` : "r = —";
      };
      const other = mode === "free" ? "reset" : "free";
      labels[1].textContent = correlation(current.scores[mode]);
      labels[2].textContent = correlation(
        $("third").value === "model" ? current.baseline[mode] : current.scores[other],
      );
    } else {
      labels[1].textContent = mode === "free" ? `Step ${frame}` : "One step";
      labels[2].textContent = "Forecast − solver";
    }
    $("probe").textContent = "Hover to compare the same cell. Click the trace to jump in time.";
    return;
  }
  const { x, y } = probe;
  $("maps").style.setProperty("--xc", `${(100 * (x + 0.5)) / nx}%`);
  $("maps").style.setProperty("--yc", `${(100 * (ny - y - 0.5)) / ny}%`);
  for (let j = 0; j < 3; j++) labels[j].textContent = fmt(current.shown[j][y * nx + x]);
  $("probe").textContent =
    `Cell ${x + 1}, ${y + 1}   ·   x = ${(-4 + (12 * (x + 0.5)) / nx).toFixed(2)} cm   ·   y = ${(18.426927174562848 * ((y + 0.5) / ny - 0.5)).toFixed(2)} cm   ·   ${current.units}`;
}
function draw() {
  if (!current) return;
  const truth = current.data[offset(frame, "obs")],
    forecast = current.data[offset(frame, mode)];
  const error = forecast.map((v, i) => v - truth[i]);
  const other = mode === "free" ? "reset" : "free";
  $("third").options[1].textContent = other === "reset" ? "One-step reset" : "Free rollout";
  const right = $("third").value;
  const comparison = right === "model" ? [mode, 1] : right === "other" ? [other, 0] : null;
  current.shown = [truth, forecast, comparison ? current.data[offset(frame, ...comparison)] : error];
  drawMaps(comparison);
  $("seek").value = frame;
  $("elapsed").textContent = `${sign(2 * frame)} µs`;
  $("time").textContent = `${frame * 2} / 200 µs`;
  $("clock").textContent =
    `Frame ${config.start + frame}  ·  t = ${current.run.time[frame + H - 1].toFixed(2)} µs`;
  $("context").textContent =
    frame <= 0
      ? "Observed input · not a forecast"
      : mode === "reset"
        ? `2 µs forecast from ${H} solver frames`
        : frame <= H
          ? `Inputs: ${H + 1 - frame} observed + ${frame - 1} predicted`
          : `All ${H} inputs are predictions`;
  $("explanation").textContent =
    mode === "free"
      ? `${H} initial frames. No further observations.`
      : `Use the ${H} real frames before every target.`;
  $("prev").disabled = frame === 1 - H;
  $("next").disabled = frame === steps;
  for (const k of ["free", "reset"]) $(k).setAttribute("aria-pressed", mode === k);
  for (const j of $("jumps").children) j.setAttribute("aria-pressed", frame === Number(j.dataset.frame));
  const score = current.scores[mode][frame];
  $("cor").textContent = score && Number.isFinite(score.cor) ? score.cor.toFixed(3) : "—";
  $("retained").textContent =
    score && Number.isFinite(score.rms) ? (100 * score.rms).toFixed(1) + "%" : "—";
  $("rmse").textContent = frame > 0 ? fmt(Math.sqrt(error.reduce((s, v) => s + v * v, 0) / N)) : "—";
  inspect();
  trace();
}
function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "▶ Play";
}
function jump(k) {
  stop();
  frame = clamp(k, 1 - H, steps);
  draw();
}
function play() {
  if (timer !== null) return stop();
  if (frame === steps) jump(0);
  $("play").textContent = "Ⅱ Pause";
  timer = setInterval(
    () => {
      frame++;
      draw();
      if (frame >= steps) stop();
    },
    1000 / Number($("speed").value),
  );
}
for (const name of ["case", "field", "z"]) $(name).onchange = loadSlice;
$("view").onchange = () => {
  if (current) {
    displayScale();
    draw();
  }
};
for (const name of ["sampling", "third", "contours", "predicted"]) $(name).onchange = draw;
for (const name of ["free", "reset"])
  $(name).onclick = () => {
    mode = name;
    draw();
  };
$("seek").oninput = (e) => jump(Number(e.target.value));
$("prev").onclick = () => jump(frame - 1);
$("next").onclick = () => jump(frame + 1);
$("play").onclick = play;
$("speed").onchange = () => {
  if (timer !== null) {
    stop();
    play();
  }
};
$("trace").onclick = (e) => jump(Math.round(((e.offsetX - 33) / ($("trace").clientWidth - 57)) * steps));
for (const canvas of maps) {
  canvas.onpointermove = (e) => {
    const r = canvas.getBoundingClientRect();
    probe = {
      x: clamp(Math.floor(((e.clientX - r.left) * nx) / r.width), 0, nx - 1),
      y: clamp(ny - 1 - Math.floor(((e.clientY - r.top) * ny) / r.height), 0, ny - 1),
    };
    inspect();
  };
  canvas.onpointerleave = () => {
    probe = null;
    inspect();
  };
}
window.addEventListener("keydown", (e) => {
  if (
    e.target.tagName === "SELECT" ||
    e.target.type === "checkbox" ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey ||
    !current
  )
    return;
  if (e.key === " ") {
    e.preventDefault();
    play();
  }
  if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
    e.preventDefault();
    jump(frame + (e.key === "ArrowRight" ? 1 : -1) * (e.shiftKey ? 10 : 1));
  }
});
window.addEventListener("resize", trace);
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stop();
});
loadSlice();
