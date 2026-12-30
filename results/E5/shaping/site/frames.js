// An atlas clip is a cold rollout or a training cut, never a reset prediction.
(() => {
  const hashes = CLIP_HASHES;
  const fields = CLIP_FIELDS;
  const nx = 36,
    ny = 24,
    N = nx * ny,
    steps = 100;
  const dialog = document.getElementById("frames");
  const $ = (id) => document.getElementById("frame" + id[0].toUpperCase() + id.slice(1));
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const format = (v) => (Number.isFinite(v) ? String(+v.toPrecision(4)).replace("-", "−") : "—");
  const model = new Map(data.dense.cases.map((c) => [[c.k, c.d, c.p].join(), c]));
  const training = new Map(data.cases.map((c) => [c.run, c]));
  fields.forEach(([label], i) => $("field").add(new Option(label, i)));
  let request, current, clip, panels, frame, timer, probe;
  /*RASTER*/

  function windowFor(c) {
    const m = model.get([c.k, c.d, c.p].join());
    const g = m.kind === "pilot" ? training.get(m.original) : null;
    const stop = mode === "archive" ? Math.round(g.B[12][1] / 2) : mode === "matched" ? g.stop : 1000;
    const keys = [];
    if (g && (mode === "archive" || stop === g.stop)) keys.push(g.run + "-" + stop);
    if (stop <= 1000) keys.push(m.run + "-" + stop);
    const paired = keys.length === 2;
    const names = paired
      ? ["Gkeyll", "Deep XL MSE", "Model − Gkeyll"]
      : [stop > 1000 ? "Gkeyll" : "Deep XL MSE"];
    const source = paired
      ? `Training run ${g.run} and cold rollout ${m.run} · Matched frame numbers`
      : stop > 1000
      ? "Gkeyll only · Archive window ends after the model’s 2 ms limit"
      : g
      ? "Model only · Gkeyll ended before 2 ms"
      : `Model only · ${describe(m)} · No training reference`;
    return { stop, keys, names, paired, source };
  }

  async function load(key, signal) {
    if (!Object.hasOwn(hashes, key)) throw Error("Unavailable window");
    const res = await fetch(`frames/v1/${key}.bin`, {
      signal,
      mode: "same-origin",
      redirect: "error",
      credentials: "omit",
    });
    if (!res.ok) throw Error("Missing clip");
    const body = await res.arrayBuffer();
    if (body.byteLength !== fields.length * steps * N * 4) throw Error("Wrong dimensions");
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", body));
    if (Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("") !== hashes[key])
      throw Error("Changed clip");
    return new Float32Array(body);
  }

  function stop() {
    clearInterval(timer);
    timer = null;
    $("play").textContent = "Play";
  }
  function play() {
    stop();
    if (!current) return;
    timer = setInterval(() => seek((frame + 1) % steps), 1000 / +$("speed").value);
    $("play").textContent = "Pause";
  }
  function seek(t) {
    if (!current) return;
    frame = clamp(t, 0, steps - 1);
    $("seek").value = frame + 1;
    $("index").textContent = `${frame + 1} / ${steps}`;
    $("time").textContent = `G${clip.stop - 99 + frame} · ${2 * (clip.stop - 99 + frame)} µs`;
    $("seek").setAttribute("aria-valuetext", $("time").textContent);
    draw();
  }
  function clear() {
    request?.abort();
    stop();
    current = clip = panels = probe = null;
    $("body").hidden = true;
    $("maps").replaceChildren();
    dialog.removeAttribute("data-ready");
  }
  async function openFrames() {
    clear();
    endPreview();
    clip = windowFor(selected);
    dialog.classList.toggle("single", !clip.paired);
    $("title").textContent = `${selected.run}  ·  ${desc(selected)}`;
    $("source").textContent = `${clip.source}  ·  ${2 * (clip.stop - 99)}–${2 * clip.stop} µs`;
    $("load").hidden = false;
    $("retry").hidden = true;
    $("load").firstElementChild.textContent = "Loading 100 midplane frames…";
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
    const controller = (request = new AbortController());
    const timeout = setTimeout(() => controller.abort(), 45000);
    try {
      const raw = await Promise.all(clip.keys.map((k) => load(k, controller.signal)));
      if (request !== controller || !dialog.open) return;
      if (controller.signal.aborted) throw Error("Timed out");
      clip.raw = raw;
      $("maps").innerHTML = clip.names
        .map(
          (name, i) => `
        <figure><figcaption>(${String.fromCharCode(97 + i)}) ${name}<span></span></figcaption>
        <div class="framePlane"><canvas aria-label="${name}"></canvas>
        <svg viewBox="0 0 36 24" aria-hidden="true" fill="none">
          <path d="M12 0V24" stroke="white" stroke-width=".1" stroke-dasharray=".5 .35" opacity=".7"/>
          <path d="M${cell} 0h1l-.5 .8z" fill="#fff"/>
          <path class="lines" stroke="${i === 1 ? "#bdff7b" : "white"}" stroke-width=".095"/>
          <rect width="1" height="1" stroke="white" stroke-width=".12" visibility="hidden"/>
        </svg></div></figure>`
        )
        .join("");
      panels = [...$("maps").querySelectorAll("figure")].map((el) => ({
        canvas: el.querySelector("canvas"),
        label: el.querySelector("span"),
        lines: el.querySelector(".lines"),
        cursor: el.querySelector("rect"),
      }));
      frame = 0;
      prepare();
      $("load").hidden = true;
      $("body").hidden = false;
      dialog.dataset.ready = clip.keys.join(",");
      if (!matchMedia("(prefers-reduced-motion: reduce)").matches) play();
    } catch (e) {
      if (request !== controller || !dialog.open) return;
      clear();
      $("load").hidden = $("retry").hidden = false;
      $("load").firstElementChild.textContent = "Could not load and verify these frames. ";
    } finally {
      clearTimeout(timeout);
    }
  }

  function series(raw, index, factor) {
    const values = [],
      fluctuations = [];
    for (let t = 0; t < steps; t++) {
      const start = (index * steps + t) * N;
      const a = Float64Array.from(raw.subarray(start, start + N), (v) => v / factor);
      const d = new Float64Array(N);
      for (let x = 0; x < nx; x++) {
        let sum = 0;
        for (let j = x; j < N; j += nx) sum += a[j];
        for (let j = x; j < N; j += nx) d[j] = a[j] - sum / ny;
      }
      values.push($("view").value === "fluct" ? d : a);
      fluctuations.push(d);
    }
    return { values, fluctuations };
  }
  const dot = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0);
  function prepare() {
    const index = +$("field").value;
    const [, exponent, unit] = fields[index];
    const sup = String(exponent)
      .split("")
      .map((v) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[v])
      .join("");
    $("units").textContent = (exponent ? "×10" + sup + " " : "") + unit;
    const sources = clip.raw.map((a) => series(a, index, 10 ** exponent));
    const [a, b] = sources;
    const values = sources.map((s) => s.values);
    if (b) values.push(b.values.map((z, t) => z.map((v, i) => v - a.values[t][i])));
    const scores = a.fluctuations.map((v, t) => {
      const aa = dot(v, v),
        rms = Math.sqrt(aa / N);
      if (!b) return { rms };
      const w = b.fluctuations[t],
        bb = dot(w, w);
      return {
        rms,
        ratio: aa ? Math.sqrt(bb / aa) : NaN,
        cor: aa && bb ? dot(v, w) / Math.sqrt(aa * bb) : NaN,
      };
    });
    let max = 0;
    for (const maps of values)
      for (const map of maps) for (const v of map) max = Math.max(max, Math.abs(v));
    const knee = 0.56 * Math.sqrt(a.values.reduce((s, v) => s + dot(v, v), 0) / (steps * N)) || 1;
    const level = 1.5 * Math.sqrt(scores.reduce((s, v) => s + v.rms ** 2, 0) / steps);
    current = { values, sources, scores, level, knee, range: Math.asinh(max / knee) || 1 };
    $("low").textContent = "−" + format(max);
    $("high").textContent = "+" + format(max);
    trace();
    seek(frame);
  }
  function trace() {
    const paired = clip.paired;
    const values = current.scores.map((s) => (paired ? s.cor : s.rms));
    const hi = paired ? 1 : Math.max(...values) || 1;
    const y = (v) => 4 + (72 * (hi - v)) / (paired ? 2 : hi);
    let path = "",
      connected = false;
    values.forEach((v, i) => {
      if (Number.isFinite(v)) path += (connected ? "L" : "M") + (i * 820) / 99 + " " + y(v);
      connected = Number.isFinite(v);
    });
    $("stat").textContent = paired
      ? "Fluctuation correlation · −1 to +1"
      : `Fluctuation RMS · 0 to ${format(hi)}`;
    $("trace").setAttribute("aria-label", $("stat").textContent + " over 100 frames");
    $("trace").innerHTML = `<path d="M0 4H820M0 40H820M0 76H820" stroke="#34495d"/>
      <path d="${path}" fill="none" stroke="#6cd7c9" stroke-width="1.7" vector-effect="non-scaling-stroke"/>
      <path id="frameMarker" d="M0 0V80" stroke="#ffbd75" stroke-width="2"/>`;
  }
  function draw() {
    if (!current) return;
    panels.forEach(({ canvas, lines }, i) => {
      raster(canvas, current.values[i][frame]);
      const s = current.sources[i];
      lines.setAttribute(
        "d",
        s && $("lines").checked && current.level ? isolines(s.fluctuations[frame], current.level) : ""
      );
    });
    const s = current.scores[frame];
    $("scores").textContent = clip.paired
      ? `ρ ${format(s.cor)}  ·  RMS ratio ${format(s.ratio)}`
      : `RMS ${format(s.rms)} ${$("units").textContent}`;
    $("marker").setAttribute("transform", `translate(${(820 * frame) / 99} 0)`);
    inspect();
  }
  function inspect() {
    if (!current) return;
    $("probe").textContent = probe
      ? `x ${probe.x} (${signedText(cm(probe.x))} cm) · y ${probe.y}`
      : "↑ Binormal   ·   Radius →   /   dashed: separatrix";
    panels.forEach(({ label, cursor }, i) => {
      label.textContent = probe ? format(current.values[i][frame][probe.y * nx + probe.x]) : "";
      cursor.setAttribute("visibility", probe ? "visible" : "hidden");
      if (probe) {
        cursor.setAttribute("x", probe.x);
        cursor.setAttribute("y", ny - 1 - probe.y);
      }
    });
  }
  $("maps").onpointermove = $("maps").onpointerdown = (e) => {
    const plane = e.target.closest(".framePlane");
    probe = null;
    if (plane) {
      const r = plane.getBoundingClientRect();
      probe = {
        x: clamp(Math.floor(((e.clientX - r.left) * nx) / r.width), 0, nx - 1),
        y: ny - 1 - clamp(Math.floor(((e.clientY - r.top) * ny) / r.height), 0, ny - 1),
      };
    }
    inspect();
  };
  $("maps").onpointerleave = () => {
    probe = null;
    inspect();
  };
  $("field").onchange = $("view").onchange = prepare;
  $("sampling").onchange = $("lines").onchange = draw;
  $("speed").onchange = () => {
    if (timer) play();
  };
  $("play").onclick = () => (timer ? stop() : play());
  $("prev").onclick = () => {
    stop();
    seek(frame - 1);
  };
  $("next").onclick = () => {
    stop();
    seek(frame + 1);
  };
  $("seek").oninput = (e) => {
    stop();
    seek(+e.target.value - 1);
  };
  $("trace").onclick = (e) => {
    const r = $("trace").getBoundingClientRect();
    stop();
    seek(Math.round((99 * (e.clientX - r.left)) / r.width));
  };
  dialog.onkeydown = (e) => {
    if (!current || e.target.matches("select,input,summary")) return;
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.preventDefault();
      stop();
      seek(frame + (e.key === "ArrowRight" ? 1 : -1));
    } else if (e.key === " " && !e.target.matches("button:not(#frameClose)")) {
      e.preventDefault();
      $("play").click();
    }
  };
  dialog.onclose = clear;
  $("close").onclick = () => dialog.close();
  $("retry").onclick = openFrames;
  document.getElementById("openFrames").onclick = openFrames;
  document.getElementById("maps").addEventListener("dblclick", (e) => {
    const tile = e.target.closest("button[data-id]");
    if (!tile) return;
    if (tile.dataset.id !== selected.run) tile.click();
    openFrames();
  });
})();
