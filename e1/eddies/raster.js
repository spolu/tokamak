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
