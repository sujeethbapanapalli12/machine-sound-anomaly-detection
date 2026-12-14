// Front end: choose file -> POST /api/predict -> show verdict, score, confidence and two small charts.
const $ = (id) => document.getElementById(id);
const form = $("form"), fileIn = $("file"), drop = $("drop"), btn = $("go"), idSel = $("machine_id");

function currentMachine() { return form.querySelector('input[name="machine"]:checked'); }

function fillIds() {
  const ids = (currentMachine().dataset.ids || "").split(",").filter(Boolean);
  idSel.disabled = currentMachine().value === "auto";
  idSel.innerHTML = '<option value="">Unknown – use the median threshold of this machine type</option>' +
    ids.map((i) => `<option value="${i}">ID ${i}</option>`).join("");
}
form.querySelectorAll('input[name="machine"]').forEach((r) => r.addEventListener("change", fillIds));
fillIds();

function setFile(f) {
  $("fname").textContent = f ? `${f.name} · ${(f.size / 1024).toFixed(0)} KB` : "";
  btn.disabled = !f;
  const p = $("player");
  if (f) { p.src = URL.createObjectURL(f); p.hidden = false; } else { p.hidden = true; }
  hideError();
}
fileIn.addEventListener("change", () => setFile(fileIn.files[0]));
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("drag"); }));
drop.addEventListener("drop", (ev) => {
  if (ev.dataTransfer.files.length) { fileIn.files = ev.dataTransfer.files; setFile(fileIn.files[0]); }
});

function showError(msg) { const e = $("error"); e.textContent = "⚠ " + msg; e.hidden = false; }
function hideError() { $("error").hidden = true; }
function view(state) { $("empty").hidden = state !== "empty"; $("loading").hidden = state !== "loading"; $("out").hidden = state !== "out"; }

form.addEventListener("submit", async (ev) => {
  ev.preventDefault();
  hideError();
  if (!fileIn.files[0]) { showError("Please choose a .wav file first."); return; }
  const fd = new FormData();
  fd.append("file", fileIn.files[0]);
  fd.append("machine", currentMachine().value);
  fd.append("machine_id", idSel.value);
  btn.disabled = true; view("loading");
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({ error: "The server returned an unexpected response." }));
    if (!res.ok || data.error) { view("empty"); showError(data.error || `Request failed (${res.status}).`); return; }
    view("out"); render(data);
  } catch (e) {
    view("empty"); showError("Could not reach the server. Is the app still running?");
  } finally { btn.disabled = !fileIn.files[0]; }
});

const pct = (x) => `${Math.round(x * 100)}%`;

function render(d) {
  const bad = d.decision !== "NORMAL";
  $("verdict").className = "verdict " + (bad ? "bad" : "ok");
  $("vicon").textContent = bad ? "⚠️" : "✅";
  $("vtext").textContent = bad ? "Possible anomaly" : "Normal";
  $("vsub").textContent = `${d.machine_label}${d.machine_id ? " · ID " + d.machine_id : " · ID unknown"} · ${d.filename}`;
  const det = $("detected");
  if (d.auto_detected) {
    const a = d.auto_detected, entries = Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]);
    det.innerHTML = `<strong>Detected machine type: ${a.label}</strong> (${pct(a.probability)} sure, estimate) – the anomaly check below uses the ${a.label.toLowerCase()} model.` +
      `<div class="bars">${entries.map(([m, p]) => `<span>${m}</span><span class="bar ${m === a.machine ? "top" : ""}"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span>${pct(p)}</span>`).join("")}</div>`;
    det.hidden = false;
  } else { det.hidden = true; }
  $("s-score").textContent = d.score.toFixed(4);
  $("s-thr").textContent = d.threshold.toFixed(4);
  $("s-conf").textContent = pct(d.decision_confidence);
  $("s-time").textContent = `${Math.round(d.elapsed_ms)} ms`;

  // meter: log scale around the threshold (threshold in the middle)
  const pos = Math.max(0, Math.min(1, 0.5 + Math.log(d.ratio) / (2 * Math.log(4))));
  $("meter-fill").style.left = `calc(${(pos * 100).toFixed(1)}% - 2px)`;

  const share = pct(d.anomaly_confidence);
  $("conf-text").textContent = bad
    ? `The score is ${d.ratio.toFixed(2)}× the threshold and higher than ${share} of normal validation recordings of this machine. Confidence = how unusual it is compared with normal recordings.`
    : `The score is below the threshold; ${share} of normal validation recordings of this machine scored lower, so it sits within the normal range. Confidence = share of normal recordings that scored higher.`;

  drawBars(d.window_errors, d.threshold, d.window_seconds);
  drawSpec(d.logmel);
  const notes = [...(d.notes || []), `Mean validation AUC of the ${d.machine_label.toLowerCase()} model: ${d.val_AUC.toFixed(3)}.`];
  $("notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
}

function fitCanvas(c) {
  const r = window.devicePixelRatio || 1, w = c.clientWidth, h = c.getAttribute("height");
  c.width = w * r; c.height = h * r; const g = c.getContext("2d"); g.scale(r, r); return [g, w, +h];
}

function drawBars(err, thr, winSec) {
  const [g, w, h] = fitCanvas($("bars"));
  const pad = 26, n = err.length, max = Math.max(thr * 1.25, ...err);
  const bw = (w - pad * 2) / n;
  g.clearRect(0, 0, w, h);
  g.font = "11px Segoe UI, sans-serif";
  err.forEach((e, i) => {
    const bh = (e / max) * (h - 44), x = pad + i * bw + 4, y = h - 22 - bh;
    g.fillStyle = e >= thr ? "#dc2626" : "#14b8a6";
    g.fillRect(x, y, bw - 8, bh);
    g.fillStyle = "#66728a";
    g.fillText(`${(i * winSec / 2).toFixed(0)}s`, x, h - 6);
  });
  const ty = h - 22 - (thr / max) * (h - 44);
  g.strokeStyle = "#b91c1c"; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(pad, ty); g.lineTo(w - pad, ty); g.stroke(); g.setLineDash([]);
  g.fillStyle = "#b91c1c"; g.fillText("threshold", w - pad - 52, ty - 4);
}

// magma-like colour map
const STOPS = [[0, 0, 4], [59, 15, 112], [140, 41, 129], [222, 73, 104], [254, 159, 109], [252, 253, 191]];
function cmap(t) {
  t = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(t)), f = t - i, a = STOPS[i], b = STOPS[i + 1];
  return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f));
}
function drawSpec(S) {
  const c = $("spec"), [g, w, h] = fitCanvas(c);
  const M = S.length, T = S[0].length;
  const flat = S.flat().sort((x, y) => x - y);                 // colour range adapts to each clip (2nd-98th percentile)
  const lo = flat[Math.floor(flat.length * 0.02)], hi = flat[Math.floor(flat.length * 0.98)] || lo + 1;
  const img = g.createImageData(T, M);
  for (let m = 0; m < M; m++) for (let t = 0; t < T; t++) {
    const [r, gg, b] = cmap((S[m][t] - lo) / (hi - lo)), p = ((M - 1 - m) * T + t) * 4;
    img.data[p] = r; img.data[p + 1] = gg; img.data[p + 2] = b; img.data[p + 3] = 255;
  }
  const off = document.createElement("canvas"); off.width = T; off.height = M; off.getContext("2d").putImageData(img, 0, 0);
  g.imageSmoothingEnabled = true; g.drawImage(off, 0, 0, w, h);
}

fetch("/api/health").then((r) => r.json()).then((h) => { $("health").textContent = `model ${h.configuration} · ${h.machines.length} machine types loaded`; }).catch(() => {});
