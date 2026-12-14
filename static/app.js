// Machine Sound Anomaly Checker – front end.
// Choose a sample / file / live recording -> POST /api/predict -> verdict, confidence-level slider (decision
// updates instantly in the browser), interactive 3D spectrogram and per-window errors.
const $ = (id) => document.getElementById(id);
const S = { blob: null, name: "", truth: null, data: null, level: null, seq: 0 };
const pct = (x, d = 0) => `${(x * 100).toFixed(d)}%`;

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("on", x === t));
  document.querySelectorAll(".pane").forEach((p) => (p.hidden = p.id !== "pane-" + t.dataset.p));
}));

/* ---------------- machine type + ID ---------------- */
const idSel = $("mid");
const radio = () => document.querySelector('input[name="machine"]:checked');
function fillIds() {
  const r = radio(), ids = (r.dataset.ids || "").split(",").filter(Boolean);
  idSel.disabled = r.value === "auto";
  idSel.innerHTML = `<option value="">${r.value === "auto" ? "ID unknown (auto mode)" : "ID unknown – median threshold"}</option>` +
    ids.map((i) => `<option value="${i}">Machine ID ${i}</option>`).join("");
}
document.querySelectorAll('input[name="machine"]').forEach((r) => r.addEventListener("change", () => { fillIds(); analyse(); }));
idSel.addEventListener("change", analyse);
fillIds();

/* ---------------- inputs ---------------- */
function setInput(blob, name, truth = null) {
  Object.assign(S, { blob, name, truth });
  const p = $("player"); p.src = URL.createObjectURL(blob);
  $("fname").textContent = name; $("now").hidden = false;
  analyse();
}
$("file").addEventListener("change", (e) => { const f = e.target.files[0]; if (f) setInput(f, f.name); });
const drop = $("drop");
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("drag"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("drag"); }));
drop.addEventListener("drop", (ev) => { const f = ev.dataTransfer.files[0]; if (f) setInput(f, f.name); });

document.querySelectorAll(".sample").forEach((s) => s.addEventListener("click", async () => {
  document.querySelectorAll(".sample").forEach((x) => x.classList.toggle("on", x === s));
  const r = document.querySelector(`input[name="machine"][value="${s.dataset.machine}"]`);   // true type + ID 00
  if (r) { r.checked = true; fillIds(); idSel.value = "00"; }
  const blob = await (await fetch(s.dataset.src)).blob();
  setInput(blob, s.dataset.file, { label: s.dataset.label, machine: s.dataset.machine });
}));

/* ---------------- live recording (10 s, resampled to 16 kHz mono WAV in the browser) ---------------- */
let rec = null;
$("rec").addEventListener("click", async () => {
  if (rec) { rec.stop(); return; }
  hideError();
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch { showError("Microphone access was refused or is not available in this browser."); return; }
  const ctx = new AudioContext(), an = ctx.createAnalyser(); an.fftSize = 1024;
  ctx.createMediaStreamSource(stream).connect(an);
  const chunks = [], mr = new MediaRecorder(stream); rec = mr;
  mr.ondataavailable = (e) => chunks.push(e.data);
  const t0 = performance.now(), btn = $("rec"); btn.classList.add("on");
  const live = $("live"), freq = new Uint8Array(an.frequencyBinCount);
  (function draw() {
    if (rec !== mr) return;
    const left = Math.max(0, 10 - (performance.now() - t0) / 1000);
    $("rec-title").textContent = `Recording… ${left.toFixed(1)} s left`;
    $("rec-sub").textContent = "Click the button to stop early.";
    an.getByteFrequencyData(freq);
    const [g, w, h] = fitCanvas(live); g.clearRect(0, 0, w, h);
    const n = 96, bw = w / n;
    for (let i = 0; i < n; i++) {
      const v = freq[Math.floor((i / n) ** 1.6 * freq.length * 0.7)] / 255, bh = Math.max(2, v * h);
      g.fillStyle = `hsl(${175 - v * 150},80%,${45 + v * 15}%)`;
      g.fillRect(i * bw + 1, h - bh, bw - 2, bh);
    }
    if (left <= 0) mr.stop(); else requestAnimationFrame(draw);
  })();
  mr.onstop = async () => {
    rec = null; btn.classList.remove("on"); stream.getTracks().forEach((t) => t.stop()); ctx.close();
    $("rec-title").textContent = "Record 10 seconds from your microphone";
    $("rec-sub").textContent = "Recording converted to 16 kHz mono WAV and analysed.";
    try {
      const buf = await new AudioContext().decodeAudioData(await new Blob(chunks).arrayBuffer());
      const off = new OfflineAudioContext(1, Math.ceil(buf.duration * 16000), 16000);
      const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
      const out = await off.startRendering();
      setInput(wavBlob(out.getChannelData(0), 16000), "live_recording.wav");
    } catch { showError("The recording could not be converted. Please try again or upload a .wav file."); }
  };
  mr.start();
});
function wavBlob(x, sr) {
  const b = new ArrayBuffer(44 + x.length * 2), v = new DataView(b), w = (o, s) => [...s].forEach((c, i) => v.setUint8(o + i, c.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + x.length * 2, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, x.length * 2, true);
  x.forEach((s, i) => v.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return new Blob([b], { type: "audio/wav" });
}

/* ---------------- analysis ---------------- */
function showError(m) { const e = $("error"); e.textContent = m; e.hidden = false; }
function hideError() { $("error").hidden = true; }
function view(s) { $("empty").hidden = s !== "empty"; $("loading").hidden = s !== "loading"; $("out").hidden = s !== "out"; }

async function analyse() {
  if (!S.blob) return;
  const my = ++S.seq; hideError(); view("loading");
  const fd = new FormData();
  fd.append("file", S.blob, S.name); fd.append("machine", radio().value); fd.append("machine_id", idSel.value);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const d = await res.json().catch(() => ({ error: "The server returned an unexpected response." }));
    if (my !== S.seq) return;                                   // a newer request is running
    if (!res.ok || d.error) { view("empty"); showError(d.error || `Request failed (${res.status}).`); return; }
    S.data = d; S.level = d.default_level;
    view("out"); renderStatic(); update();
  } catch { if (my === S.seq) { view("empty"); showError("Could not reach the server. Is the app still running?"); } }
}

/* threshold for a confidence level: the tuned (Youden) threshold at its own level, otherwise the matching
   quantile of the normal validation scores of this machine / ID */
function thresholdAt(level) {
  const d = S.data, r = d.reference;
  if (Math.abs(level - d.default_level) < 5e-4) return d.threshold;
  const i = Math.min(r.length - 1, Math.max(0, level * (r.length - 1))), lo = Math.floor(i), f = i - lo;
  return r[lo] + (r[Math.min(r.length - 1, lo + 1)] - r[lo]) * f;
}

function renderStatic() {
  const d = S.data;
  $("vsub").textContent = `${d.machine_label} · ${d.machine_id ? "ID " + d.machine_id : "ID unknown"} · ${S.name}`;
  const det = $("detected");
  if (d.auto_detected) {
    const a = d.auto_detected, rows = Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]);
    det.innerHTML = `<div><b>Detected machine: ${a.label}</b> <span class="hint">${pct(a.probability)} sure (estimate)</span></div>` +
      `<div class="pbars">${rows.map(([m, p]) => `<span>${m}</span><span class="pbar${m === a.machine ? " top" : ""}"><i style="width:${(p * 100).toFixed(1)}%"></i></span><span>${pct(p)}</span>`).join("")}</div>`;
    det.hidden = false;
  } else det.hidden = true;
  $("s-score").textContent = d.score.toFixed(4);
  $("s-time").textContent = `${Math.round(d.elapsed_ms)} ms`;
  const notes = [...(d.notes || [])];
  if (S.truth && S.truth.machine !== d.machine) notes.push(`This sample is a ${S.truth.machine} clip, but it was analysed with the ${d.machine} model.`);
  $("notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
  $("notes").hidden = !notes.length;
  $("level").value = (S.level * 100).toFixed(1);
  spec3d.set(d.logmel);
}

function update() {
  const d = S.data, thr = thresholdAt(S.level), bad = d.score >= thr;
  $("verdict").className = "verdict " + (bad ? "bad" : "ok");
  $("vicon").textContent = bad ? "!" : "✓";
  $("vtext").textContent = bad ? "Possible anomaly" : "Normal";
  const t = $("truth");
  if (S.truth) {
    const right = (S.truth.label === "anomaly") === bad;
    t.className = "v-truth " + (right ? "right" : "wrong");
    t.innerHTML = `<span>Dataset label</span><b>${S.truth.label}</b><em>${right ? "model agrees" : "model disagrees"}</em>`;
    t.hidden = false;
  } else t.hidden = true;
  $("s-thr").textContent = thr.toFixed(4);
  $("s-conf").textContent = pct(bad ? d.anomaly_confidence : 1 - d.anomaly_confidence);
  const tuned = Math.abs(S.level - d.default_level) < 5e-4;
  $("level-val").textContent = `${pct(S.level, 1)}${tuned ? " (tuned)" : ""}`;
  $("level-text").textContent =
    `At ${pct(S.level, 1)}, a recording is flagged when it scores higher than ${pct(S.level, 1)} of the normal validation recordings of this machine. ` +
    `This clip scores higher than ${pct(d.anomaly_confidence, 1)} of them. Expected false-alarm rate on normal sound ≈ ${pct(1 - S.level, 1)}.`;
  drawDist(thr); drawBars(thr);
}
$("level").addEventListener("input", (e) => { S.level = +e.target.value / 100; update(); });
$("reset").addEventListener("click", () => { S.level = S.data.default_level; $("level").value = (S.level * 100).toFixed(1); update(); });

/* ---------------- 2D charts ---------------- */
function fitCanvas(c) {
  const r = window.devicePixelRatio || 1, w = c.clientWidth, h = +c.getAttribute("height");
  c.width = w * r; c.height = h * r; const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
const C = { grid: "rgba(148,163,184,.18)", text: "#94a3b8", ok: "#2dd4bf", bad: "#f87171", ink: "#e2e8f0" };

function drawDist(thr) {
  const d = S.data, ref = d.reference, [g, w, h] = fitCanvas($("dist"));
  const lo = Math.log(Math.min(ref[0], d.score) * 0.9), hi = Math.log(Math.max(ref[ref.length - 1], d.score, thr) * 1.1);
  const X = (v) => 12 + (Math.log(v) - lo) / (hi - lo) * (w - 24), nb = 40, bins = new Array(nb).fill(0);
  ref.forEach((v) => bins[Math.min(nb - 1, Math.floor((Math.log(v) - lo) / (hi - lo) * nb))]++);
  const mx = Math.max(...bins), base = h - 22, bw = (w - 24) / nb;
  g.fillStyle = "rgba(248,113,113,.10)"; g.fillRect(X(thr), 6, w - 12 - X(thr), base - 6);
  bins.forEach((b, i) => { if (!b) return; const bh = b / mx * (base - 16); g.fillStyle = "rgba(45,212,191,.75)"; g.fillRect(12 + i * bw + 1, base - bh, bw - 2, bh); });
  g.strokeStyle = C.grid; g.beginPath(); g.moveTo(12, base + .5); g.lineTo(w - 12, base + .5); g.stroke();
  g.strokeStyle = C.bad; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(X(thr), 6); g.lineTo(X(thr), base); g.stroke(); g.setLineDash([]);
  const sx = X(d.score), bad = d.score >= thr;
  g.fillStyle = bad ? C.bad : C.ok; g.beginPath(); g.moveTo(sx, base); g.lineTo(sx - 6, base + 10); g.lineTo(sx + 6, base + 10); g.fill();
  g.fillRect(sx - 1, 10, 2, base - 10);
  g.font = "11px Inter, Segoe UI, sans-serif"; g.fillStyle = C.text;
  g.fillText("normal validation recordings (histogram)", 14, 16);
  g.fillStyle = C.bad; g.textAlign = "right"; g.fillText("flagged zone →", w - 16, 30); g.textAlign = "left";
  g.fillStyle = C.ink; g.textAlign = sx > w - 80 ? "right" : "left"; g.fillText("this clip", sx + (sx > w - 80 ? -6 : 6), h - 4); g.textAlign = "left";
}

function drawBars(thr) {
  const d = S.data, err = d.window_errors, [g, w, h] = fitCanvas($("bars"));
  const max = Math.max(thr * 1.3, ...err), n = err.length, pad = 10, bw = (w - pad * 2) / n, base = h - 20;
  g.font = "11px Inter, Segoe UI, sans-serif";
  err.forEach((e, i) => {
    const bh = e / max * (base - 10), x = pad + i * bw + 5, bad = e >= thr;
    const gr = g.createLinearGradient(0, base - bh, 0, base);
    gr.addColorStop(0, bad ? "#f87171" : "#5eead4"); gr.addColorStop(1, bad ? "rgba(248,113,113,.25)" : "rgba(45,212,191,.2)");
    g.fillStyle = gr; g.beginPath(); g.roundRect(x, base - bh, bw - 10, bh, 4); g.fill();
    g.fillStyle = C.text; g.fillText(`${(i * d.window_seconds / 2).toFixed(0)}–${(i * d.window_seconds / 2 + d.window_seconds).toFixed(0)}s`, x, h - 5);
  });
  const ty = base - thr / max * (base - 10);
  g.strokeStyle = C.bad; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(pad, ty); g.lineTo(w - pad, ty); g.stroke(); g.setLineDash([]);
  g.fillStyle = C.bad; g.fillText("threshold", w - pad - 56, ty - 5);
}

/* ---------------- interactive 3D spectrogram (canvas, no libraries) ---------------- */
const MAGMA = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
function cmap(t) {
  t = Math.max(0, Math.min(1, t)) * (MAGMA.length - 1);
  const i = Math.min(MAGMA.length - 2, Math.floor(t)), f = t - i, a = MAGMA[i], b = MAGMA[i + 1];
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}
const spec3d = (() => {
  const c = $("spec3d");
  let Z = null, M = 0, T = 0, yaw = -0.65, pitch = 0.55, zoom = 1, drag = null, touched = false, raf = 0;
  function set(S2) {
    const step = Math.max(1, Math.round(S2[0].length / 80));                     // ~80 time columns
    const cols = S2.map((row) => row.filter((_, i) => i % step === 0)
      .map((v, i, a) => (a[Math.max(0, i - 1)] + 2 * v + a[Math.min(a.length - 1, i + 1)]) / 4));   // light smoothing
    const flat = cols.flat().sort((a, b) => a - b), lo = flat[Math.floor(flat.length * .02)], hi = flat[Math.floor(flat.length * .98)];
    Z = cols.map((row) => row.map((v) => Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1)))));
    M = Z.length; T = Z[0].length; touched = false; loop();
  }
  function proj(x, y, z, w, h) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = x * cy - z * sy, z1 = x * sy + z * cy, y1 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
    const f = 3.2 / (3.2 + z2) * zoom * Math.min(w, h * 1.7) * 0.47;
    return [w / 2 + x1 * f, h * 0.6 - y1 * f, z2];
  }
  function draw() {
    const [g, w, h] = fitCanvas(c);
    const bg = g.createLinearGradient(0, 0, 0, h); bg.addColorStop(0, "#0b1324"); bg.addColorStop(1, "#060a14");
    g.fillStyle = bg; g.fillRect(0, 0, w, h);
    if (!Z) return;
    const X = (t) => (t / (T - 1) - .5) * 1.9, Zm = (m) => (m / (M - 1) - .5) * 1.1, Y = (v) => v * .4 - .2;
    // floor grid
    g.strokeStyle = "rgba(148,163,184,.14)"; g.lineWidth = 1;
    for (let k = 0; k <= 10; k++) {
      let a = proj(X(k / 10 * (T - 1)), -.2, Zm(0), w, h), b = proj(X(k / 10 * (T - 1)), -.2, Zm(M - 1), w, h);
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
      a = proj(X(0), -.2, Zm(k / 10 * (M - 1)), w, h); b = proj(X(T - 1), -.2, Zm(k / 10 * (M - 1)), w, h);
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.stroke();
    }
    // surface quads, painter's order
    const P = [];
    for (let m = 0; m < M; m++) { const row = []; for (let t = 0; t < T; t++) row.push(proj(X(t), Y(Z[m][t]), Zm(m), w, h)); P.push(row); }
    const quads = [];
    for (let m = 0; m < M - 1; m++) for (let t = 0; t < T - 1; t++)
      quads.push([P[m][t][2] + P[m + 1][t + 1][2], m, t]);
    quads.sort((a, b) => b[0] - a[0]);
    for (const [, m, t] of quads) {
      const a = P[m][t], b = P[m][t + 1], cc = P[m + 1][t + 1], d = P[m + 1][t];
      g.fillStyle = cmap((Z[m][t] + Z[m][t + 1] + Z[m + 1][t] + Z[m + 1][t + 1]) / 4);
      g.beginPath(); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.lineTo(cc[0], cc[1]); g.lineTo(d[0], d[1]); g.closePath(); g.fill();
    }
    // playhead while the audio plays
    const pl = $("player");
    if (pl && !pl.paused && pl.duration) {
      const t = Math.min(T - 1, pl.currentTime / Math.min(10, pl.duration) * (T - 1));
      const a = proj(X(t), .45, Zm(0), w, h), b = proj(X(t), .45, Zm(M - 1), w, h), a0 = proj(X(t), -.2, Zm(0), w, h), b0 = proj(X(t), -.2, Zm(M - 1), w, h);
      g.fillStyle = "rgba(94,234,212,.18)"; g.strokeStyle = "rgba(94,234,212,.9)";
      g.beginPath(); g.moveTo(a0[0], a0[1]); g.lineTo(a[0], a[1]); g.lineTo(b[0], b[1]); g.lineTo(b0[0], b0[1]); g.closePath(); g.fill(); g.stroke();
    }
    // axis labels
    g.font = "11px Inter, Segoe UI, sans-serif"; g.fillStyle = C.text;
    let p = proj(X(T - 1) + .08, -.2, Zm(0), w, h); g.fillText("time (10 s) →", p[0] - 30, p[1] + 16);
    p = proj(X(0) - .05, -.2, Zm(M - 1), w, h); g.fillText("mel band (high) →", p[0] - 100, p[1]);
    g.fillText("height & colour = dB", 12, h - 10);
  }
  function loop() {
    cancelAnimationFrame(raf);
    const tick = () => {
      if (!touched) yaw += 0.003;
      if (!$("out").hidden) draw();
      raf = requestAnimationFrame(tick);
    };
    tick();
  }
  c.addEventListener("pointerdown", (e) => { drag = [e.clientX, e.clientY, yaw, pitch]; touched = true; c.setPointerCapture(e.pointerId); });
  c.addEventListener("pointermove", (e) => {
    if (!drag) return;
    yaw = drag[2] + (e.clientX - drag[0]) * 0.008;
    pitch = Math.max(0.05, Math.min(1.35, drag[3] + (e.clientY - drag[1]) * 0.006));
  });
  c.addEventListener("pointerup", () => (drag = null));
  c.addEventListener("wheel", (e) => { e.preventDefault(); touched = true; zoom = Math.max(.6, Math.min(2.2, zoom * (e.deltaY > 0 ? .92 : 1.08))); }, { passive: false });
  c.addEventListener("dblclick", () => { touched = false; zoom = 1; pitch = .55; });
  return { set };
})();

window.addEventListener("resize", () => { if (S.data && !$("out").hidden) update(); });
fetch("/api/health").then((r) => r.json()).then((h) => {
  $("health").innerHTML = `<span class="dot on"></span>${h.configuration} · ${h.machines.length} models ready`;
}).catch(() => { $("health").innerHTML = '<span class="dot"></span>server not reachable'; });
