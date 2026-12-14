// Machine Sound Anomaly Checker – front end.
// Choose a sample / file / live recording -> POST /api/predict -> verdict, key numbers and a confidence-level
// slider (the decision updates instantly in the browser); live signal monitor; light / dark theme.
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
      g.fillStyle = css("--brand"); g.globalAlpha = .35 + v * .65;
      g.fillRect(i * bw + 1, h - bh, bw - 2, bh);
    }
    g.globalAlpha = 1;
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
  const my = ++S.seq; hideError();
  const showing = !$("out").hidden;                       // keep the current result on screen: no blinking
  if (showing) $("out").classList.add("busy"); else view("loading");
  const fd = new FormData();
  fd.append("file", S.blob, S.name); fd.append("machine", radio().value); fd.append("machine_id", idSel.value);
  try {
    const res = await fetch("/api/predict", { method: "POST", body: fd });
    const d = await res.json().catch(() => ({ error: "The server returned an unexpected response." }));
    if (my !== S.seq) return;                                   // a newer request is running
    $("out").classList.remove("busy");
    if (!res.ok || d.error) { view("empty"); showError(d.error || `Request failed (${res.status}).`); return; }
    S.data = d; S.level = d.default_level;
    renderStatic(); update(); if (!showing) view("out");
  } catch { if (my === S.seq) { $("out").classList.remove("busy"); view("empty"); showError("Could not reach the server. Is the app still running?"); } }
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
  $("vimg").src = `/static/img/${d.machine}.svg`; $("vimg").alt = d.machine_label;
  $("vsub").textContent = `${d.machine_label} · ${d.machine_id ? "ID " + d.machine_id : "ID unknown"} · ${S.name}`;
  const det = $("detected");
  if (d.auto_detected) {
    const a = d.auto_detected, rows = Object.entries(a.probabilities).sort((x, y) => y[1] - x[1]);
    const second = rows[1];
    det.innerHTML = `Detected machine: <b>${a.label}</b> · ${pct(a.probability)} sure <span class="hint">(estimate; next: ${second[0]} ${pct(second[1])})</span>`;
    det.hidden = false;
  } else det.hidden = true;
  $("s-score").textContent = d.score.toFixed(4);
  $("s-time").textContent = `${Math.round(d.elapsed_ms)} ms`;
  const notes = [...(d.notes || [])];
  if (S.truth && S.truth.machine !== d.machine) notes.push(`This sample is a ${S.truth.machine} clip, but it was analysed with the ${d.machine} model.`);
  $("notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
  $("notes").hidden = !notes.length;
  $("level").value = (S.level * 100).toFixed(1);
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
  // meter: threshold in the middle, log scale (x4 either side)
  const pos = Math.max(0, Math.min(1, 0.5 + Math.log(d.score / thr) / (2 * Math.log(4))));
  $("mdot").style.left = `${(pos * 100).toFixed(1)}%`; $("mdot").className = "meter-dot " + (bad ? "bad" : "ok");
}
$("level").addEventListener("input", (e) => { S.level = +e.target.value / 100; update(); });
$("reset").addEventListener("click", () => { S.level = S.data.default_level; $("level").value = (S.level * 100).toFixed(1); update(); });

/* ---------------- canvas helper ---------------- */
function fitCanvas(c) {
  const r = window.devicePixelRatio || 1, w = c.clientWidth, h = +c.getAttribute("height");
  c.width = w * r; c.height = h * r; const g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0); return [g, w, h];
}
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

/* ---------------- live signal monitor (smooth waveform while the clip plays) ---------------- */
const scope = (() => {
  const c = $("scope"), pl = $("player"), tag = $("live-tag");
  let ctx = null, an = null, buf = null, smooth = null, g = null, w = 0, h = 0, col = {}, raf = 0, live = false;
  function size() {                                   // only on start / resize, never per frame (that caused the flicker)
    const r = window.devicePixelRatio || 1; w = c.clientWidth; h = +c.getAttribute("height");
    c.width = Math.round(w * r); c.height = Math.round(h * r); g = c.getContext("2d"); g.setTransform(r, 0, 0, r, 0, 0);
  }
  function colours() { col = { line: css("--line"), brand: css("--brand") }; }
  function setLive(v) { if (v === live) return; live = v; tag.textContent = v ? "● LIVE" : "idle"; tag.classList.toggle("on", v); }
  function frame() {
    g.clearRect(0, 0, w, h);
    g.strokeStyle = col.line; g.lineWidth = 1; g.beginPath(); g.moveTo(0, h / 2); g.lineTo(w, h / 2); g.stroke();
    if (an) {
      an.getFloatTimeDomainData(buf);
      const n = 256, step = buf.length / n;
      g.strokeStyle = col.brand; g.lineWidth = 2; g.lineJoin = "round"; g.beginPath();
      for (let i = 0; i < n; i++) {
        const v = buf[Math.floor(i * step)];
        smooth[i] = smooth[i] * 0.6 + v * 0.4;          // light temporal smoothing: steady, no jitter
        const x = i / (n - 1) * w, y = h / 2 - Math.max(-1, Math.min(1, smooth[i] * 4)) * (h / 2 - 3);
        i ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.stroke();
    }
    raf = pl.paused ? 0 : requestAnimationFrame(frame);
  }
  function start() {
    setLive(true);
    if (!ctx) {
      ctx = new AudioContext(); an = ctx.createAnalyser(); an.fftSize = 2048; an.smoothingTimeConstant = 0.8;
      buf = new Float32Array(an.fftSize); smooth = new Float32Array(256);
      const src = ctx.createMediaElementSource(pl); src.connect(an); an.connect(ctx.destination);
    } else ctx.resume();
    if (!raf) raf = requestAnimationFrame(frame);
  }
  function stop() { setLive(false); if (smooth) smooth.fill(0); requestAnimationFrame(frame); }
  pl.addEventListener("play", start); pl.addEventListener("pause", stop); pl.addEventListener("ended", stop);
  new ResizeObserver(() => { size(); colours(); frame(); }).observe(c);
  return { refresh() { colours(); if (g && pl.paused) frame(); } };
})();

/* ---------------- light / dark theme ---------------- */
function setTheme(t) { document.documentElement.dataset.theme = t; try { localStorage.setItem("theme", t); } catch {} $("theme").textContent = t === "dark" ? "☀" : "☾"; scope.refresh(); }
setTheme(document.documentElement.dataset.theme || "light");
$("theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

fetch("/api/health").then((r) => r.json()).then((h) => {
  $("health").innerHTML = `<span class="dot on"></span>${h.configuration} · ${h.machines.length} models ready`;
}).catch(() => { $("health").innerHTML = '<span class="dot"></span>server not reachable'; });
