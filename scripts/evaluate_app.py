"""Collect the Milestone 3 testing evidence into reports/testing_evidence.md (and .json).

  1. parity check   - notebook vs app on the same 3 validation clips
  2. unseen inputs  - tests/unseen/*.wav (not from the dataset)
  3. invalid inputs - wrong type, empty, corrupted, too short
  4. CPU time       - median of 10 predictions on this machine

Run:  python scripts/evaluate_app.py
"""
import io
import json
import platform
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from inference import AnomalyDetector, InputError  # noqa: E402

det = AnomalyDetector()
if not list((ROOT / "tests" / "unseen").glob("*.wav")):
    import subprocess; subprocess.run([sys.executable, str(ROOT / "scripts" / "make_unseen_inputs.py")], check=True)
rep = {"parity": [], "unseen": [], "invalid": [], "timing": {}}
md = ["# Milestone 3 - testing evidence", "",
      f"Model `{det.cfg['selected_configuration']}`, clip score `{det.cfg['score_aggregation']}`, "
      f"torch {torch.__version__}, Python {platform.python_version()}, {platform.processor() or platform.machine()}", ""]

# 1 ---- parity
md += ["## 1. Parity check (notebook vs application)", "",
       "| File | True label | Notebook score | App score | Notebook conf. | App conf. | Decision (nb / app) | Match (3 dp) |",
       "|---|---|---|---|---|---|---|---|"]
for c in json.loads((ROOT / "deployment" / "parity" / "parity_expected.json").read_text()):
    r = det.predict((ROOT / "deployment" / "parity" / c["file"]).read_bytes(), c["file"], c["machine"], c["machine_id"])
    ok = round(r["score"], 3) == round(c["score"], 3) and r["decision"] == c["decision"]
    rep["parity"].append(dict(file=c["file"], notebook=c, app={k: r[k] for k in ("score", "threshold", "anomaly_confidence", "decision")}, match=ok))
    md.append(f"| {c['file']} | {c['true_label']} | {c['score']:.4f} | {r['score']:.4f} | {c['anomaly_confidence']:.3f} | "
              f"{r['anomaly_confidence']:.3f} | {c['decision']} / {r['decision']} | {'yes' if ok else 'NO'} |")

# 2 ---- unseen
md += ["", "## 2. Unseen inputs (not from the dataset, scored with the fan model, ID unknown)", "",
       "| File | Score | Threshold | Score / threshold | Decision | Confidence |", "|---|---|---|---|---|---|"]
for p in sorted((ROOT / "tests" / "unseen").glob("*.wav")):
    r = det.predict(p.read_bytes(), p.name, "fan")
    rep["unseen"].append(dict(file=p.name, **{k: r[k] for k in ("score", "threshold", "ratio", "decision", "decision_confidence")}))
    md.append(f"| {p.name} | {r['score']:.4f} | {r['threshold']:.4f} | {r['ratio']:.1f}x | {r['decision']} | {r['decision_confidence']:.0%} |")

# 3 ---- invalid
def wav(x, sr=16000):
    b = io.BytesIO(); sf.write(b, np.asarray(x, np.float32), sr, format="WAV"); return b.getvalue()
cases = [("notes.txt", b"not audio", "Wrong file type"), ("empty.wav", b"", "Empty file"),
         ("broken.wav", b"RIFF0000WAVEjunk", "Corrupted WAV"), ("short.wav", wav(np.zeros(4800)), "0.3 s of audio")]
md += ["", "## 3. Invalid inputs (handled with a message, no crash)", "", "| Input | Case | Message shown to the user |", "|---|---|---|"]
for name, data, what in cases:
    try:
        det.predict(data, name, "fan"); msg = "(accepted)"
    except InputError as e:
        msg = str(e)
    rep["invalid"].append(dict(file=name, case=what, message=msg))
    md.append(f"| {name} | {what} | {msg} |")

# 4 ---- timing
data = (ROOT / "deployment" / "parity" / rep["parity"][0]["file"]).read_bytes()
det.predict(data, "w.wav", "fan")
times = [det.predict(data, "t.wav", "fan")["elapsed_ms"] for _ in range(10)]
rep["timing"] = dict(median_ms=float(np.median(times)), min_ms=float(np.min(times)), max_ms=float(np.max(times)), threads=torch.get_num_threads())
md += ["", "## 4. Time for one prediction on the CPU", "",
       f"Median **{np.median(times):.0f} ms** (min {np.min(times):.0f}, max {np.max(times):.0f}) over 10 runs, "
       f"{torch.get_num_threads()} CPU threads - includes reading the WAV, log-mel, 8 windows through the CAE and the decision."]

(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "testing_evidence.md").write_text("\n".join(md) + "\n")
(ROOT / "reports" / "testing_evidence.json").write_text(json.dumps(rep, indent=2))
print("\n".join(md))
