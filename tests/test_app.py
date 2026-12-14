"""Milestone 3 testing evidence (run:  python -m pytest -v).

  parity    : 3 validation clips give the same score / confidence as the notebook (3 decimals)
  unseen    : 3 recordings that are not from the dataset are scored without error
  invalid   : wrong file type, empty file, missing file, unknown machine, too-short audio -> message, not a crash
  timing    : one prediction on the CPU is reported in milliseconds
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                        # noqa: E402

from app import app                                  # noqa: E402

PARITY = ROOT / "deployment" / "parity"
UNSEEN = ROOT / "tests" / "unseen"
if not list(UNSEEN.glob("*.wav")):                   # create the 3 unseen recordings on first run
    import subprocess; subprocess.run([sys.executable, str(ROOT / "scripts" / "make_unseen_inputs.py")], check=True)


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


def post(client, data: bytes, filename: str, machine="fan", machine_id=""):
    return client.post("/api/predict", data={"file": (io.BytesIO(data), filename), "machine": machine, "machine_id": machine_id},
                       content_type="multipart/form-data")


def wav_bytes(x, sr=16000):
    buf = io.BytesIO(); sf.write(buf, np.asarray(x, dtype=np.float32), sr, format="WAV"); return buf.getvalue()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json["status"] == "ok" and len(r.json["machines"]) == 4


# ------------------------------------------------------------------ parity with the notebook
@pytest.mark.parametrize("case", json.loads((PARITY / "parity_expected.json").read_text()), ids=lambda c: c["file"])
def test_parity_with_notebook(client, case):
    r = post(client, (PARITY / case["file"]).read_bytes(), case["file"], case["machine"], case["machine_id"])
    assert r.status_code == 200, r.json
    got = r.json
    assert round(got["score"], 3) == round(case["score"], 3)
    assert round(got["threshold"], 3) == round(case["threshold"], 3)
    assert round(got["anomaly_confidence"], 2) == round(case["anomaly_confidence"], 2)
    assert got["decision"] == case["decision"]


# ------------------------------------------------------------------ unseen inputs (not from the dataset)
@pytest.mark.parametrize("name", sorted(p.name for p in UNSEEN.glob("*.wav")))
def test_unseen_inputs(client, name):
    r = post(client, (UNSEEN / name).read_bytes(), name, "fan")
    assert r.status_code == 200, r.json
    assert r.json["decision"] in {"NORMAL", "POSSIBLE ANOMALY"} and r.json["score"] > 0


def test_resampled_input(client):
    """A 44.1 kHz recording is resampled instead of rejected."""
    t = np.arange(44100 * 10) / 44100
    r = post(client, wav_bytes(0.1 * np.sin(2 * np.pi * 300 * t), 44100), "cd_quality.wav", "pump")
    assert r.status_code == 200 and any("Resampled" in n for n in r.json["notes"])


# ------------------------------------------------------------------ invalid inputs -> message, no crash
@pytest.mark.parametrize("data,filename,machine,expect", [
    (b"hello, this is not audio", "notes.txt", "fan", "not supported"),
    (b"", "empty.wav", "fan", "empty"),
    (b"RIFF0000WAVEjunkjunkjunk", "broken.wav", "fan", "could not be read"),
    (None, "short.wav", "fan", "only"),
    (None, "ok.wav", "toaster", "Unknown machine type"),
])
def test_invalid_inputs(client, data, filename, machine, expect):
    if data is None:                                   # 0.3 s of audio, or a normal clip for the bad machine
        data = wav_bytes(np.zeros(4800 if filename == "short.wav" else 16000 * 10))
    r = post(client, data, filename, machine)
    assert r.status_code == 400
    assert expect.lower() in r.json["error"].lower()


def test_auto_detect(client):
    """Auto-detect picks the machine type with the MLP classifier, then runs that machine's CAE."""
    r = post(client, (PARITY / "fan_id00_normal_val.wav").read_bytes(), "fan_id00_normal_val.wav", "auto")
    assert r.status_code == 200, r.json
    a = r.json["auto_detected"]
    assert a["machine"] == "fan" and r.json["machine"] == "fan" and abs(sum(a["probabilities"].values()) - 1) < 1e-6


def test_confidence_level_data(client):
    """The page's confidence-level slider needs the sorted normal scores and the level of the tuned threshold."""
    r = post(client, (PARITY / "fan_id00_normal_val.wav").read_bytes(), "a.wav", "fan", "00").json
    ref = r["reference"]
    assert ref == sorted(ref) and 0 < r["default_level"] < 1
    assert abs(sum(v < r["threshold"] for v in ref) / len(ref) - r["default_level"]) < 1e-9


def test_missing_file(client):
    r = client.post("/api/predict", data={"machine": "fan"}, content_type="multipart/form-data")
    assert r.status_code == 400 and "no file" in r.json["error"].lower()


def test_page_loads(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Machine Sound Anomaly Checker" in r.data and b"does not diagnose" in r.data


# ------------------------------------------------------------------ timing on CPU
def test_prediction_time_cpu(client):
    data = (PARITY / json.loads((PARITY / "parity_expected.json").read_text())[0]["file"]).read_bytes()
    post(client, data, "warmup.wav")
    times = [post(client, data, "t.wav").json["elapsed_ms"] for _ in range(5)]
    print(f"\nCPU prediction time: median {np.median(times):.1f} ms over 5 runs")
    assert np.median(times) < 5000
