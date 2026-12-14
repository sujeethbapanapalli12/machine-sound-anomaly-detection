"""Download the 4 example clips shown on the web page (one per machine type).

Only a few WAV files are read out of the DCASE 2020 Task 2 development zips on Zenodo (HTTP range
requests via `remotezip`), so nothing large is downloaded. All clips come from the VALIDATION part of
the Milestone 2 split (machine ID 00); the held-out test half is never used. For each machine the
FIRST validation clip of the planned kind that the model classifies correctly is shown, so the page
demonstrates both outcomes; this is stated on the page (the model is wrong on many other clips).

    pip install remotezip
    python scripts/fetch_samples.py          # writes static/samples/*.wav and samples.json
"""
import json
import re
import sys
from pathlib import Path

from remotezip import RemoteZip

URL = "https://zenodo.org/records/3678171/files/dev_data_{m}.zip?download=1"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "static" / "samples"
sys.path.insert(0, str(ROOT))
from inference import AnomalyDetector  # noqa: E402
LABELS = {"fan": "Fan", "pump": "Pump", "slider": "Slide rail", "valve": "Valve"}
# which kind of clip to show for each machine: 2 normal + 2 anomalous
PLAN = [("fan", "normal"), ("pump", "anomaly"), ("slider", "anomaly"), ("valve", "normal")]


def candidates(names, kind):
    """Validation clips of ID 00. Normal: the last 10% of the train folder (val_normal), newest first.
    Anomaly: anomalous files in the first half of the official test folder (the validation half)."""
    wav = sorted(n for n in names if n.endswith(".wav") and "id_00_" in n)
    if kind == "normal":
        train = [n for n in wav if re.search(r"/train/normal_", n)]
        return train[::-1][: max(1, len(train) // 10)]
    test = [n for n in wav if "/test/" in n]
    return [n for n in test[: len(test) // 2] if "/test/anomaly_" in n]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    detector, samples = AnomalyDetector(), []
    for machine, kind in PLAN:
        with RemoteZip(URL.format(m=machine)) as z:
            for tried, name in enumerate(candidates(z.namelist(), kind)[:40], 1):
                data = z.read(name)
                r = detector.predict(data, name, machine, "00")
                if (r["decision"] != "NORMAL") == (kind == "anomaly"):
                    break
        file = f"{machine}_{kind}.wav"
        (OUT / file).write_bytes(data)
        samples.append(dict(file=file, machine=machine, title=LABELS[machine], label=kind,
                            machine_id="00", source=name, tried=tried, score=round(r["score"], 4)))
        print(f"{file:22s} <- {name}  (clip {tried} tried, score {r['score']:.4f}, {r['decision']})")
    (OUT / "samples.json").write_text(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
