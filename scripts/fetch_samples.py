"""Download the 4 example clips shown on the web page (one per machine type).

Only the 4 WAV files are read out of the DCASE 2020 Task 2 development zips on Zenodo (HTTP range
requests via `remotezip`), so nothing large is downloaded. All 4 clips come from the VALIDATION part
of the Milestone 2 split (machine ID 00); the held-out test half is never used.

    pip install remotezip
    python scripts/fetch_samples.py          # writes static/samples/*.wav and samples.json
"""
import json
import re
from pathlib import Path

from remotezip import RemoteZip

URL = "https://zenodo.org/records/3678171/files/dev_data_{m}.zip?download=1"
OUT = Path(__file__).resolve().parents[1] / "static" / "samples"
LABELS = {"fan": "Fan", "pump": "Pump", "slider": "Slide rail", "valve": "Valve"}
# which kind of clip to show for each machine: 2 normal + 2 anomalous
PLAN = [("fan", "normal"), ("pump", "anomaly"), ("slider", "anomaly"), ("valve", "normal")]


def pick(names, machine, kind):
    """Validation clip of ID 00. Normal: last file of the train folder (the 10% kept back as val_normal).
    Anomaly: first anomalous file in the first half of the official test folder (the validation half)."""
    wav = sorted(n for n in names if n.endswith(".wav") and "id_00_" in n)
    if kind == "normal":
        return [n for n in wav if re.search(r"/train/normal_", n)][-1]
    test = [n for n in wav if "/test/" in n]
    return [n for n in test[: len(test) // 2] if "/test/anomaly_" in n][0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    samples = []
    for machine, kind in PLAN:
        with RemoteZip(URL.format(m=machine)) as z:
            name = pick(z.namelist(), machine, kind)
            data = z.read(name)
        file = f"{machine}_{kind}.wav"
        (OUT / file).write_bytes(data)
        samples.append(dict(file=file, machine=machine, title=LABELS[machine], label=kind,
                            machine_id="00", source=name))
        print(f"{file:22s} <- {name} ({len(data) / 1024:.0f} KB)")
    (OUT / "samples.json").write_text(json.dumps(samples, indent=2))


if __name__ == "__main__":
    main()
