# Machine Sound Anomaly Checker

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/sujeethbapanapalli12/machine-sound-anomaly-detection?quickstart=1)

**Deep Learning Applications (CMP020L016) · Milestone 3 – the application and its testing**
Bapanapalli Sujeeth Kumar · A00091159

A Flask web app that listens to a 10-second recording of a **fan, pump, slide rail or valve** and says whether it sounds
**NORMAL** or like a **POSSIBLE ANOMALY**. The model is the convolutional autoencoder (CAE) from Milestone 2, trained only on
normal MIMII machine sounds (DCASE 2020 Task 2 packaging); a sound it cannot rebuild well is unlike the normal machine.

> **What it is for:** an early-warning aid that flags unusual machine sound so a person can inspect the machine.
> It does **not** diagnose which part failed, it is not a safety system, and with a mean validation AUC of about 0.70 it
> misses some faults and raises some false alarms.

---

## How to run it

### Option A – GitHub Codespaces (nothing to install)
1. Click the **Open in GitHub Codespaces** button at the top of this page (or **Code → Codespaces → Create codespace on main**).
2. Wait for the container to finish (`pip install -r requirements.txt` runs automatically).
3. In the terminal:
   ```bash
   python app.py
   ```
4. Codespaces opens the forwarded port **5000** in the browser (or use the **Ports** tab → open port 5000).

### Option B – your own computer (Python 3.10–3.12)
```bash
git clone https://github.com/sujeethbapanapalli12/machine-sound-anomaly-detection.git
cd machine-sound-anomaly-detection
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open **http://localhost:5000**, choose a `.wav` file, keep **Auto-detect** (or pick the machine type and ID if you know them) and click **Analyse recording**.

**Auto-detect** – a small MLP (64 hidden units) trained in Colab on the MIMII *train* split predicts the machine type from the clip's log-mel statistics (90.3% correct on 3,758 validation clips; `colab/train_machine_classifier.py`, `deployment/machine_classifier.json`). The anomaly check then uses that machine's CAE. Choosing the machine yourself is more reliable when you know it.

**The page:** three ways to give it sound – 4 built-in **dataset samples** (fan, pump, slide rail, valve; true label shown),
**upload** a `.wav`, or **record live** from the microphone (10 s, converted to 16 kHz mono in the browser). The analysis runs
immediately. A **confidence-level slider** moves the decision threshold along the normal validation scores of that machine
(the default is the tuned threshold from Milestone 2) and the verdict updates instantly. A live signal monitor
shows the waveform while a clip plays, and the page has a light and a dark theme (button in the top-right corner).
The sample clips are fetched once with `python scripts/fetch_samples.py` (reads only those 4 files from the Zenodo zips).

### Run the tests and regenerate the testing evidence
```bash
python -m pytest -v                    # parity, unseen inputs, invalid inputs, CPU timing (18 tests)
python scripts/evaluate_app.py         # writes reports/testing_evidence.md / .json
```

---

## Repository layout

| Path | What lives there |
|---|---|
| `notebooks/` | `Milestone2_Machine_Fault_Detection.ipynb` (data, split, baseline, CAE training, fine-tuning, validation results) and `Milestone3_Application_and_Testing.ipynb` (export, design, parity, unseen and invalid inputs, CPU time) |
| `app.py` | **Flask routes**: `GET /` (page), `POST /api/predict` (upload → JSON), `GET /api/health` |
| `inference.py` | **Inference module**: input checks, WAV → log-mel → scaler → CAE → score → threshold → confidence |
| `model.py` | The `ConvAE` class, identical to the Milestone 2 notebook |
| `deployment/` | **Exported from Colab** (`deployment.zip`): `config.json`, `labels.json`, `models/<machine>.pt` (weights), `models/<machine>_stats.json` (train-split scaler, per-ID thresholds, normal validation scores) |
| `templates/`, `static/` | The web page (HTML, CSS, JavaScript – no external libraries) |
| `deployment/parity/` | 3 validation clips + the scores the **notebook** gave them (`parity_expected.json`) |
| `tests/` | `test_app.py`; `tests/unseen/` holds 3 recordings that are not from the dataset (created by `scripts/make_unseen_inputs.py` on the first test run) |
| `scripts/` | `make_unseen_inputs.py`, `evaluate_app.py` (testing evidence) |
| `colab/export_artifacts.py` | The code run at the end of the Milestone 2 notebook that writes `deployment/` (models, config, parity clips) |
| `.devcontainer/` | Codespaces configuration (Python 3.11, installs requirements, forwards port 5000) |

## Design

```
Browser (templates/index.html + static/app.js)
   │  POST /api/predict  (multipart: file, machine, machine_id)
   ▼
Flask route  (app.py)           – size limit 20 MB, turns errors into JSON messages
   ▼
Inference module (inference.py) – checks the file, resamples to 16 kHz, 10 s, log-mel (64 bands),
   │                                train-split scaler, 8 windows of 64×64, reconstruction error,
   ▼                                top-3 window score, per-ID threshold, confidence
Model (model.py + deployment/)   – one ConvAE (C_wide_aug) per machine type, loaded once at start-up
```

**Confidence** = share of the *normal* validation clips of the same machine ID that scored lower than the uploaded clip
(for a NORMAL result: the share that scored higher). It says how unusual the clip is compared with known normal recordings;
it is not a calibrated probability of a fault.

## Data and licence
MIMII sounds as packaged for DCASE 2020 Task 2 (Zenodo record 3678171, CC BY-NC-SA 4.0). Purohit et al., *MIMII Dataset*,
DCASE 2019 Workshop; Koizumi et al., *Description and Discussion on DCASE 2020 Challenge Task 2*, DCASE 2020 Workshop.
The 3 clips in `deployment/parity/` come from the **validation** split; the held-out test split is not in this repository.
