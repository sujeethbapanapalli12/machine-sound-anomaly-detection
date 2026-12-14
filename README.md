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
Open **http://localhost:5000**, choose a `.wav` file, keep **Auto-detect** (or pick the machine type and ID if you know them) - the analysis starts automatically.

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

## Model and headline results

One convolutional autoencoder per machine type (configuration `C_wide_aug`: base 32 channels, latent 64, SpecAugment-style
augmentation; 1.25 M parameters), trained in Colab on **normal** clips only. Input: 64-band log-mel spectrogram, 64x64 windows,
clip score = mean of the 3 worst window reconstruction errors. Thresholds: Youden J per machine ID on the validation split.
Baseline: Mahalanobis distance (Ledoit-Wolf) on per-band log-mel mean and std, same split and protocol.

**Validation split, machine ID level averaged per machine type (the held-out test split is kept for the final report):**

| Machine | CAE AUC | Baseline AUC |
|---|---|---|
| Fan | 0.610 | 0.578 |
| Pump | 0.686 | 0.764 |
| Slide rail | 0.856 | 0.890 |
| Valve | 0.664 | 0.677 |
| **Mean** | **0.704** | **0.727** |

The CAE has the higher mean pAUC (max FPR 0.1): **0.614 vs 0.589**, i.e. it is better in the low-false-alarm region, but
the simple baseline has the higher mean AUC. Full results, fine-tuning table and noise-robustness test are in
`notebooks/Milestone2_Machine_Fault_Detection.ipynb`. Auto-detect machine-type classifier: 90.3% on 3,758 validation clips.

## Known limitations

- Mean AUC is about 0.70: the app **misses some faults and raises false alarms**. The tuned thresholds flag roughly
  10-50% of normal clips depending on machine ID (the confidence slider shows this trade-off directly).
- Trained on the single-channel DCASE 2020 version of MIMII. Other recordings (the original 8-microphone MIMII files,
  phone recordings, other machines) are outside the training data and usually score as unusual.
- It flags unusual sound; it does **not** diagnose which part failed and is not a safety system.
- The machine type and ID matter: Auto-detect is an estimate; choosing the right machine is more reliable.
- The 4 sample clips on the page are the first validation clips per machine that the model gets right (stated on the page).

## Data and licence

Download the data from Zenodo record **3678171** (DCASE 2020 Task 2 development set, files `dev_data_<machine>.zip`).
The dataset is not committed; only 7 short validation clips are included (3 for the parity test, 4 page samples).
MIMII sounds as packaged for DCASE 2020 Task 2 (Zenodo record 3678171, CC BY-NC-SA 4.0). Purohit et al., *MIMII Dataset*,
DCASE 2019 Workshop; Koizumi et al., *Description and Discussion on DCASE 2020 Challenge Task 2*, DCASE 2020 Workshop.
The 3 clips in `deployment/parity/` come from the **validation** split; the held-out test split is not in this repository.

## Credits and use of generative AI

- MIMII dataset: Purohit et al. (2019); DCASE 2020 Task 2 packaging: Koizumi et al. (2020). Licence CC BY-NC-SA 4.0.
- PyTorch / torchaudio (log-mel), scikit-learn (Ledoit-Wolf, MLP machine-type classifier), Flask.
- The AUC/pAUC protocol follows the DCASE 2020 Task 2 baseline description.
- **Generative AI (Claude, Anthropic) was used as an assistant** for parts of the notebook code, the Flask application,
  the web page (HTML/CSS/JavaScript, machine illustrations), the tests and this README. All code was run, checked and
  tested by the author; the full AI-use declaration is in the final report appendix.
