"""Flask web app: upload a machine recording -> NORMAL / POSSIBLE ANOMALY.

Routes
  GET  /             the web page (templates/index.html)
  POST /api/predict  multipart form: file (.wav), machine, machine_id (optional) -> JSON
  GET  /api/health   model / config summary (used by tests and the page footer)

Run:  python app.py            (then open http://localhost:5000)
"""
import json
import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from inference import AnomalyDetector, InputError

MAX_UPLOAD_MB = 20

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
detector = AnomalyDetector()          # loads the 4 models once, at start-up
SAMPLES_JSON = Path(__file__).resolve().parent / "static" / "samples" / "samples.json"


def load_samples():
    """4 example clips from the MIMII / DCASE 2020 validation data (scripts/fetch_samples.py)."""
    try:
        return json.loads(SAMPLES_JSON.read_text())
    except (OSError, ValueError):
        return []


@app.get("/")
def index():
    machines = [(m, detector.labels.get(m, m), sorted(detector.stats[m]["thresholds"])) for m in detector.cfg["machines"]]
    auto = detector.clf is not None
    return render_template("index.html", machines=machines, cfg=detector.cfg, max_mb=MAX_UPLOAD_MB, auto=auto,
                           samples=load_samples(), auto_acc=detector.clf["val_accuracy"] if auto else None)


@app.post("/api/predict")
def predict():
    file = request.files.get("file")
    machine = (request.form.get("machine") or "").strip().lower()
    machine_id = (request.form.get("machine_id") or "").strip() or None
    try:
        if file is None:
            raise InputError("No file was uploaded. Please choose a .wav recording.")
        result = detector.predict(file.read(), file.filename, machine, machine_id)
    except InputError as e:
        return jsonify(error=str(e)), 400
    except Exception:                                   # never show a stack trace to the user
        app.logger.exception("prediction failed")
        return jsonify(error="Something went wrong while analysing this file. Please try another .wav recording."), 500
    result["filename"] = file.filename
    return jsonify(result)


@app.get("/api/health")
def health():
    c = detector.cfg
    return jsonify(status="ok", model=c["model"], configuration=c["selected_configuration"],
                   machines=c["machines"], score_aggregation=c["score_aggregation"])


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error=f"The file is larger than {MAX_UPLOAD_MB} MB. Please upload a shorter .wav recording."), 413


@app.errorhandler(404)
def not_found(_):
    return jsonify(error="Page not found."), 404


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
