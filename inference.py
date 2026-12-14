"""Inference module: WAV bytes -> anomaly score, decision and confidence.

Every step copies the Milestone 2 notebook exactly (same log-mel settings, same train-split
scaler, same 64x64 windows with stride 32, same clip score and the thresholds chosen on the
validation split), so the app gives the same numbers as the notebook (see tests/test_app.py).
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

from model import ConvAE

ARTIFACTS = Path(__file__).resolve().parent / "deployment"     # exported from Colab (colab/export_artifacts.py)
ALLOWED_EXTENSIONS = {".wav"}
MIN_SECONDS = 1.0                      # shorter clips cannot fill one 2-second window meaningfully


class InputError(ValueError):
    """Raised for inputs the system refuses (wrong type, empty, unreadable, ...)."""


class AnomalyDetector:
    def __init__(self, artifacts_dir=ARTIFACTS):
        artifacts_dir = Path(artifacts_dir)
        self.cfg = json.loads((artifacts_dir / "config.json").read_text())
        self.labels = json.loads((artifacts_dir / "labels.json").read_text())
        c = self.cfg
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=c["sample_rate"], n_fft=c["n_fft"], hop_length=c["hop_length"],
            n_mels=c["n_mels"], f_min=c["f_min"], f_max=c["f_max"], power=c["power"])
        clf_path = artifacts_dir / "machine_classifier.json"           # optional: Auto-detect machine type
        self.clf = json.loads(clf_path.read_text()) if clf_path.exists() else None
        self.models, self.stats = {}, {}
        for m in c["machines"]:
            st = json.loads((artifacts_dir / "models" / f"{m}_stats.json").read_text())
            st["mu"] = np.asarray(st["mu"], dtype=np.float32).reshape(1, -1, 1)
            st["sd"] = np.asarray(st["sd"], dtype=np.float32).reshape(1, -1, 1)
            st["normal_val_scores"] = {k: np.asarray(v, dtype=np.float64) for k, v in st["normal_val_scores"].items()}
            self.stats[m] = st
            net = ConvAE(c["base_channels"], c["latent_size"])
            net.load_state_dict(torch.load(artifacts_dir / "models" / f"{m}.pt", map_location="cpu", weights_only=True))
            net.eval()
            self.models[m] = net

    # ------------------------------------------------------------------ input checks + audio
    def load_audio(self, data: bytes, filename: str):
        """Bytes of an uploaded file -> mono float32 waveform of exactly 10 s at 16 kHz."""
        ext = Path(filename or "").suffix.lower()
        if not filename:
            raise InputError("No file was selected. Please choose a .wav recording.")
        if ext not in ALLOWED_EXTENSIONS:
            raise InputError(f"'{ext or 'no extension'}' files are not supported. Please upload a .wav recording.")
        if not data:
            raise InputError("The file is empty (0 bytes). Please upload a real .wav recording.")
        try:
            x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        except Exception:
            raise InputError("This file could not be read as WAV audio. It may be corrupted or renamed from another format.")
        if x.shape[0] == 0:
            raise InputError("The WAV file contains no audio samples.")
        n_channels = x.shape[1]
        x = x[:, 0]                                                  # first channel, as in the notebook
        seconds = len(x) / sr
        if seconds < MIN_SECONDS:
            raise InputError(f"The recording is only {seconds:.2f} s long. Please upload at least {MIN_SECONDS:.0f} s of audio (10 s is ideal).")
        if not np.isfinite(x).all():
            raise InputError("The audio contains invalid (NaN/Inf) samples.")
        notes = []
        if n_channels > 1:
            notes.append(f"{n_channels}-channel file: only channel 1 was analysed. The model was trained on single-channel "
                         "DCASE 2020 recordings, so results for other recordings (e.g. the original 8-microphone MIMII "
                         "files) are less reliable.")
        target = self.cfg["sample_rate"]
        if sr != target:
            x = torchaudio.functional.resample(torch.from_numpy(x), sr, target).numpy()
            notes.append(f"Resampled from {sr} Hz to {target} Hz.")
        n = self.cfg["clip_samples"]
        if len(x) < n:
            notes.append(f"Shorter than 10 s ({seconds:.1f} s): padded with silence, as in training.")
            x = np.pad(x, (0, n - len(x)))
        elif len(x) > n:
            notes.append(f"Longer than 10 s ({seconds:.1f} s): only the first 10 s were analysed.")
        return x[:n].astype(np.float32), dict(original_sample_rate=int(sr), original_seconds=round(seconds, 2), notes=notes)

    # ------------------------------------------------------------------ model
    @torch.no_grad()
    def window_errors(self, wav, machine):
        """Reconstruction error (MSE) of each overlapping 64x64 window, plus the log-mel image."""
        c = self.cfg
        S = 10.0 * torch.log10(self.mel(torch.from_numpy(wav)[None]) + c["log_eps"])        # (1, mel, frames) dB
        st = self.stats[machine]
        Z = (S.numpy() - st["mu"]) / st["sd"]
        Z = torch.from_numpy(Z.astype(np.float32))
        w = Z.unfold(2, c["patch"], c["stride"]).permute(0, 2, 1, 3)                       # (1, nWin, mel, 64)
        w = w.reshape(-1, 1, c["n_mels"], c["patch"])
        err = ((self.models[machine](w) - w) ** 2).mean(dim=(1, 2, 3))
        return err.numpy().astype(np.float64), S[0].numpy()

    def clip_score(self, err):
        agg = self.cfg["score_aggregation"]
        if agg == "max":
            return float(err.max())
        if agg == "top3":
            return float(np.sort(err)[-3:].mean())
        return float(err.mean())

    def threshold_and_reference(self, machine, machine_id):
        st = self.stats[machine]
        if machine_id and machine_id in st["thresholds"]:
            return st["thresholds"][machine_id], st["normal_val_scores"][machine_id], machine_id
        thr = float(np.median(list(st["thresholds"].values())))                             # ID unknown
        ref = np.sort(np.concatenate(list(st["normal_val_scores"].values())))
        return thr, ref, None

    def detect_machine(self, wav):
        """Auto-detect: small MLP (64 ReLU units, softmax) on the clip's log-mel mean/std, trained in Colab on the
        MIMII train split (colab/train_machine_classifier.py). Returns (machine, probabilities per machine)."""
        c = self.clf
        S = (10.0 * torch.log10(self.mel(torch.from_numpy(wav)[None]) + self.cfg["log_eps"]))[0].numpy()
        x = np.concatenate([S.mean(axis=1), S.std(axis=1)])
        z = (x - np.asarray(c["scaler_mean"])) / np.asarray(c["scaler_scale"])
        h = z
        for i, (W, b) in enumerate(zip(c["weights"], c["biases"])):
            h = h @ np.asarray(W) + np.asarray(b)
            if i < len(c["weights"]) - 1:
                h = np.maximum(h, 0.0)                                             # ReLU hidden layer
        logits = h
        p = np.exp(logits - logits.max()); p /= p.sum()
        probs = {m: float(v) for m, v in zip(c["classes"], p)}
        return max(probs, key=probs.get), probs

    def predict(self, data: bytes, filename: str, machine: str, machine_id=None):
        auto = machine == "auto"
        if auto and self.clf is None:
            raise InputError("Auto-detect is not available (machine_classifier.json is missing). Please choose the machine type.")
        if not auto and machine not in self.models:
            raise InputError(f"Unknown machine type '{machine}'. Choose one of: auto, {', '.join(self.models)}.")
        t0 = time.perf_counter()
        wav, info = self.load_audio(data, filename)
        detected = None
        if auto:
            machine, probs = self.detect_machine(wav)
            machine_id = None                                                              # ID unknown in auto mode
            detected = dict(machine=machine, label=self.labels.get(machine, machine), probability=probs[machine],
                            probabilities=probs, val_accuracy=self.clf["val_accuracy"])
        err, logmel = self.window_errors(wav, machine)
        score = self.clip_score(err)
        thr, normal, used_id = self.threshold_and_reference(machine, machine_id or None)
        anomaly_conf = float(np.searchsorted(normal, score, side="left") / len(normal))     # share of normal clips below
        is_anomaly = score >= thr
        elapsed_ms = (time.perf_counter() - t0) * 1000
        return dict(
            machine=machine, machine_label=self.labels.get(machine, machine), machine_id=used_id,
            score=score, threshold=float(thr), ratio=score / thr,
            decision="POSSIBLE ANOMALY" if is_anomaly else "NORMAL",
            anomaly_confidence=anomaly_conf,
            decision_confidence=anomaly_conf if is_anomaly else 1.0 - anomaly_conf,
            window_errors=err.tolist(), window_seconds=self.cfg["patch"] * self.cfg["hop_length"] / self.cfg["sample_rate"],
            logmel=np.round(logmel[:, ::2], 1).tolist(),                                    # every 2nd frame for the page
            elapsed_ms=round(elapsed_ms, 1), val_AUC=self.stats[machine]["val_AUC"], auto_detected=detected,
            reference=np.round(np.sort(normal), 5).tolist(),                                 # normal validation scores
            default_level=float(np.searchsorted(normal, thr, side="left") / len(normal)),    # level of the tuned threshold
            **info)
