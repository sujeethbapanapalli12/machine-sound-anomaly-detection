"""Create 3 'unseen' test recordings that are NOT from the MIMII dataset (tests/unseen/*.wav).

  tone_440hz.wav      a pure 440 Hz tone            -> nothing like a machine
  white_noise.wav     broadband white noise         -> loud, flat spectrum
  synthetic_hum.wav   50 Hz motor-like hum + noise  -> closest to a machine, but synthetic

Run:  python scripts/make_unseen_inputs.py
"""
from pathlib import Path

import numpy as np
import soundfile as sf

SR, SEC = 16000, 10
OUT = Path(__file__).resolve().parents[1] / "tests" / "unseen"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
t = np.arange(SR * SEC) / SR

clips = {
    "tone_440hz.wav": 0.2 * np.sin(2 * np.pi * 440 * t),
    "white_noise.wav": 0.05 * rng.standard_normal(t.size),
    "synthetic_hum.wav": sum(0.08 / k * np.sin(2 * np.pi * 50 * k * t) for k in range(1, 8)) + 0.01 * rng.standard_normal(t.size),
}
for name, x in clips.items():
    sf.write(OUT / name, x.astype(np.float32), SR, subtype="PCM_16")
    print("wrote", OUT / name)
