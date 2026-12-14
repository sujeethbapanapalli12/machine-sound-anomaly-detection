# Milestone 3 - testing evidence

Model `C_wide_aug`, clip score `top3`, torch 2.9.1+cu128, Python 3.13.18, x86_64

## 1. Parity check (notebook vs application)

| File | True label | Notebook score | App score | Notebook conf. | App conf. | Decision (nb / app) | Match (3 dp) |
|---|---|---|---|---|---|---|---|
| fan_id00_normal_val.wav | normal | 0.3073 | 0.3073 | 0.320 | 0.320 | NORMAL / NORMAL | yes |
| fan_id00_anomaly_val.wav | anomaly | 0.2821 | 0.2821 | 0.020 | 0.020 | NORMAL / NORMAL | yes |
| valve_id00_anomaly_val.wav | anomaly | 0.3154 | 0.3154 | 0.980 | 0.980 | POSSIBLE ANOMALY / POSSIBLE ANOMALY | yes |

## 2. Unseen inputs (not from the dataset, scored with the fan model, ID unknown)

| File | Score | Threshold | Score / threshold | Decision | Confidence |
|---|---|---|---|---|---|
| synthetic_hum.wav | 2.8997 | 0.3177 | 9.1x | POSSIBLE ANOMALY | 100% |
| tone_440hz.wav | 7.8562 | 0.3177 | 24.7x | POSSIBLE ANOMALY | 100% |
| white_noise.wav | 1.7868 | 0.3177 | 5.6x | POSSIBLE ANOMALY | 100% |

## 3. Invalid inputs (handled with a message, no crash)

| Input | Case | Message shown to the user |
|---|---|---|
| notes.txt | Wrong file type | '.txt' files are not supported. Please upload a .wav recording. |
| empty.wav | Empty file | The file is empty (0 bytes). Please upload a real .wav recording. |
| broken.wav | Corrupted WAV | This file could not be read as WAV audio. It may be corrupted or renamed from another format. |
| short.wav | 0.3 s of audio | The recording is only 0.30 s long. Please upload at least 1 s of audio (10 s is ideal). |

## 4. Time for one prediction on the CPU

Median **22 ms** (min 21, max 25) over 10 runs, 2 CPU threads - includes reading the WAV, log-mel, 8 windows through the CAE and the decision.
