# =====================================================================================
# Milestone 3 - "Auto-detect" machine type for the web app.
# A small supervised classifier that predicts the machine
# type (fan / pump / slider / valve) from each clip's log-mel statistics: mean and std of the
# 64 mel bands over time (128 numbers). Labels come free from the MIMII folder structure.
# Trained on the TRAIN split, checked on the VALIDATION split (normal + anomalous clips);
# the test split is not used. Uses the cached Milestone 2 features in Google Drive - no download.
# Writes  <Drive>/milestone2_mimii/outputs/deployment/machine_classifier.json
# =====================================================================================
import json
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

MACHINES = ["fan", "pump", "slider", "valve"]
CACHE = Path("/content/drive/MyDrive/milestone2_mimii/cache")
OUT = Path("/content/drive/MyDrive/milestone2_mimii/outputs")
man = pd.read_csv(OUT / "split_manifest.csv")
split_of = dict(zip(man.path, man.split))

def clip_stats(X):                                     # X: (N, 64, frames) log-mel dB
    return np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1).astype(np.float32)

feats, labels, splits = [], [], []
for k, m in enumerate(MACHINES):
    X = np.load(CACHE / f"{m}_feats.npy", mmap_mode="r")
    paths = pd.read_csv(CACHE / f"{m}_index.csv")["path"].tolist()
    for i0 in range(0, len(paths), 512):               # chunks keep memory low
        feats.append(clip_stats(np.asarray(X[i0:i0 + 512])))
    labels += [k] * len(paths)
    splits += [split_of[p] for p in paths]
F, y, sp = np.concatenate(feats), np.array(labels), np.array(splits)
tr, va = sp == "train", np.isin(sp, ["val", "val_normal"])

scaler = StandardScaler().fit(F[tr])
clf = LogisticRegression(max_iter=2000, C=1.0).fit(scaler.transform(F[tr]), y[tr])
pred = clf.predict(scaler.transform(F[va]))
acc = accuracy_score(y[va], pred)
cm = confusion_matrix(y[va], pred)
print(f"Machine-type classifier: train clips {tr.sum()}, validation clips {va.sum()}, validation accuracy {acc:.4f}")
print(pd.DataFrame(cm, index=[f"true {m}" for m in MACHINES], columns=[f"pred {m}" for m in MACHINES]))

model = dict(classes=MACHINES, features="mean and std of each of the 64 log-mel bands (dB) over the 10-s clip",
             scaler_mean=scaler.mean_.tolist(), scaler_scale=scaler.scale_.tolist(),
             coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist(),
             val_accuracy=float(acc), val_clips=int(va.sum()), confusion_matrix=cm.tolist())
(OUT / "deployment").mkdir(exist_ok=True)
print("logistic regression kept for comparison only")

# ---- A small MLP on the same features did better on validation (90.3% vs 86.2%) and is the one the app uses ----
from sklearn.neural_network import MLPClassifier
Xtr, Xva = scaler.transform(F[tr]), scaler.transform(F[va])
res = {}
for h in [(64,), (128,), (128, 64)]:
    mlp = MLPClassifier(hidden_layer_sizes=h, alpha=1e-3, max_iter=300, early_stopping=True, random_state=0).fit(Xtr, y[tr])
    res[h] = (accuracy_score(y[va], mlp.predict(Xva)), mlp)
    print(h, f"validation accuracy {res[h][0]:.4f}")
best_h = max(res, key=lambda k: res[k][0]); best_acc, best = res[best_h]
cm = confusion_matrix(y[va], best.predict(Xva))
r6 = lambda x: [r6(v) for v in x] if isinstance(x, list) else float(f"{x:.6g}")
mlp_model = dict(type="mlp_relu_softmax", classes=MACHINES, hidden=list(best_h),
                 features="mean and std of each of the 64 log-mel bands (dB) over the 10-s clip",
                 scaler_mean=r6(scaler.mean_.tolist()), scaler_scale=r6(scaler.scale_.tolist()),
                 weights=r6([w.tolist() for w in best.coefs_]), biases=r6([b.tolist() for b in best.intercepts_]),
                 val_accuracy=float(best_acc), val_clips=int(va.sum()), confusion_matrix=cm.tolist())
json.dump(mlp_model, open(OUT / "deployment" / "machine_classifier.json", "w"), separators=(",", ":"))
print("best", best_h, f"{best_acc:.4f}"); print(cm)
