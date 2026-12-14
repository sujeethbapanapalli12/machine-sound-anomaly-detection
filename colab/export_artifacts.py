# =====================================================================================
# Milestone 3 - export the artefacts the Flask app needs (run at the END of the
# Milestone 2 notebook, after Section 7b / 8 so BEST_CFG, SCORE_AGG and THR are final).
#
# Writes to  <Drive>/milestone2_mimii/outputs/deployment/  and  deployment.zip :
#   config.json                 feature + model settings (must match the notebook exactly)
#   labels.json                 machine type -> display name
#   models/<machine>.pt         CAE weights (state_dict) of the selected configuration
#   models/<machine>_stats.json train-split scaler (mean/std per mel bin), per-ID thresholds,
#                               sorted NORMAL validation scores per ID (for the confidence)
#   parity/parity_expected.json notebook scores for 3 fixed validation clips
#   parity/*.wav                those 3 clips (validation split - never the test split)
# =====================================================================================
import json, shutil

EXPORT = OUT / "deployment"
if EXPORT.exists():
    shutil.rmtree(EXPORT)
(EXPORT / "models").mkdir(parents=True)
(EXPORT / "parity").mkdir()

cfg = CONFIGS[BEST_CFG]
config = dict(
    project="Machine fault detection from sound (MIMII / DCASE 2020 Task 2)",
    model="ConvAE", selected_configuration=BEST_CFG,
    base_channels=cfg["base"], latent_size=cfg["latent"],
    sample_rate=SR, clip_samples=CLIP_LEN, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS,
    f_min=0.0, f_max=SR / 2, power=2.0, log_eps=1e-10,
    patch=PATCH, stride=STRIDE, score_aggregation=SCORE_AGG,
    threshold_method="Youden J on the validation split (per machine ID)",
    confidence_method="share of NORMAL validation clips (same machine ID) with a lower score",
    machines=MACHINES, torch_version=torch.__version__, torchaudio_version=torchaudio.__version__,
)
json.dump(config, open(EXPORT / "config.json", "w"), indent=2)
json.dump({"fan": "Fan", "pump": "Pump", "slider": "Slide rail", "valve": "Valve"},
          open(EXPORT / "labels.json", "w"), indent=2)

for m in MACHINES:
    D, res = DATA[m], RESULTS[(BEST_CFG, m)]
    torch.save(torch.load(res["ckpt"], map_location="cpu"), EXPORT / "models" / f"{m}.pt")
    s = np.asarray(res["val_scores"])
    stats = dict(
        machine=m,
        mu=np.asarray(D["mu"]).ravel().astype(float).tolist(),
        sd=np.asarray(D["sd"]).ravel().astype(float).tolist(),
        thresholds={str(i): float(v) for (mm, i), v in THR.items() if mm == m},
        normal_val_scores={str(i): np.sort(s[(D["idva"] == i) & (D["yva"] == 0)]).astype(float).tolist()
                           for i in np.unique(D["idva"])},
        val_AUC=float(res["AUC"]), val_pAUC=float(res["pAUC"]),
    )
    json.dump(stats, open(EXPORT / "models" / f"{m}_stats.json", "w"))
    print(f"exported {m}: weights + scaler + {len(stats['thresholds'])} thresholds")

# ---- parity inputs: 3 fixed VALIDATION clips scored with exactly the app's pipeline -------------
man = pd.read_csv(OUT / "split_manifest.csv", dtype={"mid": str})
man["mid"] = man["mid"].str.zfill(2)
val = man[man.split == "val"].sort_values(["machine", "mid", "label", "idx"])
picks = [("fan", "00", 0), ("fan", "00", 1), ("valve", "00", 1)]

def notebook_predict(path, machine, mid):
    x, _ = load_clip(path)
    with torch.no_grad():
        S = wav_to_logmel(torch.from_numpy(x)[None].to(device)).cpu().numpy()
    Z = torch.from_numpy(((S - DATA[machine]["mu"]) / DATA[machine]["sd"]).astype(np.float32)).to(device)
    model = ConvAE(cfg["base"], cfg["latent"]).to(device)
    model.load_state_dict(torch.load(RESULTS[(BEST_CFG, machine)]["ckpt"], map_location=device)); model.eval()
    score = float(score_clips(model, Z, agg=SCORE_AGG)[0])
    normal = np.sort(np.asarray(RESULTS[(BEST_CFG, machine)]["val_scores"])
                     [(DATA[machine]["idva"] == mid) & (DATA[machine]["yva"] == 0)])
    confidence = float(np.searchsorted(normal, score, side="left") / len(normal))
    thr = float(THR[(machine, mid)])
    return dict(score=score, threshold=thr, decision="POSSIBLE ANOMALY" if score >= thr else "NORMAL",
                anomaly_confidence=confidence)

expected = []
for m, mid, lab in picks:
    row = val[(val.machine == m) & (val.mid == mid) & (val.label == lab)].iloc[0]
    name = f"{m}_id{mid}_{'anomaly' if lab else 'normal'}_val.wav"
    shutil.copy(row.path, EXPORT / "parity" / name)
    r = notebook_predict(row.path, m, mid)
    expected.append(dict(file=name, machine=m, machine_id=mid, true_label="anomaly" if lab else "normal", **r))
    print(f"parity {name}: score {r['score']:.4f} | thr {r['threshold']:.4f} | conf {r['anomaly_confidence']:.3f} -> {r['decision']}")
json.dump(expected, open(EXPORT / "parity" / "parity_expected.json", "w"), indent=2)

zip_path = shutil.make_archive(str(OUT / "deployment"), "zip", EXPORT)
print("\nSelected configuration:", BEST_CFG, "| clip score:", SCORE_AGG)
print("Deployment bundle:", zip_path, f"({Path(zip_path).stat().st_size / 1e6:.1f} MB)")
