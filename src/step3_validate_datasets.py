import os
import json
from math import gcd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import wfdb
from scipy.signal import butter, filtfilt, resample_poly, find_peaks

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
MODEL_PATH = "models/ecg_model_interpatient.pkl"
MODELS_DIR = "models"
CM_DIR = os.path.join(MODELS_DIR, "confusion_matrices")
os.makedirs(CM_DIR, exist_ok=True)

TARGET_FS = 250
WINDOW_SEC_BEFORE = 0.25
WINDOW_SEC_AFTER = 0.45
PRE_SAMPLES = int(WINDOW_SEC_BEFORE * TARGET_FS)
POST_SAMPLES = int(WINDOW_SEC_AFTER * TARGET_FS)
WIN_LEN = PRE_SAMPLES + POST_SAMPLES

# Small, fast-downloading excerpts (2 minutes each) for cross-dataset validation
NSR_RECORDS = ["16265", "16272", "16273", "16420", "16483"]  # Healthy NSR (128 Hz)
CHF_RECORDS = ["chf01", "chf02", "chf03", "chf04", "chf05"]  # Severe CHF (250 Hz)
MAX_SECONDS = 120

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

# ---------------------------------------------------------
# Signal Processing & Feature Extraction (Matches Step 2)
# ---------------------------------------------------------
def bandpass_filter(sig, fs, lowcut=0.5, highcut=40.0, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, sig)

def zscore_normalize(sig):
    std = np.std(sig)
    return (sig - np.mean(sig)) / (std if std > 1e-8 else 1.0)

def resample_to_target(sig, orig_fs, target_fs):
    if orig_fs == target_fs:
        return sig
    g = gcd(int(target_fs), int(orig_fs))
    return resample_poly(sig, int(target_fs) // g, int(orig_fs) // g)

def extract_beats_and_rr(sig, fs):
    """Detect R-peaks automatically (no ground-truth peak annotations needed)."""
    filtered = bandpass_filter(sig, fs)
    resampled = resample_to_target(filtered, fs, TARGET_FS)
    norm_sig = zscore_normalize(resampled)

    # Simple R-peak detection: at least 0.35s apart (~170 BPM max) and prominence > 1.5
    min_dist = int(0.35 * TARGET_FS)
    peaks, _ = find_peaks(norm_sig, distance=min_dist, prominence=1.5)

    beats, rrs = [], []
    for i, p in enumerate(peaks):
        start = p - PRE_SAMPLES
        end = p + POST_SAMPLES
        if start < 0 or end > len(norm_sig):
            continue
        beat = norm_sig[start:end]
        if len(beat) != WIN_LEN:
            continue

        prev_rr = (peaks[i] - peaks[i - 1]) / TARGET_FS if i > 0 else 0.8
        next_rr = (peaks[i + 1] - peaks[i]) / TARGET_FS if i < len(peaks) - 1 else 0.8
        beats.append(beat)
        rrs.append([prev_rr, next_rr])

    return np.array(beats, dtype=np.float32), np.array(rrs, dtype=np.float32)

def extract_beat_features(X, rr):
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    vmax = np.max(X, axis=1, keepdims=True)
    vmin = np.min(X, axis=1, keepdims=True)
    ptp = vmax - vmin
    energy = np.sum(X ** 2, axis=1, keepdims=True)

    dx = np.diff(X, axis=1)
    dx_max = np.max(dx, axis=1, keepdims=True)
    dx_min = np.min(dx, axis=1, keepdims=True)

    rr_ratio = rr[:, 0:1] / np.clip(rr[:, 1:2], 0.1, 5.0)
    downsampled = X[:, ::5]

    return np.hstack([mean, std, vmax, vmin, ptp, energy, dx_max, dx_min, rr, rr_ratio, downsampled])

# ---------------------------------------------------------
# Validation Runner
# ---------------------------------------------------------
def evaluate_physionet_db(db_name, records, model, classes, max_sec=120):
    print(f"\n--- Validating on {db_name} ---")
    all_preds = []
    for rec in records:
        print(f"  Fetching {rec} (first {max_sec}s)...")
        try:
            # Stream just the first `max_sec` seconds directly from PhysioNet
            hdr = wfdb.rdheader(rec, pn_dir=db_name)
            samp_to = min(hdr.sig_len, int(hdr.fs * max_sec))
            record = wfdb.rdrecord(rec, pn_dir=db_name, sampto=samp_to)
            sig = np.nan_to_num(record.p_signal[:, 0])
            beats, rrs = extract_beats_and_rr(sig, record.fs)
            if len(beats) == 0:
                print(f"    No beats detected in {rec}, skipping.")
                continue
            X_feat = extract_beat_features(beats, rrs)
            preds = model.predict(X_feat)
            all_preds.extend(preds.tolist())
        except Exception as e:
            print(f"    Skipping {rec}: {e}")

    if not all_preds:
        print(f"  No predictions collected for {db_name}.")
        return {}

    all_preds = np.array(all_preds)
    total = len(all_preds)
    counts = {classes[i]: int(np.sum(all_preds == i)) for i in range(len(classes))}
    pcts = {k: round(100.0 * v / total, 2) for k, v in counts.items()}
    print(f"  Total beats evaluated: {total}")
    print(f"  Predicted counts:      {counts}")
    print(f"  Predicted percentages: {pcts}")
    return {"total_beats": total, "counts": counts, "percentages": pcts}

def main():
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    classes = bundle["classes"]

    results = {}
    results["MIT-BIH_NSR_Database"] = evaluate_physionet_db(
        "nsrdb", NSR_RECORDS, model, classes, max_sec=MAX_SECONDS
    )
    results["BIDMC_CHF_Database"] = evaluate_physionet_db(
        "chfdb", CHF_RECORDS, model, classes, max_sec=MAX_SECONDS
    )

    out_json = os.path.join(MODELS_DIR, "cross_dataset_validation.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved cross-dataset results to {out_json}")

    # Plot comparison bar chart for the KJSSE-SVU report
    labels = list(results.keys())
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(classes))
    width = 0.35

    for idx, db in enumerate(labels):
        if not results[db]:
            continue
        vals = [results[db]["percentages"].get(c, 0.0) for c in classes]
        ax.bar(x + (idx - 0.5) * width, vals, width, label=db)

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Predicted Beats (%)")
    ax.set_title("Cross-Dataset Validation: Predicted Beat Distribution")
    ax.legend()
    plt.tight_layout()
    plot_path = os.path.join(CM_DIR, "cross_dataset_validation.png")
    plt.savefig(plot_path, dpi=150)
    plt.show()
    print(f"Saved validation chart to {plot_path}")

if __name__ == "__main__":
    main()