import os
from math import gcd
import numpy as np
import matplotlib.pyplot as plt
import wfdb
from scipy.signal import butter, filtfilt, resample_poly

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
DATA_DIR = "data/mitbih"
OUTPUT_DIR = "processed_data"
TARGET_FS = 250            # Common sampling rate (Hz) across datasets
WINDOW_SEC_BEFORE = 0.25   # 250 ms before R-peak
WINDOW_SEC_AFTER = 0.45    # 450 ms after R-peak (0.7s total = 175 samples @ 250 Hz)

# Set to None to download/process all 48 MIT-BIH recordings
TEST_RECORDS = None

# AAMI standard mapping for MIT-BIH beat annotations
AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",  # Normal
    "A": "S", "a": "S", "J": "S", "S": "S",            # Supraventricular ectopic
    "V": "V", "E": "V",                                # Ventricular ectopic
    "F": "F",                                          # Fusion
    "/": "Q", "f": "Q", "Q": "Q",                      # Unknown / Paced
}
LABEL_TO_INT = {"N": 0, "S": 1, "V": 2, "F": 3, "Q": 4}

# ---------------------------------------------------------
# Signal Processing Helpers
# ---------------------------------------------------------
def bandpass_filter(sig, fs, lowcut=0.5, highcut=40.0, order=4):
    """Zero-phase Butterworth bandpass filter to remove baseline wander & noise."""
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, sig)

def zscore_normalize(sig):
    """Zero-mean, unit-variance normalization."""
    std = np.std(sig)
    return (sig - np.mean(sig)) / (std if std > 1e-8 else 1.0)

def resample_signal_and_peaks(sig, peaks, orig_fs, target_fs):
    """Resample 1D signal and scale R-peak indices accordingly."""
    if orig_fs == target_fs:
        return sig, peaks
    g = gcd(int(target_fs), int(orig_fs))
    up = int(target_fs) // g
    down = int(orig_fs) // g
    resampled = resample_poly(sig, up, down)
    new_peaks = np.round(peaks * (target_fs / orig_fs)).astype(int)
    return resampled, new_peaks

# ---------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------
def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    records = TEST_RECORDS if TEST_RECORDS else wfdb.get_record_list("mitdb")

    pre_samples = int(WINDOW_SEC_BEFORE * TARGET_FS)
    post_samples = int(WINDOW_SEC_AFTER * TARGET_FS)
    win_len = pre_samples + post_samples

    X_beats = []
    y_labels = []
    groups = []       # Patient / record ID
    rr_features = []  # [prev_rr, next_rr] in seconds

    sample_plot = None

    for rec in records:
        print(f"Processing record {rec}...")
        rec_path = os.path.join(DATA_DIR, rec)

        # Download automatically from PhysioNet if not already present locally
        if not os.path.exists(rec_path + ".dat"):
            wfdb.dl_database("mitdb", dl_dir=DATA_DIR, records=[rec])

        record = wfdb.rdrecord(rec_path)
        annotation = wfdb.rdann(rec_path, "atr")

        orig_fs = record.fs
        raw_sig = record.p_signal[:, 0]  # Channel 0 (typically MLII lead)

        # 1. Bandpass filter (0.5 - 40 Hz)
        filtered = bandpass_filter(raw_sig, orig_fs)

        # 2. Resample to TARGET_FS (250 Hz)
        resampled, peaks = resample_signal_and_peaks(
            filtered, annotation.sample, orig_fs, TARGET_FS
        )

        # 3. Normalize
        norm_sig = zscore_normalize(resampled)

        # Save one snippet for visual sanity check
        if sample_plot is None:
            sample_plot = (raw_sig[: int(5 * orig_fs)], orig_fs, norm_sig[: 5 * TARGET_FS])

        # Filter down to valid AAMI beats first so RR intervals are beat-to-beat
        valid = [(p, s) for p, s in zip(peaks, annotation.symbol) if s in AAMI_MAP]
        valid_peaks = [p for p, _ in valid]
        valid_syms = [s for _, s in valid]

        # 4. Segment beats around R-peaks & compute RR intervals
        for i, (peak_idx, sym) in enumerate(zip(valid_peaks, valid_syms)):
            start = peak_idx - pre_samples
            end = peak_idx + post_samples
            if start < 0 or end > len(norm_sig):
                continue
            beat = norm_sig[start:end]
            if len(beat) != win_len:
                continue

            # Previous and next RR interval (seconds); fallback to 0.8s at edges
            prev_rr = (valid_peaks[i] - valid_peaks[i - 1]) / TARGET_FS if i > 0 else 0.8
            next_rr = (valid_peaks[i + 1] - valid_peaks[i]) / TARGET_FS if i < len(valid_peaks) - 1 else 0.8

            X_beats.append(beat)
            y_labels.append(LABEL_TO_INT[AAMI_MAP[sym]])
            groups.append(rec)
            rr_features.append([prev_rr, next_rr])

    X = np.array(X_beats, dtype=np.float32)
    y = np.array(y_labels, dtype=np.int64)
    groups = np.array(groups)
    rr = np.array(rr_features, dtype=np.float32)

    np.save(os.path.join(OUTPUT_DIR, "X_mitbih.npy"), X)
    np.save(os.path.join(OUTPUT_DIR, "y_mitbih.npy"), y)
    np.save(os.path.join(OUTPUT_DIR, "groups_mitbih.npy"), groups)
    np.save(os.path.join(OUTPUT_DIR, "rr_mitbih.npy"), rr)

    print("\n--- Done! ---")
    print(f"Saved X_mitbih.npy:      {X.shape} (beats x samples @ {TARGET_FS} Hz)")
    print(f"Saved y_mitbih.npy:      {y.shape}")
    print(f"Saved groups_mitbih.npy: {groups.shape}")
    print(f"Saved rr_mitbih.npy:     {rr.shape}")

    unique, counts = np.unique(y, return_counts=True)
    inv_map = {v: k for k, v in LABEL_TO_INT.items()}
    for u, c in zip(unique, counts):
        print(f"  Class {inv_map[u]} ({u}): {c} beats")

    # ---------------------------------------------------------
    # Visual Verification Plot
    # ---------------------------------------------------------
    raw_5s, orig_fs, proc_5s = sample_plot
    t_raw = np.arange(len(raw_5s)) / orig_fs
    t_proc = np.arange(len(proc_5s)) / TARGET_FS

    fig, axes = plt.subplots(3, 1, figsize=(10, 7))
    axes[0].plot(t_raw, raw_5s, color="steelblue")
    axes[0].set_title(f"Raw MIT-BIH Signal (Record {records[0]}, {orig_fs} Hz)")
    axes[0].set_ylabel("mV")

    axes[1].plot(t_proc, proc_5s, color="darkorange")
    axes[1].set_title(f"Filtered (0.5–40 Hz) + Resampled ({TARGET_FS} Hz) + Normalized")
    axes[1].set_ylabel("Z-score")

    t_beat = np.arange(win_len) / TARGET_FS
    axes[2].plot(t_beat, X[0], color="seagreen")
    axes[2].set_title(f"Sample Segmented Beat (Class: {inv_map[y[0]]}, Record: {groups[0]})")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Z-score")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "step1_sanity_check.png"), dpi=150)
    plt.show()

if __name__ == "__main__":
    main()