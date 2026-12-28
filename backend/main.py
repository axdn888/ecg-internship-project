import asyncio
import os
import time
from collections import deque
import joblib
import numpy as np
import serial
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from scipy.signal import butter, filtfilt, find_peaks

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
USE_MOCK = True            # Set to False when Arduino is plugged into COM3
SERIAL_PORT = "COM3"
BAUD_RATE = 115200
FS = 250                   # Target sampling rate (Hz)
BUFFER_SEC = 4             # Rolling buffer for R-peak detection & plotting
BUFFER_LEN = FS * BUFFER_SEC

PRE_SAMPLES = int(0.25 * FS)   # 62 samples before R-peak
POST_SAMPLES = int(0.45 * FS)  # 112 samples after R-peak
WIN_LEN = PRE_SAMPLES + POST_SAMPLES

MODEL_PATH = os.path.join("models", "ecg_model_interpatient.pkl")
MOCK_X_PATH = os.path.join("processed_data", "X_mitbih.npy")
MOCK_Y_PATH = os.path.join("processed_data", "y_mitbih.npy")

CLASS_DESC = {
    "N": "Normal Sinus Beat",
    "S": "Supraventricular Ectopic",
    "V": "Ventricular Ectopic (PVC)",
    "F": "Fusion Beat",
    "Q": "Unknown / Paced",
}

app = FastAPI(title="Smart Portable ECG Backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained inter-patient model
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
classes = bundle["classes"]

# ---------------------------------------------------------
# Feature Extraction (Matches Step 2 Inter-Patient Model)
# ---------------------------------------------------------
def bandpass_filter(sig, fs=FS, lowcut=0.5, highcut=40.0, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, sig)

def zscore_normalize(sig):
    std = np.std(sig)
    return (sig - np.mean(sig)) / (std if std > 1e-8 else 1.0)

def extract_beat_features(beat, prev_rr, next_rr):
    X = beat.reshape(1, -1)
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    vmax = np.max(X, axis=1, keepdims=True)
    vmin = np.min(X, axis=1, keepdims=True)
    ptp = vmax - vmin
    energy = np.sum(X ** 2, axis=1, keepdims=True)

    dx = np.diff(X, axis=1)
    dx_max = np.max(dx, axis=1, keepdims=True)
    dx_min = np.min(dx, axis=1, keepdims=True)

    rr = np.array([[prev_rr, next_rr]], dtype=np.float32)
    rr_ratio = rr[:, 0:1] / np.clip(rr[:, 1:2], 0.1, 5.0)
    downsampled = X[:, ::5]

    return np.hstack([mean, std, vmax, vmin, ptp, energy, dx_max, dx_min, rr, rr_ratio, downsampled])

def analyze_buffer(buf_list):
    """Filter buffer, detect R-peaks, compute BPM, and classify the latest beat."""
    sig = np.array(buf_list, dtype=np.float32)
    if len(sig) < FS * 2:
        return {"bpm": 0, "label": "N", "desc": "Buffering...", "confidence": 0.0}

    filtered = bandpass_filter(sig, FS)
    norm_sig = zscore_normalize(filtered)

    min_dist = int(0.35 * FS)
    peaks, _ = find_peaks(norm_sig, distance=min_dist, prominence=1.5)

    if len(peaks) < 2:
        return {"bpm": 0, "label": "N", "desc": "Waiting for beats...", "confidence": 0.0}

    # Estimate BPM from recent RR intervals
    rr_intervals = np.diff(peaks) / FS
    avg_rr = float(np.median(rr_intervals[-4:]))
    bpm = int(round(60.0 / avg_rr)) if avg_rr > 0.2 else 0

    # Pick latest peak that has a complete 0.7s window around it
    target_peak = None
    for p in reversed(peaks):
        if p - PRE_SAMPLES >= 0 and p + POST_SAMPLES <= len(norm_sig):
            target_peak = p
            break

    if target_peak is None:
        return {"bpm": bpm, "label": "N", "desc": "Normal Sinus Beat", "confidence": 0.0}

    beat = norm_sig[target_peak - PRE_SAMPLES : target_peak + POST_SAMPLES]
    prev_rr = float(rr_intervals[-1]) if len(rr_intervals) >= 1 else 0.8
    next_rr = prev_rr

    feat = extract_beat_features(beat, prev_rr, next_rr)
    probs = model.predict_proba(feat)[0]
    pred_idx = int(np.argmax(probs))
    label = classes[pred_idx]
    confidence = round(float(probs[pred_idx]) * 100.0, 1)

    return {
        "bpm": bpm,
        "label": label,
        "desc": CLASS_DESC.get(label, label),
        "confidence": confidence,
    }

# ---------------------------------------------------------
# WebSocket Stream Endpoint
# ---------------------------------------------------------
@app.websocket("/ws/ecg")
async def websocket_ecg(ws: WebSocket):
    await ws.accept()
    print("Frontend connected to /ws/ecg")

    lead2_buf = deque(maxlen=BUFFER_LEN)
    ser = None

    if USE_MOCK:
        # Build a continuous loop from real MIT-BIH beats (175 samples each)
        X_mock = np.load(MOCK_X_PATH)
        mock_stream = X_mock[:200].flatten()  # Cycle through 200 real beats
        mock_idx = 0
        print("Streaming MOCK MIT-BIH ECG data...")
    else:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"Connected to Arduino on {SERIAL_PORT} @ {BAUD_RATE} baud")

    sample_counter = 0
    latest_analysis = {"bpm": 0, "label": "N", "desc": "Starting...", "confidence": 0.0}

    try:
        while True:
            batch_l1, batch_l2, batch_l3 = [], [], []

            # Send 10 samples per WebSocket frame (~25 FPS) for smooth plotting
            for _ in range(10):
                if USE_MOCK:
                    val2 = float(mock_stream[mock_idx % len(mock_stream)])
                    val1 = round(val2 * 0.85, 3)
                    val3 = round(val2 * 0.45, 3)
                    mock_idx += 1
                else:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    parts = line.split(",")
                    if len(parts) != 4:
                        continue
                    try:
                        val1, val2, val3 = float(parts[1]), float(parts[2]), float(parts[3])
                    except ValueError:
                        continue

                batch_l1.append(val1)
                batch_l2.append(val2)
                batch_l3.append(val3)
                lead2_buf.append(val2)
                sample_counter += 1

            # Re-run ML classification every 0.5 seconds (125 samples)
            if sample_counter >= 125:
                sample_counter = 0
                latest_analysis = analyze_buffer(lead2_buf)

            await ws.send_json({
                "ts": time.time(),
                "mode": "MOCK" if USE_MOCK else SERIAL_PORT,
                "lead1": batch_l1,
                "lead2": batch_l2,
                "lead3": batch_l3,
                "analysis": latest_analysis,
            })
            await asyncio.sleep(0.04)  # 25 frames/sec -> 250 samples/sec

    except WebSocketDisconnect:
        print("Frontend disconnected.")
    finally:
        if ser and ser.is_open:
            ser.close()

# Serve the frontend folder directly at http://localhost:8000
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")