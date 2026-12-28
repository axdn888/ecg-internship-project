Here is a clean, professional **`README.md`** ready to paste straight into the root of your `smart-ecg-machine/` repository:

```markdown
# Smart and Portable 3-Lead ECG Machine

An edge-to-dashboard 3-lead ECG acquisition, preprocessing, arrhythmia classification, and real-time visualization prototype. An Arduino Duemilanove/Diecimila handles lightweight analog signal acquisition and moving-average smoothing over USB Serial (`COM3`), while a laptop-hosted FastAPI backend runs real-time R-peak detection, heart-rate estimation, and XGBoost beat classification streamed to a Thermal Chart Paper web dashboard via WebSockets.

> **Disclaimer:** This is an educational/research internship prototype and is not intended for medical diagnosis.

---

## Key Features
- **3-Lead Edge Acquisition (`arduino/`):** Samples analog channels `A0` (Lead I), `A1` (Lead II), and `A2` (Lead III) at 250 Hz with a lightweight 4-sample moving-average filter, streaming CSV over USB (`115200` baud).
- **Signal Preprocessing (`src/step1_preprocess_mitbih.py`):** Applies a zero-phase 4th-order Butterworth bandpass filter (`0.5–40 Hz`), resamples to a common `250 Hz` rate, z-score normalizes, segments `0.7s` beats (`0.25s` pre-peak, `0.45s` post-peak), and extracts beat-to-beat RR intervals.
- **ML Benchmarking (`src/step2_train_model.py` & `src/step2_train_interpatient.py`):** Trains and compares **XGBoost** (and Random Forest baseline) across AAMI beat classes (`N`, `S`, `V`, `F`, `Q`) using both intra-patient and standard **de Chazal DS1 → DS2 inter-patient** splits.
- **Cross-Dataset Validation (`src/step3_validate_datasets.py`):** Evaluates the inter-patient model on unseen recordings from healthy (`nsrdb`) and severe CHF (`chfdb`) PhysioNet cohorts.
- **Real-Time Telemetry Dashboard (`backend/` & `frontend/`):** FastAPI WebSocket backend (`MOCK` replay mode or live `COM3` Serial mode) feeding a responsive **Thermal Chart Paper** 3-lead UI with live BPM, predicted beat class, confidence percentage, classification log, and one-click `.txt` report export.

---

## Project Structure
```text
smart-ecg-machine/
├── arduino/
│   └── ecg_3lead_stream/
│       └── ecg_3lead_stream.ino       # 3-lead 250 Hz acquisition & smoothing sketch
├── backend/
│   └── main.py                        # FastAPI WebSocket server (COM3 or MOCK mode)
├── frontend/
│   ├── index.html                     # Thermal Chart Paper dashboard markup
│   ├── style.css                      # Printout-inspired clinical styling
│   └── app.js                         # Live canvas renderer, WebSocket client & export
├── src/
│   ├── step1_preprocess_mitbih.py     # MIT-BIH download, filtering & beat segmentation
│   ├── step2_train_model.py           # Intra-patient Random Forest & XGBoost benchmark
│   ├── step2_train_interpatient.py    # Inter-patient (DS1→DS2) XGBoost training
│   └── step3_validate_datasets.py     # Cross-dataset validation (NSRDB & BIDMC CHF)
├── models/                            # Saved models, metrics JSON & confusion matrices
├── processed_data/                    # Cached .npy arrays (gitignored)
├── data/                              # Raw PhysioNet downloads (gitignored)
├── requirements.txt
└── .gitignore

```

---

## Datasets Used

All datasets are accessed via the `wfdb` library from PhysioNet:

1. **MIT-BIH Arrhythmia Database (`mitdb`):** All 48 recordings (`360 Hz → 250 Hz`), cardiologist-annotated beats mapped to the 5 AAMI classes (`N`, `S`, `V`, `F`, `Q`).
2. **MIT-BIH Normal Sinus Rhythm Database (`nsrdb`):** 5 healthy subjects (`16265`, `16272`, `16273`, `16420`, `16483`; `128 Hz → 250 Hz`, first 120s each) for false-alarm/specificity verification.
3. **BIDMC Congestive Heart Failure Database (`chfdb`):** 5 CHF subjects (`chf01`–`chf05`; `250 Hz`, first 120s each) for pathological beat-distribution validation.

---

## Model Performance Summary

| Evaluation Protocol | Dataset / Split | Overall Accuracy | Key Highlight |
| --- | --- | --- | --- |
| **Intra-Patient** | MIT-BIH random beat split (80/20) | **98.99%** | Strong baseline across N (99.85%), V (97.24%), Q (98.69%) |
| **Inter-Patient** | MIT-BIH de Chazal (DS1 → DS2) | **91.14%** | **96.15%** recall on ventricular ectopic (`V`) beats on unseen patients |
| **Cross-Dataset (Healthy)** | NSRDB (5 subjects, 128→250 Hz) | — | **>95%** beats classified as Normal (`N`) |
| **Cross-Dataset (CHF)** | BIDMC CHF (5 subjects, 250 Hz) | — | ~**92%** `N`, with elevated `V` (~5%) ectopic detections vs. NSRDB |

*(Saved confusion matrices and distribution charts are located in `models/confusion_matrices/`.)*

---

## Setup & Installation

### 1. Clone and create virtual environment

```powershell
git clone <https://github.com/axdn888/ecg-internship-project>
cd smart-ecg-machine
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

```

### 2. Run the ML Pipeline (in order)

```powershell
# Step 1: Download & preprocess all 48 MIT-BIH records (saves .npy files to processed_data/)
python src/step1_preprocess_mitbih.py

# Step 2a (Optional): Intra-patient benchmark
python src/step2_train_model.py

# Step 2b: Inter-patient DS1→DS2 training (produces models/ecg_model_interpatient.pkl)
python src/step2_train_interpatient.py

# Step 3: Cross-dataset validation on NSRDB and BIDMC CHF
python src/step3_validate_datasets.py

```

---

## Running the Live Dashboard

### Demo Mode (No Hardware Required)

`backend/main.py` defaults to `USE_MOCK = True`, which replays real segmented MIT-BIH beats at 250 Hz.

```powershell
uvicorn backend.main:app --reload --port 8000

```

Open **`http://localhost:8000`** in your browser to view the 3-lead Thermal Chart Paper strip, live BPM, predicted class, confidence, and classification log.

### Live Hardware Mode (Arduino on `COM3`)

1. Open `arduino/ecg_3lead_stream/ecg_3lead_stream.ino` in the **Arduino IDE**.
2. Select your board (**Arduino Duemilanove or Diecimila**) and port (**`COM3`**), then upload.
3. Connect the 3-lead ECG sensor outputs to analog pins `A0`, `A1`, and `A2`.
4. In `backend/main.py`, change:
```python
USE_MOCK = False

```


5. Restart the server with `uvicorn backend.main:app --reload --port 8000` and open `http://localhost:8000`.

---

## Project Metadata

* **Author:** Avani Palimar (`16010125168`)
* **Mentors:** Prof. Ameya K. Naik & Prof. Kiran V. Ajetrao (KJSCE / KJSSE-SVU)

```

```