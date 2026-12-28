import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from xgboost import XGBClassifier

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
PROCESSED_DIR = "processed_data"
MODELS_DIR = "models"
CM_DIR = os.path.join(MODELS_DIR, "confusion_matrices")
os.makedirs(CM_DIR, exist_ok=True)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

# ---------------------------------------------------------
# Feature Extraction (Beat Waveform -> Compact Tabular)
# ---------------------------------------------------------
def extract_beat_features(X):
    """Extract lightweight morphological + statistical features + downsampled shape."""
    # Statistical features across the beat
    mean = np.mean(X, axis=1, keepdims=True)
    std = np.std(X, axis=1, keepdims=True)
    vmax = np.max(X, axis=1, keepdims=True)
    vmin = np.min(X, axis=1, keepdims=True)
    ptp = vmax - vmin
    energy = np.sum(X ** 2, axis=1, keepdims=True)

    # First derivative summary (slope / QRS sharpness)
    dx = np.diff(X, axis=1)
    dx_max = np.max(dx, axis=1, keepdims=True)
    dx_min = np.min(dx, axis=1, keepdims=True)

    # Downsampled waveform (every 5th sample: 175 -> 35 points)
    downsampled = X[:, ::5]

    return np.hstack([mean, std, vmax, vmin, ptp, energy, dx_max, dx_min, downsampled])

# ---------------------------------------------------------
# Main Training & Benchmarking
# ---------------------------------------------------------
def main():
    X_raw = np.load(os.path.join(PROCESSED_DIR, "X_mitbih.npy"))
    y = np.load(os.path.join(PROCESSED_DIR, "y_mitbih.npy"))

    print(f"Loaded X_mitbih: {X_raw.shape}, y_mitbih: {y.shape}")
    unique, counts = np.unique(y, return_counts=True)
    present_classes = [CLASS_NAMES[i] for i in unique]
    print("Class distribution:", dict(zip(present_classes, counts.tolist())))

    # Extract features
    X_feat = extract_beat_features(X_raw)
    print(f"Feature matrix shape: {X_feat.shape}")

    # Stratified split (80% train / 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X_feat, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=42,
        ),
    }

    results = {}
    best_name, best_f1, best_model, best_preds = None, -1.0, None, None

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        macro_f1 = f1_score(y_test, preds, average="macro")
        weighted_f1 = f1_score(y_test, preds, average="weighted")

        print(f"{name} -> Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
        print(classification_report(y_test, preds, target_names=present_classes, digits=4))

        results[name] = {
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        }

        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name
            best_model = model
            best_preds = preds

    # Save best model & metrics
    model_path = os.path.join(MODELS_DIR, "ecg_model.pkl")
    joblib.dump({"model": best_model, "classes": present_classes}, model_path)
    results["best_model"] = best_name
    with open(os.path.join(MODELS_DIR, "metrics_report.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved best model ({best_name}) to {model_path}")

    # Plot & save confusion matrix
    cm = confusion_matrix(y_test, best_preds, labels=unique)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_classes)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title(f"MIT-BIH Confusion Matrix ({best_name})")
    plt.tight_layout()
    cm_path = os.path.join(CM_DIR, "mitbih_cm.png")
    plt.savefig(cm_path, dpi=150)
    plt.show()
    print(f"Saved confusion matrix to {cm_path}")

if __name__ == "__main__":
    main()