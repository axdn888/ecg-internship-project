import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
from xgboost import XGBClassifier

PROCESSED_DIR = "processed_data"
MODELS_DIR = "models"
CM_DIR = os.path.join(MODELS_DIR, "confusion_matrices")
os.makedirs(CM_DIR, exist_ok=True)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]

# Standard de Chazal et al. (2004) MIT-BIH Inter-Patient Split (DS1 = Train, DS2 = Test)
DS1_TRAIN = [
    "101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
    "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
    "223", "230",
]
DS2_TEST = [
    "100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
    "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
    "233", "234",
]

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

    # RR ratio feature helps detect premature beats (S / V)
    rr_ratio = (rr[:, 0:1] / np.clip(rr[:, 1:2], 0.1, 5.0))
    downsampled = X[:, ::5]

    return np.hstack([mean, std, vmax, vmin, ptp, energy, dx_max, dx_min, rr, rr_ratio, downsampled])

def main():
    X_raw = np.load(os.path.join(PROCESSED_DIR, "X_mitbih.npy"))
    y = np.load(os.path.join(PROCESSED_DIR, "y_mitbih.npy"))
    groups = np.load(os.path.join(PROCESSED_DIR, "groups_mitbih.npy"))
    rr = np.load(os.path.join(PROCESSED_DIR, "rr_mitbih.npy"))

    X_feat = extract_beat_features(X_raw, rr)

    train_mask = np.isin(groups, DS1_TRAIN)
    test_mask = np.isin(groups, DS2_TEST)

    X_train, y_train = X_feat[train_mask], y[train_mask]
    X_test, y_test = X_feat[test_mask], y[test_mask]

    print(f"Inter-patient DS1 Train beats: {len(X_train)} | DS2 Test beats: {len(X_test)}")

    # Compute sample weights for XGBoost to handle heavy class imbalance
    classes, counts = np.unique(y_train, return_counts=True)
    weight_map = {c: len(y_train) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    sample_weights = np.array([weight_map[label] for label in y_train])

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    )

    print("Training XGBoost on DS1 (inter-patient)...")
    model.fit(X_train, y_train, sample_weight=sample_weights)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    weighted_f1 = f1_score(y_test, preds, average="weighted")

    present = sorted(list(set(y_test) | set(preds)))
    present_names = [CLASS_NAMES[i] for i in present]

    print(f"\nInter-Patient DS2 -> Accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")
    print(classification_report(y_test, preds, labels=present, target_names=present_names, digits=4))

    cm = confusion_matrix(y_test, preds, labels=present)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=present_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("MIT-BIH Inter-Patient (DS1→DS2) Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(CM_DIR, "mitbih_interpatient_cm.png")
    plt.savefig(cm_path, dpi=150)
    plt.show()

    joblib.dump({"model": model, "classes": present_names}, os.path.join(MODELS_DIR, "ecg_model_interpatient.pkl"))
    print(f"Saved inter-patient model & confusion matrix to {cm_path}")

if __name__ == "__main__":
    main()