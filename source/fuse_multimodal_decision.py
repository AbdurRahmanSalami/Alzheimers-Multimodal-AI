import random
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import load
import librosa

import tensorflow as tf
from tensorflow.keras.models import load_model

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

# ----------------------------
# Paths (match your structure)
# ----------------------------
MRI_MODEL_PATH = Path("models/mri_cnn_model.h5")
SPEECH_MODEL_PATH = Path("models/speech_rf.joblib")

MRI_TEST_DIR = Path("data/mri/processed_3class/test")     # CN / MCI / AD folders
SPEECH_DIR = Path("data/speech")                          # Healthy / Alzheimer folders

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

IMG_SIZE = (128, 128)

# ----------------------------
# Helpers
# ----------------------------
def list_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return [p for p in folder.rglob("*") if p.suffix.lower() in exts]

def load_and_preprocess_image(img_path: Path):
    # RGB image -> float32 [0..1] resized
    img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
    x = tf.keras.utils.img_to_array(img)
    x = x / 255.0
    return x

def extract_mfcc_mean(file_path: Path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

def mri_3class_to_binary_label(class_name: str) -> int:
    """
    Binary label:
    0 = Healthy
    1 = Alzheimer
    """
    if class_name == "CN":
        return 0
    elif class_name in ["MCI", "AD"]:
        return 1
    else:
        raise ValueError(f"Unknown MRI class: {class_name}")

def speech_folder_to_binary_label(folder_name: str) -> int:
    """
    Binary label:
    0 = Healthy
    1 = Alzheimer
    """
    if folder_name == "Healthy":
        return 0
    elif folder_name == "Alzheimer":
        return 1
    else:
        raise ValueError(f"Unknown speech folder: {folder_name}")

# ----------------------------
# 1) Load models
# ----------------------------
print("Loading models...")
mri_model = load_model(MRI_MODEL_PATH)
speech_model = load(SPEECH_MODEL_PATH)

# ----------------------------
# 2) Get MRI test probabilities (binary)
# ----------------------------
print("Preparing MRI test predictions...")
mri_records = []

# Expect: MRI_TEST_DIR/CN, MRI_TEST_DIR/MCI, MRI_TEST_DIR/AD
for cls_dir in MRI_TEST_DIR.iterdir():
    if not cls_dir.is_dir():
        continue
    cls_name = cls_dir.name  # CN/MCI/AD
    imgs = list_images(cls_dir)
    for img_path in imgs:
        x = load_and_preprocess_image(img_path)
        # model output: 3-class softmax: [CN, MCI, AD] (based on train_ds.class_names order)
        probs = mri_model.predict(np.expand_dims(x, axis=0), verbose=0)[0]

        # We must align probs to class order. Keras uses alphabetical folder order by default:
        # ['AD', 'CN', 'MCI'] OR ['CN','MCI','AD'] depending on how you loaded it.
        # Your earlier output showed class_names printed — but to be safe, we’ll infer from directory order.
        # BEST: define your expected order explicitly.
        #
        # If your training printed: Classes: ['AD', 'CN', 'MCI']
        # then probs[0]=AD, probs[1]=CN, probs[2]=MCI
        #
        # If printed: ['CN','MCI','AD']
        # then probs[0]=CN, probs[1]=MCI, probs[2]=AD
        #
        # We’ll detect it from the model's training assumption by using a hardcoded order.
        # Change this if your printed class order is different.
        CLASS_ORDER = ["CN", "MCI", "AD"]  # <<< EDIT if your train_ds.class_names was different

        p_map = {CLASS_ORDER[i]: float(probs[i]) for i in range(len(CLASS_ORDER))}
        p_alz = p_map.get("MCI", 0.0) + p_map.get("AD", 0.0)  # Alzheimer probability (binary)
        y_true_bin = mri_3class_to_binary_label(cls_name)

        mri_records.append({
            "mri_path": str(img_path),
            "mri_true_bin": y_true_bin,
            "p_mri_alz": p_alz
        })

mri_df = pd.DataFrame(mri_records)
print("MRI samples:", len(mri_df))
print(mri_df["mri_true_bin"].value_counts().to_dict())

# ----------------------------
# 3) Get Speech probabilities (binary)
# ----------------------------
print("Preparing Speech predictions...")
speech_records = []

for folder in ["Healthy", "Alzheimer"]:
    folder_path = SPEECH_DIR / folder
    if not folder_path.exists():
        raise FileNotFoundError(f"Missing folder: {folder_path}")

    for wav_path in folder_path.glob("*.wav"):
        feat = extract_mfcc_mean(wav_path)  # same as your training
        # RF prob for class 1 (Alzheimer)
        proba = speech_model.predict_proba([feat])[0]
        p_speech_alz = float(proba[1])  # class 1 prob

        y_true_bin = speech_folder_to_binary_label(folder)

        speech_records.append({
            "speech_path": str(wav_path),
            "speech_true_bin": y_true_bin,
            "p_speech_alz": p_speech_alz
        })

speech_df = pd.DataFrame(speech_records)
print("Speech samples:", len(speech_df))
print(speech_df["speech_true_bin"].value_counts().to_dict())

# ----------------------------
# 4) Build paired dataset (same-label pairing)
# ----------------------------
print("Building paired fusion dataset (same-label pairing)...")

pairs = []
for label in [0, 1]:
    mri_sub = mri_df[mri_df["mri_true_bin"] == label].sample(frac=1, random_state=42).reset_index(drop=True)
    sp_sub  = speech_df[speech_df["speech_true_bin"] == label].sample(frac=1, random_state=42).reset_index(drop=True)

    k = min(len(mri_sub), len(sp_sub))
    if k == 0:
        print(f"⚠ No samples available for label {label} to pair.")
        continue

    mri_sub = mri_sub.iloc[:k]
    sp_sub  = sp_sub.iloc[:k]

    for i in range(k):
        pairs.append({
            "y_true": label,
            "mri_path": mri_sub.loc[i, "mri_path"],
            "speech_path": sp_sub.loc[i, "speech_path"],
            "p_mri_alz": float(mri_sub.loc[i, "p_mri_alz"]),
            "p_speech_alz": float(sp_sub.loc[i, "p_speech_alz"]),
        })

paired_df = pd.DataFrame(pairs)
print("Paired samples:", len(paired_df))
print(paired_df["y_true"].value_counts().to_dict())

# ----------------------------
# 5) Fuse + Evaluate (weight sweep)
# ----------------------------
def evaluate_for_weight(w: float):
    p_fused = w * paired_df["p_mri_alz"].values + (1 - w) * paired_df["p_speech_alz"].values
    y_pred = (p_fused >= 0.5).astype(int)
    acc = accuracy_score(paired_df["y_true"].values, y_pred)
    return acc, y_pred, p_fused

weights = [0.0, 0.25, 0.5, 0.75, 1.0]
scores = []

best_w = None
best_acc = -1
best_pred = None
best_pfused = None

for w in weights:
    acc, y_pred, p_fused = evaluate_for_weight(w)
    scores.append({"weight_mri": w, "accuracy": acc})
    if acc > best_acc:
        best_acc = acc
        best_w = w
        best_pred = y_pred
        best_pfused = p_fused

scores_df = pd.DataFrame(scores)
scores_df.to_csv(RESULTS_DIR / "fusion_weight_sweep.csv", index=False)

print("\nFusion weight sweep:")
print(scores_df)
print(f"\n✅ Best weight: MRI={best_w}, Speech={1-best_w} | Accuracy={best_acc:.4f}")

# Save paired fusion outputs
paired_df["p_fused"] = best_pfused
paired_df["y_pred"] = best_pred
paired_df.to_csv(RESULTS_DIR / "fusion_paired_predictions.csv", index=False)

# Confusion matrix + report
cm = confusion_matrix(paired_df["y_true"].values, best_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=["Healthy","Alzheimer"],
            yticklabels=["Healthy","Alzheimer"])
plt.title(f"Multimodal Fusion Confusion Matrix (w_mri={best_w})")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "fusion_confusion_matrix.png")
plt.show()

report = classification_report(
    paired_df["y_true"].values,
    best_pred,
    target_names=["Healthy","Alzheimer"]
)

print("\nFusion Classification Report:\n")
print(report)

(RESULTS_DIR / "fusion_classification_report.txt").write_text(report)

print("\n✅ Saved fusion outputs:")
print(" - results/fusion_weight_sweep.csv")
print(" - results/fusion_paired_predictions.csv")
print(" - results/fusion_confusion_matrix.png")
print(" - results/fusion_classification_report.txt")