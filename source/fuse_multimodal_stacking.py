import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

import librosa
from joblib import load, dump

import tensorflow as tf
from tensorflow import keras

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

# ----------------------------
# Paths
# ----------------------------
DATA_SPEECH_DIR = Path("data/speech")
MRI_MODEL_PATH = Path("models/mri_cnn_model.h5")

# speech model could be calibrated or normal
SPEECH_MODEL_PATH = Path("models/speech_rf_calibrated.joblib")
if not SPEECH_MODEL_PATH.exists():
    SPEECH_MODEL_PATH = Path("models/speech_rf.joblib")

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# ----------------------------
# Helpers
# ----------------------------
def extract_mfcc_mean(file_path, n_mfcc=13):
    y, sr = librosa.load(file_path, sr=None)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfcc.T, axis=0)

def plot_and_save_cm(cm, title, out_path, labels=("Healthy", "Alzheimer")):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()

def plot_and_save_roc(y_true, y_proba, title, out_path):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC={auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.show()
    return auc

# ----------------------------
# 1) Load MRI model + build MRI test dataset
# ----------------------------
print("Loading MRI model...")
mri_model = keras.models.load_model(MRI_MODEL_PATH)

# Your MRI is 3-class in folders: ['AD','CN','MCI'] (seen in your terminal)
# We convert to 2-class:
#   Healthy = CN or MCI
#   Alzheimer = AD
CLASS_ORDER = ["CN", "MCI", "AD"]  # (what you asked about)
FOLDER_CLASS_NAMES = ["AD", "CN", "MCI"]  # actual folder order printed by TF

# Map folder-index -> class-name
# e.g. 0->'AD', 1->'CN', 2->'MCI'
idx_to_name = {i: name for i, name in enumerate(FOLDER_CLASS_NAMES)}

# Binary mapping: Healthy=0, Alzheimer=1
def to_binary_label(class_name: str) -> int:
    return 1 if class_name == "AD" else 0

MRI_DATA_DIR = Path("data/mri/processed_3class")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

mri_test_ds = tf.keras.utils.image_dataset_from_directory(
    MRI_DATA_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Get true labels in folder-index form (0/1/2)
mri_y_folder = np.concatenate([y.numpy() for _, y in mri_test_ds], axis=0)
mri_y_name = np.array([idx_to_name[int(i)] for i in mri_y_folder])
mri_y_bin = np.array([to_binary_label(n) for n in mri_y_name])

# Predict probabilities (3-class softmax) -> use AD probability as Alzheimer prob
mri_proba_3 = mri_model.predict(mri_test_ds, verbose=0)
# Find index of AD in folder order
ad_index = FOLDER_CLASS_NAMES.index("AD")
mri_proba_ad = mri_proba_3[:, ad_index]  # Alzheimer probability

print(f"MRI samples: {len(mri_y_bin)}")
print("MRI label counts (0=Healthy, 1=Alzheimer):", dict(zip(*np.unique(mri_y_bin, return_counts=True))))

# ----------------------------
# 2) Load Speech model + compute speech probabilities from wav folders
# ----------------------------
print("Loading Speech model...")
speech_model = load(SPEECH_MODEL_PATH)

speech_X = []
speech_y = []

print("Extracting speech MFCC features...")
for label_name, label_val in [("Healthy", 0), ("Alzheimer", 1)]:
    folder = DATA_SPEECH_DIR / label_name
    for wav in folder.glob("*.wav"):
        speech_X.append(extract_mfcc_mean(wav))
        speech_y.append(label_val)

speech_X = np.array(speech_X)
speech_y = np.array(speech_y)

# speech probability for Alzheimer class
speech_proba = speech_model.predict_proba(speech_X)[:, 1]

print(f"Speech samples: {len(speech_y)}")
print("Speech label counts:", dict(zip(*np.unique(speech_y, return_counts=True))))

# ----------------------------
# 3) Pair samples (same-label pairing) so fusion is fair
# ----------------------------
print("Building paired fusion dataset (same-label pairing)...")

idx_mri_0 = np.where(mri_y_bin == 0)[0]
idx_mri_1 = np.where(mri_y_bin == 1)[0]
idx_sp_0 = np.where(speech_y == 0)[0]
idx_sp_1 = np.where(speech_y == 1)[0]

n0 = min(len(idx_mri_0), len(idx_sp_0))
n1 = min(len(idx_mri_1), len(idx_sp_1))

np.random.seed(42)
np.random.shuffle(idx_mri_0); np.random.shuffle(idx_sp_0)
np.random.shuffle(idx_mri_1); np.random.shuffle(idx_sp_1)

paired_mri_idx = np.concatenate([idx_mri_0[:n0], idx_mri_1[:n1]])
paired_sp_idx  = np.concatenate([idx_sp_0[:n0],  idx_sp_1[:n1]])
paired_y       = np.array([0]*n0 + [1]*n1)

# Meta-features: [MRI_AD_prob, Speech_AD_prob]
X_meta = np.column_stack([
    mri_proba_ad[paired_mri_idx],
    speech_proba[paired_sp_idx]
])

print(f"Paired samples: {len(paired_y)}")
print("Paired label counts:", dict(zip(*np.unique(paired_y, return_counts=True))))

# Save paired meta-features for Chapter 4 evidence
meta_df = pd.DataFrame(X_meta, columns=["mri_prob_AD", "speech_prob_AD"])
meta_df["label"] = paired_y
meta_df.to_csv(RESULTS_DIR / "fusion_meta_features.csv", index=False)

# ----------------------------
# 4) Train/Test split for stacking
# ----------------------------
X_train_meta, X_test_meta, y_train_meta, y_test_meta = train_test_split(
    X_meta, paired_y, test_size=0.25, random_state=42, stratify=paired_y
)

print("Training stacking meta-classifier (Logistic Regression)...")
meta = LogisticRegression(max_iter=1000)
meta.fit(X_train_meta, y_train_meta)

# Predictions
y_pred = meta.predict(X_test_meta)
y_proba = meta.predict_proba(X_test_meta)[:, 1]  # Alzheimer prob

# ----------------------------
# 5) Reports + Confusion Matrix + ROC
# ----------------------------
report = classification_report(y_test_meta, y_pred, target_names=["Healthy", "Alzheimer"])
print("\nFusion (Stacking) Classification Report:\n")
print(report)

(RESULTS_DIR / "fusion_meta_report.txt").write_text(report)

cm = confusion_matrix(y_test_meta, y_pred)
plot_and_save_cm(
    cm,
    title="Fusion Confusion Matrix (Stacking, 2-class)",
    out_path=RESULTS_DIR / "fusion_meta_confusion_matrix.png"
)

auc = plot_and_save_roc(
    y_test_meta,
    y_proba,
    title="Fusion ROC Curve (Stacking, 2-class)",
    out_path=RESULTS_DIR / "fusion_meta_roc_curve.png"
)

print(f"✅ Fusion ROC AUC: {auc:.3f}")

# ----------------------------
# 6) Save models
# ----------------------------
dump(meta, MODELS_DIR / "fusion_meta.joblib")

print("\n✅ Saved:")
print(" - models/fusion_meta.joblib")
print(" - results/fusion_meta_features.csv")
print(" - results/fusion_meta_report.txt")
print(" - results/fusion_meta_confusion_matrix.png")
print(" - results/fusion_meta_roc_curve.png")
