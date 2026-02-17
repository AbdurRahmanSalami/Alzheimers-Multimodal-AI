import numpy as np
import librosa
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

import seaborn as sns
import matplotlib.pyplot as plt

from joblib import dump
import pandas as pd


# =========================
# Paths
# =========================
DATA_DIR = Path("data/speech")   # expects: data/speech/Healthy/*.wav and data/speech/Alzheimer/*.wav
Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)


# =========================
# Feature extraction
# =========================
def extract_features(file_path: Path):
    y, sr = librosa.load(file_path, sr=None)  # keep original sample rate
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)  # (13,)


# =========================
# Load dataset
# =========================
X, y = [], []

print("Extracting features...")

class_folders = [("Healthy", 0), ("Alzheimer", 1)]

for folder_name, label in class_folders:
    folder_path = DATA_DIR / folder_name
    if not folder_path.exists():
        raise FileNotFoundError(f"Missing folder: {folder_path} (check your path)")

    wav_files = list(folder_path.glob("*.wav"))
    if len(wav_files) == 0:
        raise FileNotFoundError(f"No .wav files found in: {folder_path}")

    for file in wav_files:
        feats = extract_features(file)
        X.append(feats)
        y.append(label)

X = np.array(X)
y = np.array(y)

print(f"✅ Loaded {len(X)} samples")
print(f"Healthy: {np.sum(y==0)} | Alzheimer: {np.sum(y==1)}")


# =========================
# Split + Train
# =========================
print("Splitting dataset...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # keeps class balance in train/test
)

print("Training Random Forest...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# ===== ROC Curve (Speech - Binary) =====
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
from pathlib import Path

Path("results").mkdir(exist_ok=True)

# Probability of positive class (Alzheimer = 1)
y_score = model.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_score)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"Speech RF (AUC={roc_auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Speech ROC Curve")
plt.legend()
plt.savefig("results/speech_roc_curve.png", dpi=200, bbox_inches="tight")
plt.show()

print("✅ Saved: results/speech_roc_curve.png")

# =========================
# Evaluation
# =========================
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Healthy", "Alzheimer"]))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt="d",
    xticklabels=["Healthy", "Alzheimer"],
    yticklabels=["Healthy", "Alzheimer"]
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Speech Confusion Matrix")
plt.tight_layout()
plt.savefig("results/speech_confusion_matrix.png")
plt.show()


# =========================
# Save model + features
# =========================
dump(model, "models/speech_rf.joblib")   # ✅ FIXED (was rf)

df = pd.DataFrame(X, columns=[f"mfcc_{i+1}" for i in range(X.shape[1])])
df["label"] = y
df.to_csv("results/speech_features.csv", index=False)

print("✅ Saved model -> models/speech_rf.joblib")
print("✅ Saved features -> results/speech_features.csv")