import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path("data/mri/processed_3class")

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "test",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = train_ds.class_names
print("Classes:", class_names)

model = keras.Sequential([
    layers.Rescaling(1./255, input_shape=(128,128,3)),

    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation="relu"),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(3, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=15
)

test_loss, test_acc = model.evaluate(test_ds)
print("\nTest Accuracy:", test_acc)

from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import seaborn as sns

# Collect true labels
y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0)

# Get predictions
y_pred_probs = model.predict(test_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

# ===== ROC Curves (Multi-class: CN, MCI, AD) =====
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, auc
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

Path("results").mkdir(exist_ok=True)

# Ensure y_true is 1D int labels and y_pred_probs is Nx3 probabilities
# y_true already created earlier
# y_pred_probs already created earlier

classes = ["CN", "MCI", "AD"]
n_classes = len(classes)

# Binarize y_true for one-vs-rest ROC
y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))  # shape: (N,3)

plt.figure()
for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{cls} (AUC={roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("MRI ROC Curves (One-vs-Rest)")
plt.legend()
plt.savefig("results/mri_roc_curves.png", dpi=200, bbox_inches="tight")
plt.show()

print("✅ Saved: results/mri_roc_curves.png")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=['CN','MCI','AD'],
            yticklabels=['CN','MCI','AD'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=['CN','MCI','AD']))

model.save("models/mri_cnn_model.h5")

# Plot accuracy
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.legend()
plt.title("Training vs Validation Accuracy")
plt.savefig("results/mri_accuracy_curve.png")
plt.show()

import pandas as pd
from pathlib import Path

Path("results").mkdir(exist_ok=True)

# 1) Save epoch-by-epoch training log
hist_df = pd.DataFrame(history.history)
hist_df.to_csv("results/mri_training_history.csv", index=False)

# 2) Save confusion matrix as CSV (you already compute cm)
cm_df = pd.DataFrame(cm, index=["CN","MCI","AD"], columns=["CN","MCI","AD"])
cm_df.to_csv("results/mri_confusion_matrix.csv")

# 3) Save classification report as CSV
from sklearn.metrics import classification_report
report_dict = classification_report(y_true, y_pred, target_names=["CN","MCI","AD"], output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv("results/mri_classification_report.csv")

print("✅ Saved MRI logs to results/: mri_training_history.csv, mri_confusion_matrix.csv, mri_classification_report.csv")
