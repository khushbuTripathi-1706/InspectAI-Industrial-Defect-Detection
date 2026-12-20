# ==========================================================
# Student Name: Khushbu Tripathi
# Subject: Deep Learning
# Project Name: InspectAI
# Topic: Industrial Defect Detection Using CNN
# ==========================================================


# ==========================================================
# SECTION: split_dataset.py
# ==========================================================


from pathlib import Path
import shutil
from sklearn.model_selection import train_test_split

# Original dataset location
SOURCE = Path("casting_512x512")

# New dataset location
DESTINATION = Path("dataset")

CATEGORIES = ["def_front", "ok_front"]

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

# Prevent accidental duplicate splitting
if DESTINATION.exists():
    raise SystemExit(
        "Dataset folder already exists. "
        "Check it before running again."
    )

print("InspectAI - Dataset Preparation")
print("-" * 40)

total_train = 0
total_test = 0

for category in CATEGORIES:

    source_folder = SOURCE / category

    images = sorted([
        path for path in source_folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
    ])

    # Split dataset into 80% and 20%
    train_images, test_images = train_test_split(
        images,
        test_size=0.20,
        random_state=42
    )

    # Create destination folders
    train_folder = DESTINATION / "train" / category
    test_folder = DESTINATION / "test" / category

    train_folder.mkdir(parents=True, exist_ok=True)
    test_folder.mkdir(parents=True, exist_ok=True)

    # Copy training images
    for img in train_images:
        shutil.copy2(img, train_folder / img.name)

    # Copy testing images
    for img in test_images:
        shutil.copy2(img, test_folder / img.name)

    total_train += len(train_images)
    total_test += len(test_images)

    print(f"\nCategory: {category}")
    print(f"Total Images: {len(images)}")
    print(f"Training Images: {len(train_images)}")
    print(f"Testing Images: {len(test_images)}")

print("\n" + "-" * 40)
print(f"Total Training Images: {total_train}")
print(f"Total Testing Images: {total_test}")
print("Dataset Splitting Completed Successfully!")


# ==========================================================
# SECTION: explore.py
# ==========================================================


from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import random

# Dataset location
BASE = Path("dataset")

# Create reports folder
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)

CATEGORIES = ["def_front", "ok_front"]
LABELS = ["Defective", "Non-Defective"]

extensions = {".jpg", ".jpeg", ".png", ".bmp"}

random.seed(42)

train_counts = []
test_counts = []

print("InspectAI - Dataset Analysis")
print("-" * 40)

# 1. Count images

for category in CATEGORIES:

    train_images = [
        p for p in (BASE / "train" / category).iterdir()
        if p.suffix.lower() in extensions
    ]

    test_images = [
        p for p in (BASE / "test" / category).iterdir()
        if p.suffix.lower() in extensions
    ]

    train_counts.append(len(train_images))
    test_counts.append(len(test_images))

    print(f"\nCategory: {category}")
    print(f"Training Images: {len(train_images)}")
    print(f"Testing Images: {len(test_images)}")

# 2. Class distribution graph

total_counts = [
    train_counts[i] + test_counts[i]
    for i in range(2)
]

plt.figure(figsize=(7, 5))

bars = plt.bar(
    LABELS,
    total_counts,
    color=["#DC2626", "#16A34A"]
)

plt.bar_label(bars)

plt.title("InspectAI - Class Distribution")
plt.ylabel("Number of Images")
plt.tight_layout()

plt.savefig(
    REPORTS / "class_distribution.png",
    dpi=150
)

plt.close()

# 3. Training and testing distribution

plt.figure(figsize=(7, 5))

plt.pie(
    [sum(train_counts), sum(test_counts)],
    labels=["Training", "Testing"],
    autopct="%1.1f%%",
    colors=["#2563EB", "#14B8A6"],
    startangle=90
)

plt.title("Training and Testing Dataset Split")

plt.savefig(
    REPORTS / "dataset_split.png",
    dpi=150
)

plt.close()

# 4. Display sample images

fig, axes = plt.subplots(
    2, 4, figsize=(12, 6)
)

for row, category in enumerate(CATEGORIES):

    folder = BASE / "train" / category

    images = [
        p for p in folder.iterdir()
        if p.suffix.lower() in extensions
    ]

    samples = random.sample(images, 4)

    for col, path in enumerate(samples):

        img = Image.open(path)

        axes[row, col].imshow(
            img.convert("L"),
            cmap="gray"
        )

        axes[row, col].set_title(
            LABELS[row],
            color="red" if row == 0 else "green"
        )

        axes[row, col].axis("off")

        print(
            f"Image: {path.name}, "
            f"Size: {img.size}"
        )

plt.suptitle(
    "InspectAI - Industrial Casting Samples"
)

plt.tight_layout()

plt.savefig(
    REPORTS / "sample_images.png",
    dpi=150
)

print("\nEDA Completed Successfully!")
print("All graphs saved in reports folder.")

plt.show()

# ==========================================================
# SECTION: train.py
# ==========================================================


import os
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# Create output folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Reproducibility
tf.keras.utils.set_random_seed(42)

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15

# 1. Load training dataset

train_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    label_mode="binary"
)

# 2. Load validation dataset

val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="grayscale",
    label_mode="binary"
)

print("Class Labels:", train_data.class_names)

# Optimize data loading

train_data = train_data.prefetch(tf.data.AUTOTUNE)
val_data = val_data.prefetch(tf.data.AUTOTUNE)

# 3. Build CNN architecture

model = models.Sequential([

    layers.Input(shape=(128, 128, 1)),

    # Normalize pixels
    layers.Rescaling(1./255),

    # Convolution Block 1
    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 2
    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),
    layers.MaxPooling2D((2, 2)),

    # Convolution Block 3
    layers.Conv2D(
        128, (3, 3),
        activation="relu",
        padding="same",
        name="last_conv"
    ),
    layers.MaxPooling2D((2, 2)),

    # Flatten extracted features
    layers.Flatten(),

    # Fully connected layer
    layers.Dense(128, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.3),

    # Binary classification output
    layers.Dense(1, activation="sigmoid")
])

# 4. Compile model

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Save architecture summary

with open("reports/model_summary.txt", "w",
          encoding="utf-8") as f:
    model.summary(
        print_fn=lambda line: f.write(line + "\n")
    )

# 5. Configure callbacks

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "models/inspectai.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=0.000001
    ),

    tf.keras.callbacks.CSVLogger(
        "reports/training_history.csv"
    )
]

# 6. Train CNN

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# 7. Load best saved model

model = tf.keras.models.load_model(
    "models/inspectai.keras"
)

# 8. Validation results

val_loss, val_accuracy = model.evaluate(val_data)

print("\n--- Validation Results ---")
print(f"Validation Accuracy: {val_accuracy * 100:.2f}%")
print(f"Validation Loss: {val_loss:.4f}")

# 9. Generate accuracy graph

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    marker="o",
    label="Validation Accuracy"
)

plt.title("InspectAI - CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/accuracy.png", dpi=150)
plt.close()

# 10. Generate loss graph

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.title("InspectAI - CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/loss.png", dpi=150)
plt.close()

print("\nCNN Training Completed Successfully!")
print("Best model saved in models/inspectai.keras")
print("Training reports saved in reports folder")

# ==========================================================
# SECTION: evaluate.py
# ==========================================================


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

os.makedirs("reports", exist_ok=True)

# 1. Load trained CNN model

model = tf.keras.models.load_model(
    "models/inspectai.keras"
)

# 2. Load independent testing dataset

test_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(128, 128),
    batch_size=32,
    color_mode="grayscale",
    label_mode="binary",
    shuffle=False
)

print("Class Labels:", test_data.class_names)

# 3. Evaluate model

test_loss, test_accuracy = model.evaluate(test_data)

# 4. Generate predictions

y_true = np.concatenate([
    labels.numpy()
    for images, labels in test_data
]).astype(int).ravel()

y_prob = model.predict(test_data).ravel()

y_pred = (y_prob >= 0.5).astype(int)

# 5. Calculate performance metrics
# Class 0 represents defective products

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, pos_label=0,
    zero_division=0
)

recall = recall_score(
    y_true, y_pred, pos_label=0,
    zero_division=0
)

f1 = f1_score(
    y_true, y_pred, pos_label=0,
    zero_division=0
)

print("\n--- InspectAI Test Results ---")

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")
print(f"Defect Precision: {precision * 100:.2f}%")
print(f"Defect Recall: {recall * 100:.2f}%")
print(f"Defect F1 Score: {f1 * 100:.2f}%")

# 6. Classification report

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["Defective", "Non-Defective"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

# 7. Confusion matrix

cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Defective", "Non-Defective"],
    yticklabels=["Defective", "Non-Defective"]
)

plt.title("InspectAI - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=150
)

plt.close()

# 8. ROC Curve
# Convert defective products into positive class

defect_true = (y_true == 0).astype(int)
defect_prob = 1 - y_prob

fpr, tpr, thresholds = roc_curve(
    defect_true, defect_prob
)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7, 5))

plt.plot(
    fpr, tpr,
    label=f"CNN (AUC = {roc_auc:.3f})"
)

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("InspectAI - ROC Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/roc_curve.png",
    dpi=150
)

plt.close()

# 9. Identify missed defective products

missed_defects = cm[0, 1]
correct_defects = cm[0, 0]

print(f"\nROC AUC: {roc_auc:.4f}")
print(f"Correctly Detected Defects: {correct_defects}")
print(f"Missed Defective Products: {missed_defects}")

# 10. Save evaluation report

with open(
    "reports/evaluation_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("InspectAI - Model Evaluation\n\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Loss: {test_loss:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")
    f.write(f"ROC AUC: {roc_auc:.4f}\n")
    f.write(f"Missed Defects: {missed_defects}\n\n")
    f.write(report)

print("\nModel Evaluation Completed Successfully!")
print("Evaluation reports saved in reports folder.")

# ==========================================================
# SECTION: optimize.py
# ==========================================================


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

# Load existing trained CNN
model = tf.keras.models.load_model(
    "models/inspectai.keras"
)

# Recreate original validation dataset
val_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(128, 128),
    batch_size=32,
    color_mode="grayscale",
    label_mode="binary"
)

# Collect predictions and labels together
y_true = []
y_prob = []

for images, labels in val_data:

    probabilities = model(
        images, training=False
    ).numpy().ravel()

    y_true.extend(labels.numpy().ravel())
    y_prob.extend(probabilities)

y_true = np.array(y_true).astype(int)
y_prob = np.array(y_prob)

# Test different classification thresholds
results = []

for threshold in np.linspace(0.01, 0.99, 99):

    y_pred = (y_prob >= threshold).astype(int)

    results.append({
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "defect_precision": precision_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),
        "defect_recall": recall_score(
            y_true, y_pred,
            pos_label=0,
            zero_division=0
        ),
        "good_product_recall": recall_score(
            y_true, y_pred,
            pos_label=1,
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred,
            average="macro",
            zero_division=0
        )
    })

df = pd.DataFrame(results)

# Select threshold using balanced accuracy
best = df.loc[df["balanced_accuracy"].idxmax()]

best_threshold = float(best["threshold"])

# Compare with default threshold
baseline = df.iloc[
    (df["threshold"] - 0.5).abs().argmin()
]

print("\n--- Original Validation Performance ---")
print(baseline.to_string())

print("\n--- Optimized Validation Performance ---")
print(best.to_string())

print(f"\nBest Threshold: {best_threshold:.2f}")

# Save threshold configuration
with open("models/threshold.json", "w") as f:
    json.dump(
        {"threshold": best_threshold},
        f,
        indent=4
    )

# Save complete threshold analysis
df.to_csv(
    "reports/threshold_analysis.csv",
    index=False
)

# Generate optimization graph
plt.figure(figsize=(10, 6))

plt.plot(
    df["threshold"],
    df["accuracy"],
    label="Accuracy"
)

plt.plot(
    df["threshold"],
    df["defect_recall"],
    label="Defect Recall"
)

plt.plot(
    df["threshold"],
    df["good_product_recall"],
    label="Good Product Recall"
)

plt.plot(
    df["threshold"],
    df["balanced_accuracy"],
    label="Balanced Accuracy"
)

plt.axvline(
    best_threshold,
    color="black",
    linestyle="--",
    label=f"Best Threshold: {best_threshold:.2f}"
)

plt.title("InspectAI - Threshold Optimization")
plt.xlabel("Classification Threshold")
plt.ylabel("Performance Score")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/threshold_optimization.png",
    dpi=150
)

plt.close()

print("\nThreshold Optimization Completed!")
print("Original CNN model preserved.")

# ==========================================================
# SECTION: evaluate_optimized.py
# ==========================================================


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Load trained CNN
model = tf.keras.models.load_model(
    "models/inspectai.keras"
)

# Load optimized threshold
with open("models/threshold.json", "r") as f:
    threshold = json.load(f)["threshold"]

# Load independent test dataset
test_data = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(128, 128),
    batch_size=32,
    color_mode="grayscale",
    label_mode="binary",
    shuffle=False
)

# Generate predictions
y_true = []
y_prob = []

for images, labels in test_data:
    predictions = model(
        images, training=False
    ).numpy().ravel()

    y_true.extend(labels.numpy().ravel())
    y_prob.extend(predictions)

y_true = np.array(y_true).astype(int)
y_prob = np.array(y_prob)

# Original and optimized predictions
original = (y_prob >= 0.5).astype(int)
optimized = (y_prob >= threshold).astype(int)

original_accuracy = accuracy_score(
    y_true, original
)

optimized_accuracy = accuracy_score(
    y_true, optimized
)

balanced = balanced_accuracy_score(
    y_true, optimized
)

macro_f1 = f1_score(
    y_true, optimized, average="macro"
)

print("\n--- InspectAI Optimized Results ---")

print(f"Original Threshold: 0.50")
print(f"Optimized Threshold: {threshold:.2f}")

print(f"Original Accuracy: {original_accuracy * 100:.2f}%")
print(f"Optimized Accuracy: {optimized_accuracy * 100:.2f}%")
print(f"Balanced Accuracy: {balanced * 100:.2f}%")
print(f"Macro F1 Score: {macro_f1 * 100:.2f}%")

# Classification report
report = classification_report(
    y_true,
    optimized,
    labels=[0, 1],
    target_names=["Defective", "Non-Defective"],
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Confusion matrix
cm = confusion_matrix(
    y_true, optimized, labels=[0, 1]
)

print(f"Correctly Detected Defects: {cm[0, 0]}")
print(f"Missed Defects: {cm[0, 1]}")
print(f"Incorrectly Rejected Good Products: {cm[1, 0]}")
print(f"Correctly Approved Products: {cm[1, 1]}")

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Defective", "Non-Defective"],
    yticklabels=["Defective", "Non-Defective"]
)

plt.title("InspectAI - Optimized Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    "reports/optimized_confusion_matrix.png",
    dpi=150
)

plt.close()

# Accuracy comparison
plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["Original CNN", "Optimized CNN"],
    [original_accuracy * 100,
     optimized_accuracy * 100],
    color=["#64748B", "#16A34A"]
)

plt.bar_label(bars, fmt="%.2f%%")
plt.ylim(0, 110)
plt.ylabel("Test Accuracy (%)")
plt.title("CNN Performance Comparison")
plt.tight_layout()

plt.savefig(
    "reports/performance_comparison.png",
    dpi=150
)

plt.close()

# Save final report
with open(
    "reports/optimized_evaluation.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("InspectAI - Optimized Evaluation\n\n")
    f.write(f"Threshold: {threshold:.2f}\n")
    f.write(f"Original Accuracy: {original_accuracy * 100:.2f}%\n")
    f.write(f"Optimized Accuracy: {optimized_accuracy * 100:.2f}%\n")
    f.write(f"Balanced Accuracy: {balanced * 100:.2f}%\n")
    f.write(f"Macro F1: {macro_f1 * 100:.2f}%\n\n")
    f.write(f"Confusion Matrix:\n{cm}\n\n")
    f.write(report)

print("\nOptimized Evaluation Completed Successfully!")

# ==========================================================
# SECTION: gradcam.py
# ==========================================================


import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import cv2
import json
from pathlib import Path
from PIL import Image

# Load trained model
model = tf.keras.models.load_model(
    "models/inspectai.keras"
)

# Load optimized threshold
with open("models/threshold.json", "r") as f:
    threshold = json.load(f)["threshold"]

# Create Grad-CAM model
grad_model = tf.keras.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer("last_conv").output,
        model.outputs[0]
    ]
)

def generate_gradcam(image_array):

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            image_array, training=False
        )

        # Explain the predicted class
        if float(predictions[0, 0]) >= threshold:
            score = predictions[:, 0]
        else:
            score = 1 - predictions[:, 0]

    gradients = tape.gradient(
        score, conv_outputs
    )

    weights = tf.reduce_mean(
        gradients, axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * weights,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()


def inspect_image(image_path):

    original = Image.open(image_path).convert("L")

    resized = original.resize(
        (128, 128),
        Image.Resampling.BILINEAR
    )

    image_array = np.array(
        resized, dtype=np.float32
    )

    image_array = image_array.reshape(
        1, 128, 128, 1
    )

    probability = float(
        model.predict(
            image_array, verbose=0
        )[0][0]
    )

    if probability >= threshold:
        prediction = "Non-Defective"
    else:
        prediction = "Defective"

    heatmap = generate_gradcam(image_array)

    original_array = np.array(original)

    height, width = original_array.shape

    heatmap = cv2.resize(
        heatmap, (width, height)
    )

    heatmap = np.uint8(255 * heatmap)

    colored_heatmap = cv2.applyColorMap(
        heatmap, cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    original_rgb = cv2.cvtColor(
        original_array,
        cv2.COLOR_GRAY2RGB
    )

    overlay = cv2.addWeighted(
        original_rgb, 0.6,
        colored_heatmap, 0.4,
        0
    )

    return original_rgb, overlay, prediction, probability


if __name__ == "__main__":

    categories = ["def_front", "ok_front"]

    fig, axes = plt.subplots(
        2, 2, figsize=(10, 9)
    )

    for row, category in enumerate(categories):

        folder = Path("dataset/test") / category

        image_path = sorted(
            folder.glob("*.jpeg")
        )[0]

        original, overlay, prediction, prob = (
            inspect_image(image_path)
        )

        actual = (
            "Defective"
            if category == "def_front"
            else "Non-Defective"
        )

        axes[row, 0].imshow(original)

        axes[row, 0].set_title(
            f"Actual: {actual}"
        )

        axes[row, 1].imshow(overlay)

        axes[row, 1].set_title(
            f"Grad-CAM: {prediction}"
        )

        axes[row, 0].axis("off")
        axes[row, 1].axis("off")

        print(f"\nImage: {image_path.name}")
        print(f"Actual: {actual}")
        print(f"Predicted: {prediction}")
        print(f"Non-defective score: {prob:.4f}")

    plt.suptitle(
        "InspectAI - Explainable Industrial Inspection"
    )

    plt.tight_layout()

    plt.savefig(
        "reports/gradcam_results.png",
        dpi=150
    )

    print("\nGrad-CAM Completed Successfully!")

    plt.show()
