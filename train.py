# =============================================================================
# AI-Generated Image Detector (Real vs. Fake) - CSDS4208 Deep Learning
# Problem : decide whether an image is a REAL photo or FAKE (made by AI)
# Dataset : CIFAKE sample (data/train, data/val, data/test -> REAL / FAKE)
# Run     : python train.py
# =============================================================================

# Step 1: Import Libraries
import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

tf.keras.utils.set_random_seed(42)  # same results every run

IMG_SIZE = 32
BATCH_SIZE = 64
EPOCHS = 50
CLASS_NAMES = ["REAL", "FAKE"]      # REAL = 0, FAKE = 1


# Step 2: Load the Dataset and Normalize (pixel values 0-255 -> 0-1)
# Training images are also flipped left/right at random (data augmentation)
train_datagen = ImageDataGenerator(rescale=1.0 / 255, horizontal_flip=True)
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

train_data = train_datagen.flow_from_directory(
    "data/train", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode="binary", classes=CLASS_NAMES, seed=42)
val_data = test_datagen.flow_from_directory(
    "data/val", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode="binary", classes=CLASS_NAMES, shuffle=False)
test_data = test_datagen.flow_from_directory(
    "data/test", target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
    class_mode="binary", classes=CLASS_NAMES, shuffle=False)


# Step 3: Build the CNN Model
model = models.Sequential()
model.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)))

model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu"))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.2))

model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu"))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.3))

model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu"))
model.add(layers.BatchNormalization())
model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu", name="last_conv"))

model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dense(128, activation="relu"))
model.add(layers.Dropout(0.4))
model.add(layers.Dense(1, activation="sigmoid"))  # probability that the image is FAKE

model.summary()


# Step 4: Compile the Model
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])


# Step 5: Train the Model (stop early when validation loss stops improving)
callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6),
]
history = model.fit(train_data, validation_data=val_data, epochs=EPOCHS, callbacks=callbacks)


# Step 6: Evaluate the Model on the Test Set
test_loss, test_acc = model.evaluate(test_data, verbose=2)
print("Test accuracy:", test_acc)

y_true = test_data.classes
y_pred = (model.predict(test_data).ravel() >= 0.5).astype(int)
cnn_results = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Precision": precision_score(y_true, y_pred),
    "Recall": recall_score(y_true, y_pred),
    "F1": f1_score(y_true, y_pred),
}
cm = confusion_matrix(y_true, y_pred)


# Step 7: Baseline - a simple Dense network (no convolutions), same data
baseline = models.Sequential()
baseline.add(layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)))
baseline.add(layers.Flatten())
baseline.add(layers.Dense(128, activation="relu"))
baseline.add(layers.Dropout(0.2))
baseline.add(layers.Dense(1, activation="sigmoid"))
baseline.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
baseline.fit(train_data, validation_data=val_data, epochs=EPOCHS,
             callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
                        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6)])

y_pred_base = (baseline.predict(test_data).ravel() >= 0.5).astype(int)
baseline_results = {
    "Accuracy": accuracy_score(y_true, y_pred_base),
    "Precision": precision_score(y_true, y_pred_base),
    "Recall": recall_score(y_true, y_pred_base),
    "F1": f1_score(y_true, y_pred_base),
}

print("\n===== Test Set Comparison =====")
print(f"{'Model':<25}{'Accuracy':>10}{'Precision':>11}{'Recall':>9}{'F1':>8}")
for name, r in [("CNN", cnn_results), ("Dense baseline", baseline_results)]:
    print(f"{name:<25}{r['Accuracy']:>10.4f}{r['Precision']:>11.4f}{r['Recall']:>9.4f}{r['F1']:>8.4f}")
print("Confusion matrix (rows = actual REAL/FAKE, columns = predicted):\n", cm)


# Step 8: Plot Training History and Confusion Matrix
plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy")
plt.grid(alpha=0.3)
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("artifacts/training_curves.png", dpi=150)
plt.close()

ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(cmap="Blues", colorbar=False, values_format="d")
plt.title("Confusion matrix (test set)")
plt.tight_layout()
plt.savefig("artifacts/confusion_matrix.png", dpi=150)
plt.close()


# Step 9: Save the Model and the Results (used by app.py)
model.save("artifacts/fake_detector.keras")
with open("artifacts/metrics.json", "w") as f:
    json.dump({"test": {"CNN (Deep Learning)": cnn_results,
                        "Dense Network (Baseline)": baseline_results},
               "epochs_trained": len(history.history["loss"])}, f, indent=2)
print("Model and results saved in artifacts/")
