import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# =========================
# PARAMETERS
# =========================
img_height = 224
img_width = 224
batch_size = 100

# =========================
# LOAD DATASET
# =========================
testing_ds = tf.keras.preprocessing.image_dataset_from_directory(
    './dataset/test',
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=False
)

class_names = testing_ds.class_names

# =========================
# LOAD MODEL 2
# =========================
model = tf.keras.models.load_model("accident_model_cnn.keras")

# =========================
# PREDICTIONS
# =========================
y_true = []
y_pred = []

for images, labels in testing_ds:
    preds = model.predict(images, verbose=0)
    pred_classes = np.argmax(preds, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(pred_classes)

# =========================
# METRICS
# =========================
print("\n=== Classification Report MODEL 2 ===")
print(classification_report(y_true, y_pred, target_names=class_names))

cm = confusion_matrix(y_true, y_pred)
print("\n=== Confusion Matrix MODEL 2 ===")
print(cm)

# =========================
# ACCURACY
# =========================
accuracy = np.mean(np.array(y_true) == np.array(y_pred))
print("\nAccuracy MODEL 2:", round(accuracy, 2))

# =========================
# PLOT CONFUSION MATRIX
# =========================
plt.figure(figsize=(5,4))
plt.imshow(cm)
plt.title("Confusion Matrix - MODEL 2")
plt.colorbar()

plt.xticks(range(len(class_names)), class_names, rotation=45)
plt.yticks(range(len(class_names)), class_names)

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i, j], ha='center', va='center', color='white')

plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()