import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score




# =========================
# LOAD MODEL
# =========================
model = tf.keras.models.load_model("accident_model.keras")

# =========================
# LOAD DATA
# =========================
img_height = 224
img_width = 224
batch_size = 32

testing_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "./dataset/test",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=False
)

class_names = testing_ds.class_names

# =========================
# PREDICTIONS
# =========================
y_true, y_pred = [], []

for images, labels in testing_ds:
    preds = model.predict(images, verbose=0)
    preds = np.argmax(preds, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(preds)

# =========================
# METRICS TEXT
# =========================
print("\n=== Classification Report ===")
print(classification_report(y_true, y_pred, target_names=class_names))

print("\n=== Confusion Matrix ===")
cm = confusion_matrix(y_true, y_pred)
print(cm)

print("\nAccuracy :", accuracy_score(y_true, y_pred))

# =========================
# CONFUSION MATRIX GRAPH
# =========================
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# =========================
# TEST IMAGES VISUALIZATION
# =========================
plt.figure(figsize=(10,10))

for images, labels in testing_ds.take(1):
    preds = model.predict(images)
    preds = np.argmax(preds, axis=1)

    for i in range(9):
        plt.subplot(3,3,i+1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(f"Pred: {class_names[preds[i]]}")
        plt.axis("off")

plt.show()


