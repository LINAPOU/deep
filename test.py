import os
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("accident_model.keras")

class_names = ["Accident", "Non Accident"]


def predict_image(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))

    img_array = tf.keras.utils.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_batch, verbose=0)
    predicted_index = np.argmax(prediction)
    confidence = float(np.max(prediction))

    return class_names[predicted_index], confidence


test_folder = "testimages"

print("\n===== TESTING ALL IMAGES =====\n")

for filename in os.listdir(test_folder):
    if filename.lower().endswith((".jpg", ".jpeg", ".png")):
        path = os.path.join(test_folder, filename)

        pred, conf = predict_image(path)

        print(f"{filename} -> {pred} ({conf*100:.2f}%)")