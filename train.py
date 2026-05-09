import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image


# =========================
#on entraine le modele avec des groupes de 100images 
#de taille de 224*224 
# =========================
batch_size = 100
img_height = 224
img_width = 224


# =========================
# DATASETS (LOCAL PATHS !!!)
# =========================
training_ds = tf.keras.preprocessing.image_dataset_from_directory(
    './dataset/train',
    seed=101,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

testing_ds = tf.keras.preprocessing.image_dataset_from_directory(
    './dataset/test',
    seed=101,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

validation_ds = tf.keras.preprocessing.image_dataset_from_directory(
    './dataset/val',
    seed=101,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

# =========================
# donner les noms des classes accident ou normal 
#TensorFlow attribue automatiquement les labels
# =========================
class_names = training_ds.class_names
print("Classes:", class_names)


# =========================
# OPTIMIZATION
# =========================
AUTOTUNE = tf.data.AUTOTUNE
training_ds = training_ds.cache().prefetch(buffer_size=AUTOTUNE)
validation_ds = validation_ds.cache().prefetch(buffer_size=AUTOTUNE)
testing_ds = testing_ds.cache().prefetch(buffer_size=AUTOTUNE)


# =========================
# MODEL (TRANSFER LEARNING)
# =========================
img_shape = (img_height, img_width, 3)

base_model = tf.keras.applications.MobileNetV2(
    input_shape=img_shape,
    include_top=False,
    weights='imagenet'
)

base_model.trainable = False


model = tf.keras.Sequential([
    layers.Rescaling(1./255),
    base_model,
    layers.Conv2D(32, 3, activation='relu'),
    layers.Conv2D(64, 3, activation='relu'),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
#lache 30% DES DONNES ALEATOIREMENT PR EVITER LOVERFTTING

    layers.Dense(len(class_names), activation='softmax')
])


model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()


# =========================
# TRAINING
# =========================
history = model.fit(
    training_ds,
    validation_data=validation_ds,
    epochs=20
)

model.save("accident_model.keras")
