import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# =========================
#on entraine le modele avec des groupes de 100images 
#de taille de 224*224 
# =========================
img_height = 224
img_width = 224
batch_size = 100


# =========================
# charger la partie train/test/valid du dataset

# attribuer la taille et la batch aaux photos
# =========================
training_ds = tf.keras.preprocessing.image_dataset_from_directory(
    './dataset/train',
    image_size=(img_height, img_width),
    batch_size=batch_size
)

validation_ds = tf.keras.preprocessing.image_dataset_from_directory(
    './dataset/val',
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = training_ds.class_names

# le deuxieme model

model2 = tf.keras.Sequential([
    layers.Rescaling(1./255),

    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),

    layers.Dense(len(class_names), activation='softmax')
])


model2.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model2.summary()




history2 = model2.fit(
    training_ds,
    validation_data=validation_ds,
    epochs=20
)


# =========================
# SAVE MODEL 2
# =========================
model2.save("accident_model_cnn.keras")
print("Model 2 saved!")

