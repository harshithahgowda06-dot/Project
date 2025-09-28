import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
import os
import json
import pathlib

# ---------------- Paths ----------------
DATA_DIR = "../data/plant_village"   # path to dataset
MODEL_PATH = "../models/plant_disease_model.keras"  # save single file model
CLASSES_FILE = "../models/classes.json"

# Ensure models folder exists
pathlib.Path("../models").mkdir(parents=True, exist_ok=True)

# --------------- Train Function ----------------
def train_model():
    # Image data generator with validation split
    datagen = ImageDataGenerator(rescale=1.0/255, validation_split=0.2)

    train_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        subset="training"
    )

    val_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        subset="validation"
    )

    # Save class labels
    with open(CLASSES_FILE, "w") as f:
        json.dump(train_gen.class_indices, f)

    # Base model
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )
    base_model.trainable = False  # freeze base

    # Build model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(train_gen.class_indices), activation="softmax")
    ])

    model.compile(optimizer="adam",
                  loss="categorical_crossentropy",
                  metrics=["accuracy"])

    # Train
    model.fit(train_gen, validation_data=val_gen, epochs=5)

    # Save as .keras file
    model.save(MODEL_PATH)
    print(f"✅ Training finished. Model saved at: {MODEL_PATH}")

# --------------- Run Training ----------------
if __name__ == "__main__":
    train_model()
