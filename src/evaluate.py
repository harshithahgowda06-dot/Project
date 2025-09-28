import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import json

MODEL_DIR = "../models/best_model/plant_disease_model.keras"
DATA_DIR = "../data/plant_village"
CLASSES_FILE = "../models/classes.json"

def evaluate_model():
    # Load model
    model = tf.keras.models.load_model(MODEL_DIR)

    # Load class labels
    with open(CLASSES_FILE, "r") as f:
        class_indices = json.load(f)
    classes = list(class_indices.keys())

    # Data generator for validation
    datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

    val_gen = datagen.flow_from_directory(
        DATA_DIR,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )

    # Evaluate model
    loss, acc = model.evaluate(val_gen)
    print(f"✅ Validation Accuracy: {acc*100:.2f}%")

    # Optional: confusion matrix
    y_pred = model.predict(val_gen)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = val_gen.classes

    from sklearn.metrics import confusion_matrix, classification_report
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred_classes))
    print("\nClassification Report:\n", classification_report(y_true, y_pred_classes, target_names=classes))

if __name__ == "__main__":
    evaluate_model()
