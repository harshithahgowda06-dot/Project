from flask import Flask, render_template, request, url_for
import os
import tensorflow as tf
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing import image
import numpy as np
import json

# ---------------- Flask Config ----------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["ALLOWED_EXTENSIONS"] = {"png", "jpg", "jpeg"}

# ---------------- Load Model ----------------
MODEL_PATH = "../models/plant_disease_model.keras"
CLASSES_FILE = "../models/classes.json"

# Load model
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# Load class labels
if os.path.exists(CLASSES_FILE):
    with open(CLASSES_FILE, "r") as f:
        class_indices = json.load(f)
    class_names = {v: k for k, v in class_indices.items()}
else:
    raise FileNotFoundError("⚠️ classes.json not found!")

# ---------------- Helper Functions ----------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in app.config["ALLOWED_EXTENSIONS"]

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(predictions) * 100)
    return predicted_class, confidence

# ---------------- Routes ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", error="No file uploaded")

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", error="No file selected")

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(filepath)

            # Predict
            prediction, confidence = predict_image(filepath)
            file_url = url_for('static', filename='uploads/' + filename)

            return render_template(
                "index.html",
                filename=file_url,
                prediction=prediction,
                confidence=round(confidence, 2)
            )
        else:
            return render_template("index.html", error="File type not allowed")

    return render_template("index.html")

# ---------------- Run App ----------------
if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True)
