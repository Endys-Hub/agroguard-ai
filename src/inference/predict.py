import tensorflow as tf
import numpy as np
from PIL import Image
import json

MODEL_PATH = "models/agroguard_model.h5"
LABEL_PATH = "models/class_labels.json"

IMG_SIZE = 224

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH) as f:
    class_labels = json.load(f)

labels = {v: k for k, v in class_labels.items()}


def predict(image_path):

    img = Image.open(image_path).resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)
    confidence = prediction[0][class_index]

    label = labels[class_index]

    return label, confidence


if __name__ == "__main__":

    image = "sample_leaf.jpg"

    label, confidence = predict(image)

    print("Prediction:", label)
    print("Confidence:", confidence)

    # Test Run: python src/inference/predict.py