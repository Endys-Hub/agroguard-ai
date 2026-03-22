import streamlit as st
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

st.title("AgroGuard AI")
st.write("Upload a plant leaf image to detect disease.")

uploaded = st.file_uploader("Upload leaf image")

if uploaded:

    image = Image.open(uploaded)

    st.image(image, caption="Uploaded Image")

    img = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)
    confidence = prediction[0][class_index]

    label = labels[class_index]

    st.write("Prediction:", label)
    st.write("Confidence:", round(confidence * 100, 2), "%")

# Run SreamLit App: streamlit run app/streamlit_app.py