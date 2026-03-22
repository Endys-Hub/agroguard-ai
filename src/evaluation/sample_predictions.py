import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
import json

MODEL_PATH = "models/agroguard_model.h5"
LABEL_PATH = "models/class_labels.json"
TEST_DIR = "data/splits/test"

IMG_SIZE = 224


def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(LABEL_PATH) as f:
        class_labels = json.load(f)

    labels = {v: k for k, v in class_labels.items()}
    return model, labels


def preprocess_image(path):
    img = Image.open(path).resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    return np.expand_dims(img_array, axis=0)


def generate_predictions():

    model, labels = load_model()

    os.makedirs("results/sample_predictions", exist_ok=True)

    count = 0

    for class_folder in os.listdir(TEST_DIR):
        class_path = os.path.join(TEST_DIR, class_folder)

        if not os.path.isdir(class_path):
            continue

        images = os.listdir(class_path)

        if len(images) == 0:
            continue

        image_file = images[0]  # pick one sample
        image_path = os.path.join(class_path, image_file)

        img = preprocess_image(image_path)
        prediction = model.predict(img)

        class_index = np.argmax(prediction)
        confidence = prediction[0][class_index]
        predicted_label = labels[class_index]

        # Plot image + prediction
        original = Image.open(image_path)

        plt.imshow(original)
        plt.axis("off")
        plt.title(f"Pred: {predicted_label}\nConf: {confidence:.2f}")

        save_path = f"results/sample_predictions/{class_folder}.png"
        plt.savefig(save_path)
        plt.clf()

        print(f"Saved: {save_path}")

        count += 1
        if count >= 6:  # limit images
            break


if __name__ == "__main__":
    generate_predictions()