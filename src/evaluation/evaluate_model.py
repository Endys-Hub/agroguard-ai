import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

from src.preprocessing.image_preprocessing import get_data_generators


MODEL_PATH = "models/agroguard_model.h5"
VAL_DIR = "data/splits/validation"


def evaluate():

    # Load model
    model = tf.keras.models.load_model(MODEL_PATH)

    # Load validation data
    _, val_gen = get_data_generators(VAL_DIR, VAL_DIR)

    # True labels
    y_true = val_gen.classes

    # Predictions
    predictions = model.predict(val_gen)
    y_pred = np.argmax(predictions, axis=1)

    # Class labels
    class_labels = list(val_gen.class_indices.keys())

    # Confusion Matrix

    cm = confusion_matrix(y_true, y_pred)

    os.makedirs("results", exist_ok=True)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d',
                xticklabels=class_labels,
                yticklabels=class_labels)

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    plt.savefig("results/confusion_matrix.png")
    plt.show()

    # Classification Report

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=class_labels))


if __name__ == "__main__":
    evaluate()