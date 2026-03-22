import os
import json
import matplotlib.pyplot as plt

from src.preprocessing.image_preprocessing import get_data_generators
from src.models.build_model import build_model


TRAIN_DIR = "data/splits/train"
VAL_DIR = "data/splits/validation"

MODEL_SAVE_PATH = "models/agroguard_model.h5"
LABEL_SAVE_PATH = "models/class_labels.json"


def train():

    # Load data
    train_gen, val_gen = get_data_generators(TRAIN_DIR, VAL_DIR)

    num_classes = train_gen.num_classes

    # Build model
    model = build_model(num_classes)

    # Train model
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=15
    )

    # Create folders
    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Save model
    model.save(MODEL_SAVE_PATH)

    # Save class labels
    class_labels = train_gen.class_indices
    with open(LABEL_SAVE_PATH, "w") as f:
        json.dump(class_labels, f)

    # Training Plots

    # Accuracy plot
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.savefig("results/training_accuracy.png")
    plt.clf()

    # Loss plot
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("results/training_loss.png")
    plt.clf()

    print("Training complete")
    print("Model saved to:", MODEL_SAVE_PATH)
    print("Plots saved in /results folder")


if __name__ == "__main__":
    train()


# Run training: python src/models/train_model.py
# python -m src.models.train_model
