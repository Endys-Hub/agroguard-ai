import os
import shutil
import random

DATASET_DIR = "data/curated_dataset"
SPLIT_DIR = "data/splits"

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def create_dir(path):
    os.makedirs(path, exist_ok=True)


def split_images(images):

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    return (
        images[:train_end],
        images[train_end:val_end],
        images[val_end:]
    )


def copy_files(files, src_dir, dest_dir):
    for f in files:
        shutil.copy(
            os.path.join(src_dir, f),
            os.path.join(dest_dir, f)
        )


def split_dataset():

    print("Splitting dataset...")

    for crop in os.listdir(DATASET_DIR):
        crop_path = os.path.join(DATASET_DIR, crop)

        for disease in os.listdir(crop_path):
            class_path = os.path.join(crop_path, disease)

            images = os.listdir(class_path)

            train, val, test = split_images(images)

            for split_name, split_files in zip(
                ["train", "validation", "test"],
                [train, val, test]
            ):

                dest_dir = os.path.join(
                    SPLIT_DIR,
                    split_name,
                    crop + "_" + disease
                )

                create_dir(dest_dir)

                copy_files(split_files, class_path, dest_dir)

            print(f"Split done: {crop} - {disease}")


if __name__ == "__main__":
    split_dataset()

# Split dataset: python src/data/data_splitter.py    