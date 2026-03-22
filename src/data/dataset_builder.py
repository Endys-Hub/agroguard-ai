import os
import shutil
import random

RAW_DIR = "data/raw"
CURATED_DIR = "data/curated_dataset"

# Target structure
TARGET_CLASSES = {
    "tomato": ["healthy", "early_blight", "late_blight"],
    "potato": ["healthy", "early_blight", "late_blight"],
    "pepper": ["healthy", "bacterial_spot"]
}

IMAGES_PER_CLASS = 800


def create_dir(path):
    os.makedirs(path, exist_ok=True)


def copy_images(src_folder, dest_folder, limit):
    images = os.listdir(src_folder)
    random.shuffle(images)

    selected = images[:limit]

    for img in selected:
        src = os.path.join(src_folder, img)
        dst = os.path.join(dest_folder, img)

        shutil.copy(src, dst)


def build_dataset():
    print("Building curated dataset...")

    for crop, diseases in TARGET_CLASSES.items():
        for disease in diseases:

            src_folder = find_source_folder(crop, disease)

            if not src_folder:
                print(f"Skipping {crop} - {disease} (not found)")
                continue

            dest_folder = os.path.join(CURATED_DIR, crop, disease)
            create_dir(dest_folder)

            copy_images(src_folder, dest_folder, IMAGES_PER_CLASS)

            print(f"Done: {crop} - {disease}")


def find_source_folder(crop, disease):
    """
    Improved matching for real dataset names
    """

    crop_aliases = {
    "maize": ["maize", "corn"],
    "tomato": ["tomato"],
    "potato": ["potato"],
    "pepper": ["pepper", "bell"]
    }

    disease_aliases = {
    "healthy": ["healthy"],
    "rust": ["rust"],
    "leaf_blight": ["blight"],  
    "early_blight": ["early_blight"],
    "late_blight": ["late_blight"],
    "bacterial_spot": ["bacterial_spot", "bacterial spot"]
    }

    for root, dirs, _ in os.walk(RAW_DIR):
        for d in dirs:
            name = d.lower()

            if any(c in name for c in crop_aliases[crop]) and \
               any(dz in name for dz in disease_aliases[disease]):

                return os.path.join(root, d)

    return None

if __name__ == "__main__":
    build_dataset()

# Build datasets: python src/data/dataset_builder.py    