import os
from typing import Tuple

import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src.utils import display_sample_images, ensure_folder

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "dataset")
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
CLASS_MODE = "binary"
COLOR_MODE = "rgb"


def verify_dataset_structure() -> None:
    required_dirs = [TRAIN_DIR, VAL_DIR, TEST_DIR]
    for directory in required_dirs:
        if not os.path.isdir(directory):
            raise FileNotFoundError(
                f"Missing required dataset directory: {directory}.\n"
                "Place the Kaggle Chest X-Ray Images dataset in the 'dataset' folder with train/val/test splits."
            )


def _create_generators():
    train_gen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=15,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        brightness_range=(0.8, 1.2),
        horizontal_flip=True,
        fill_mode="nearest",
    )
    eval_gen = ImageDataGenerator(rescale=1.0 / 255.0)

    train_generator = train_gen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        color_mode=COLOR_MODE,
        class_mode=CLASS_MODE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )

    val_generator = eval_gen.flow_from_directory(
        VAL_DIR,
        target_size=IMAGE_SIZE,
        color_mode=COLOR_MODE,
        class_mode=CLASS_MODE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    test_generator = eval_gen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        color_mode=COLOR_MODE,
        class_mode=CLASS_MODE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )

    return train_generator, val_generator, test_generator


def get_data_generators():
    verify_dataset_structure()
    return _create_generators()


def print_dataset_counts():
    verify_dataset_structure()
    for split_name, split_dir in [("Train", TRAIN_DIR), ("Validation", VAL_DIR), ("Test", TEST_DIR)]:
        normal_dir = os.path.join(split_dir, "NORMAL")
        pneumonia_dir = os.path.join(split_dir, "PNEUMONIA")
        normal_count = len(os.listdir(normal_dir)) if os.path.isdir(normal_dir) else 0
        pneumonia_count = len(os.listdir(pneumonia_dir)) if os.path.isdir(pneumonia_dir) else 0
        print(f"{split_name}: NORMAL={normal_count}, PNEUMONIA={pneumonia_count}")


def save_sample_images(output_path: str, num_images: int = 4) -> None:
    train_generator, _, _ = get_data_generators()
    images, labels = next(train_generator)
    display_sample_images(images, labels, list(train_generator.class_indices.keys()), output_path, num_images)


def preprocess_image(image: Image.Image) -> np.ndarray:
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image_array = np.asarray(image, dtype=np.float32) / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array
