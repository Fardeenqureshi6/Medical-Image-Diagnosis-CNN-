import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import Model
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from src.data_preprocessing import IMAGE_SIZE, preprocess_image
from src.utils import ensure_folder

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_pneumonia_model.h5")
GRADCAM_DIR = os.path.join(MODEL_DIR, "gradcam_outputs")


def load_trained_model(model_path: str = BEST_MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Train the model first using python src/train.py"
        )
    return load_model(model_path)


def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        class_channel = preds[:, 0]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def save_and_display_gradcam(img_source, heatmap, cam_path: str, alpha: float = 0.4):
    ensure_folder(os.path.dirname(cam_path))
    if isinstance(img_source, (str, os.PathLike)):
        img = Image.open(img_source).convert("RGB")
    else:
        img = img_source

    img = img.resize(IMAGE_SIZE)
    img = np.array(img)

    heatmap = np.uint8(255 * heatmap)
    jet = plt.cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    jet_heatmap = image.array_to_img(jet_heatmap)
    jet_heatmap = jet_heatmap.resize((img.shape[1], img.shape[0]))
    jet_heatmap = np.array(jet_heatmap)

    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = np.uint8(superimposed_img / np.max(superimposed_img) * 255)

    plt.figure(figsize=(8, 8))
    plt.imshow(superimposed_img)
    plt.axis("off")
    plt.savefig(cam_path, bbox_inches="tight")
    plt.close()
    return cam_path


def generate_gradcam_outputs(img_source, output_prefix: str = "gradcam") -> dict:
    model = load_trained_model()
    last_conv_layer_name = "conv2d_3"

    if isinstance(img_source, (str, os.PathLike)):
        img = Image.open(img_source).convert("RGB")
    else:
        img = Image.open(img_source).convert("RGB")

    preprocessed = preprocess_image(img)
    preds = model.predict(preprocessed)
    confidence = float(preds[0, 0])
    predicted_class = "PNEUMONIA" if confidence > 0.5 else "NORMAL"

    heatmap = make_gradcam_heatmap(preprocessed, model, last_conv_layer_name)
    original_path = os.path.join(GRADCAM_DIR, f"{output_prefix}_original.png")
    heatmap_path = os.path.join(GRADCAM_DIR, f"{output_prefix}_heatmap.png")
    superimposed_path = os.path.join(GRADCAM_DIR, f"{output_prefix}_superimposed.png")

    ensure_folder(GRADCAM_DIR)
    img.resize(IMAGE_SIZE).save(original_path)
    plt.imsave(heatmap_path, heatmap, cmap="jet")
    save_and_display_gradcam(img, heatmap, superimposed_path)

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "original_image": original_path,
        "heatmap": heatmap_path,
        "superimposed": superimposed_path,
    }


if __name__ == "__main__":
    test_image = os.path.join(os.path.dirname(__file__), "../dataset/test/NORMAL/IM-0001-0001.jpeg")
    if os.path.exists(test_image):
        outputs = generate_gradcam_outputs(test_image, output_prefix="example")
        print(outputs)
    else:
        print("Place a sample X-ray at dataset/test/NORMAL/IM-0001-0001.jpeg to generate Grad-CAM output.")
