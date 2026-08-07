import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def ensure_folder(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data, output_path: str) -> None:
    ensure_folder(os.path.dirname(output_path))
    with open(output_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=4)


def plot_history(history, output_dir: str) -> None:
    ensure_folder(output_dir)
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, acc, label="Train Accuracy")
    plt.plot(epochs, val_acc, label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "accuracy_plot.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_dir, "loss_plot.png"), bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, output_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    ensure_folder(os.path.dirname(output_path))
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def display_sample_images(image_batch, label_batch, class_names, output_path: str, num_images: int = 4) -> None:
    ensure_folder(os.path.dirname(output_path))
    plt.figure(figsize=(12, 8))
    for i in range(min(num_images, len(image_batch))):
        ax = plt.subplot(2, 2, i + 1)
        image = image_batch[i].astype("float32")
        plt.imshow(image)
        plt.title(f"{class_names[int(label_batch[i])]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
