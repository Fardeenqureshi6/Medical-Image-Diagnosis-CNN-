import json
import os

import numpy as np
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from tensorflow.keras.models import load_model

from src.data_preprocessing import get_data_generators, print_dataset_counts
from src.utils import ensure_folder, plot_confusion_matrix, save_json

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_pneumonia_model.h5")
REPORT_PATH = os.path.join(MODEL_DIR, "evaluation_report.json")
CONF_MATRIX_PATH = os.path.join(MODEL_DIR, "confusion_matrix.png")


def evaluate_model(model_path: str = BEST_MODEL_PATH) -> dict:
    print("Preparing to evaluate on the test dataset...")
    print_dataset_counts()
    _, _, test_generator = get_data_generators()
    model = load_model(model_path)

    print("Predicting on test data...")
    predictions = model.predict(test_generator, verbose=1)
    predicted_labels = (predictions > 0.5).astype("int32").flatten()
    true_labels = test_generator.classes

    accuracy = accuracy_score(true_labels, predicted_labels)
    precision = precision_score(true_labels, predicted_labels, zero_division=0)
    recall = recall_score(true_labels, predicted_labels, zero_division=0)
    f1 = f1_score(true_labels, predicted_labels, zero_division=0)
    roc_auc = roc_auc_score(true_labels, predictions)

    report = classification_report(true_labels, predicted_labels, target_names=list(test_generator.class_indices.keys()), zero_division=0)

    confusion_mat = confusion_matrix(true_labels, predicted_labels)
    ensure_folder(os.path.dirname(CONF_MATRIX_PATH))
    plot_confusion_matrix(true_labels, predicted_labels, list(test_generator.class_indices.keys()), CONF_MATRIX_PATH)

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "classification_report": report,
        "confusion_matrix_path": CONF_MATRIX_PATH,
        "explanation": (
            "Recall (sensitivity) is important for pneumonia detection because it measures "
            "the model's ability to correctly identify positive pneumonia cases. In clinical settings, "
            "missing a pneumonia diagnosis can delay treatment and increase patient risk, so higher recall "
            "helps reduce false negatives."
        ),
    }

    save_json(metrics, REPORT_PATH)
    print(f"Evaluation report saved to: {REPORT_PATH}")
    return metrics


if __name__ == "__main__":
    metrics = evaluate_model()
    print(json.dumps(metrics, indent=2))
