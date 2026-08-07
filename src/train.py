import os

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.data_preprocessing import get_data_generators, print_dataset_counts
from src.model import build_custom_cnn, compile_model
from src.utils import ensure_folder, plot_history

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "saved_models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_pneumonia_model.h5")
TRAIN_HISTORY_PATH = os.path.join(MODEL_DIR, "training_history")
EPOCHS = 30


def train_model():
    print("Verifying dataset and data generators...")
    print_dataset_counts()
    train_generator, val_generator, _ = get_data_generators()

    print("Building and compiling the model...")
    model = build_custom_cnn(input_shape=(224, 224, 3))
    compile_model(model)
    model.summary()

    ensure_folder(MODEL_DIR)
    ensure_folder(TRAIN_HISTORY_PATH)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(BEST_MODEL_PATH, monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1),
    ]

    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=callbacks,
        verbose=1,
    )

    plot_history(history, TRAIN_HISTORY_PATH)
    final_model_path = os.path.join(MODEL_DIR, "final_pneumonia_model.h5")
    model.save(final_model_path)
    print(f"Trained model saved to: {final_model_path}")
    return model, history


if __name__ == "__main__":
    train_model()
