import os
import time
import json
import numpy as np
import tensorflow as tf
from config import MODELS_DIR, RESULTS_DIR, EPOCHS
from data_generator import make_dataset
from cnn_model import build_cnn
from transfer_model import build_transfer_model, unfreeze_top_layers

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def get_callbacks(model_name):
    checkpoint_path = os.path.join(MODELS_DIR, f"{model_name}_best.keras")
    return [
        tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path, monitor="val_accuracy",
            save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, verbose=1
        ),
    ]


def train_cnn(train_ds, val_ds):
    print("\n" + "=" * 60)
    print("Training CNN from Scratch")
    print("=" * 60)
    model = build_cnn()
    model.summary()

    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=get_callbacks("cnn"),
        verbose=1,
    )
    elapsed = time.time() - t0

    best_path = os.path.join(MODELS_DIR, "cnn_best.keras")
    if os.path.exists(best_path):
        model = tf.keras.models.load_model(best_path)

    result = {
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "training_time_seconds": elapsed,
        "total_params": int(model.count_params()),
    }
    with open(os.path.join(RESULTS_DIR, "cnn_history.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nCNN training time: {elapsed:.1f}s | Params: {model.count_params():,}")
    return model, history, elapsed


def train_transfer(train_ds, val_ds):
    print("\n" + "=" * 60)
    print("Training Transfer Learning Model (MobileNetV2)")
    print("=" * 60)
    model, base_model = build_transfer_model()
    model.summary()

    t0 = time.time()

    print("\n--- Phase 1: Training head layers ---")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=max(EPOCHS // 2, 5),
        callbacks=get_callbacks("transfer_phase1"),
        verbose=1,
    )

    print("\n--- Phase 2: Fine-tuning top layers ---")
    model = unfreeze_top_layers(model, base_model, fine_tune_at=100)
    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=get_callbacks("transfer"),
        verbose=1,
    )

    elapsed = time.time() - t0

    best_path = os.path.join(MODELS_DIR, "transfer_best.keras")
    if os.path.exists(best_path):
        model = tf.keras.models.load_model(best_path)

    combined_history = {}
    for k in history1.history:
        combined_history[k] = history1.history[k] + history2.history.get(k, [])

    result = {
        "history": {k: [float(v) for v in vals] for k, vals in combined_history.items()},
        "training_time_seconds": elapsed,
        "total_params": int(model.count_params()),
    }
    with open(os.path.join(RESULTS_DIR, "transfer_history.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nTransfer training time: {elapsed:.1f}s | Params: {model.count_params():,}")
    return model, combined_history, elapsed


def run_training():
    print("Loading datasets...")
    train_ds = make_dataset("train", augment=True)
    val_ds = make_dataset("val", augment=False)

    cnn_model, cnn_history, cnn_time = train_cnn(train_ds, val_ds)
    transfer_model, transfer_history, transfer_time = train_transfer(train_ds, val_ds)

    comparison = {
        "cnn": {
            "training_time": cnn_time,
            "total_params": int(cnn_model.count_params()),
            "best_val_acc": max(cnn_history.history["val_accuracy"]),
        },
        "transfer": {
            "training_time": transfer_time,
            "total_params": int(transfer_model.count_params()),
            "best_val_acc": max(transfer_history["val_accuracy"]),
        },
    }
    with open(os.path.join(RESULTS_DIR, "comparison.json"), "w") as f:
        json.dump(comparison, f, indent=2)

    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    for name, info in comparison.items():
        print(f"\n{name.upper()}")
        print(f"  Training Time : {info['training_time']:.1f}s")
        print(f"  Parameters    : {info['total_params']:,}")
        print(f"  Best Val Acc  : {info['best_val_acc']:.4f}")

    return cnn_model, transfer_model


if __name__ == "__main__":
    run_training()
