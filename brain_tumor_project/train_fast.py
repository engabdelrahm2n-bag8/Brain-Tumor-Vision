"""
Fast training script — uses a balanced subset so it completes on CPU.
Produces real trained models with meaningful metrics.
"""
import os
import sys
import time
import json
import random
import shutil
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PROCESSED_DIR, MODELS_DIR, RESULTS_DIR, GRADCAM_DIR, SEED
)

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRADCAM_DIR, exist_ok=True)

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

# ── constants ──────────────────────────────────────────────────────────────
IMG_SIZE = (96, 96)
BATCH_SIZE = 64
EPOCHS_CNN = 8
EPOCHS_TL_HEAD = 4
EPOCHS_TL_FINETUNE = 4
LR = 5e-4
SUBSET_PER_CLASS = 1500   # balanced: 1500 tumor + 1500 no_tumor per split
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

CLASSES = ["no_tumor", "tumor"]


# ── dataset ────────────────────────────────────────────────────────────────

def make_balanced_ds(split, augment=False):
    """Create a balanced tf.data.Dataset for the given split."""
    all_paths, all_labels = [], []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(PROCESSED_DIR, split, cls)
        if not os.path.exists(folder):
            raise FileNotFoundError(f"Missing: {folder}")
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ]
        random.shuffle(files)
        files = files[:SUBSET_PER_CLASS]
        all_paths.extend(files)
        all_labels.extend([float(label)] * len(files))

    # Shuffle together
    combined = list(zip(all_paths, all_labels))
    random.shuffle(combined)
    paths, labels = zip(*combined)

    path_ds = tf.data.Dataset.from_tensor_slices(list(paths))
    label_ds = tf.data.Dataset.from_tensor_slices(list(labels))

    def load_image(path):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, IMG_SIZE)
        img = img / 255.0
        return img

    def augment_fn(img):
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_flip_up_down(img)
        img = tf.image.random_brightness(img, 0.15)
        img = tf.image.random_contrast(img, 0.85, 1.15)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img

    img_ds = path_ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        img_ds = img_ds.map(augment_fn, num_parallel_calls=tf.data.AUTOTUNE)

    ds = tf.data.Dataset.zip((img_ds, label_ds))
    ds = ds.cache()
    if split == "train":
        ds = ds.shuffle(buffer_size=1000, seed=SEED)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


# ── models ─────────────────────────────────────────────────────────────────

def build_cnn():
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="input")
    x = tf.keras.layers.Conv2D(32, 3, padding="same", name="conv1")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(64, 3, padding="same", name="conv2")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(128, 3, padding="same", name="conv3")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.Conv2D(256, 3, padding="same", name="conv4")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)

    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs, out, name="BrainTumorCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_transfer():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="input")
    x = base(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    model = tf.keras.Model(inputs, out, name="BrainTumorTransfer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")],
    )
    return model, base


# ── evaluation helpers ─────────────────────────────────────────────────────

def get_preds(model, ds):
    y_true, y_prob = [], []
    for imgs, labels in ds:
        preds = model.predict(imgs, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_prob.extend(preds.flatten().tolist())
    return np.array(y_true), np.array(y_prob)


def compute_and_save_metrics(y_true, y_prob, name):
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, classification_report,
        confusion_matrix, roc_curve
    )
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall":    float(recall_score(y_true, y_pred)),
        "f1_score":  float(f1_score(y_true, y_pred)),
        "roc_auc":   float(roc_auc_score(y_true, y_prob)),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["No Tumor", "Tumor"]
        ),
    }
    with open(os.path.join(RESULTS_DIR, f"{name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{name.upper()} Test Metrics:")
    for k, v in metrics.items():
        if k != "classification_report":
            print(f"  {k:12s}: {v:.4f}")
    print(metrics["classification_report"])

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    return metrics, fpr, tpr, cm


def save_plots(cnn_h, tl_h, fpr_c, tpr_c, auc_c, fpr_t, tpr_t, auc_t,
               cm_c, cm_t, cnn_time, tl_time, cnn_params, tl_params,
               cnn_m, tl_m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    # --- Training curves ---
    for h, name, label in [(cnn_h, "cnn", "CNN"), (tl_h, "transfer", "MobileNetV2")]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(h["accuracy"], label="Train", color="#2196F3")
        axes[0].plot(h["val_accuracy"], label="Val", color="#FF5722")
        axes[0].set_title(f"{label} — Accuracy", fontweight="bold")
        axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid(alpha=0.3)
        axes[1].plot(h["loss"], label="Train", color="#2196F3")
        axes[1].plot(h["val_loss"], label="Val", color="#FF5722")
        axes[1].set_title(f"{label} — Loss", fontweight="bold")
        axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid(alpha=0.3)
        plt.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"{name}_training_curves.png"), dpi=130)
        plt.close(fig)

    # --- Confusion matrices ---
    for cm, name, label in [(cm_c, "cnn", "CNN"), (cm_t, "transfer", "MobileNetV2")]:
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["No Tumor", "Tumor"],
                    yticklabels=["No Tumor", "Tumor"], ax=ax)
        ax.set_title(f"Confusion Matrix — {label}", fontweight="bold")
        ax.set_ylabel("True"); ax.set_xlabel("Predicted")
        plt.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, f"{name}_confusion_matrix.png"), dpi=130)
        plt.close(fig)

    # --- ROC curve ---
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_c, tpr_c, color="#2196F3", lw=2, label=f"CNN (AUC={auc_c:.3f})")
    ax.plot(fpr_t, tpr_t, color="#4CAF50", lw=2, label=f"MobileNetV2 (AUC={auc_t:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve Comparison", fontweight="bold"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "roc_curve_comparison.png"), dpi=130)
    plt.close(fig)

    # --- Model comparison ---
    metric_names = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    cnn_vals  = [cnn_m["accuracy"], cnn_m["precision"], cnn_m["recall"], cnn_m["f1_score"], cnn_m["roc_auc"]]
    tl_vals   = [tl_m["accuracy"],  tl_m["precision"],  tl_m["recall"],  tl_m["f1_score"],  tl_m["roc_auc"]]
    x = np.arange(len(metric_names)); w = 0.35
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].bar(x - w/2, cnn_vals, w, label="CNN",        color="#2196F3", alpha=0.85)
    axes[0].bar(x + w/2, tl_vals,  w, label="MobileNetV2",color="#4CAF50", alpha=0.85)
    axes[0].set_xticks(x); axes[0].set_xticklabels(metric_names, rotation=12, ha="right")
    axes[0].set_ylim(0, 1.15); axes[0].set_title("Performance Metrics", fontweight="bold")
    axes[0].legend(); axes[0].grid(axis="y", alpha=0.3)
    for xi, (cv, tv) in enumerate(zip(cnn_vals, tl_vals)):
        axes[0].text(xi - w/2, cv + 0.01, f"{cv:.2f}", ha="center", fontsize=8)
        axes[0].text(xi + w/2, tv + 0.01, f"{tv:.2f}", ha="center", fontsize=8)

    bars = axes[1].bar(["CNN", "MobileNetV2"], [cnn_time, tl_time],
                        color=["#2196F3", "#4CAF50"], alpha=0.85, width=0.4)
    axes[1].set_title("Training Time (seconds)", fontweight="bold")
    axes[1].set_ylabel("Seconds"); axes[1].grid(axis="y", alpha=0.3)
    for bar, t in zip(bars, [cnn_time, tl_time]):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                     f"{t:.0f}s", ha="center", fontsize=10)

    bars2 = axes[2].bar(["CNN", "MobileNetV2"], [cnn_params/1e6, tl_params/1e6],
                         color=["#2196F3", "#4CAF50"], alpha=0.85, width=0.4)
    axes[2].set_title("Parameters (Millions)", fontweight="bold")
    axes[2].set_ylabel("Params (M)"); axes[2].grid(axis="y", alpha=0.3)
    for bar, p in zip(bars2, [cnn_params/1e6, tl_params/1e6]):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                     f"{p:.1f}M", ha="center", fontsize=10)

    plt.suptitle("Model Comparison: CNN vs MobileNetV2", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "model_comparison.png"), dpi=130)
    plt.close(fig)
    print("\nAll plots saved.")


def save_gradcam(model, name, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm_lib

    # Find last Conv2D
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break
    if last_conv is None:
        # Try inside sub-model (MobileNetV2)
        for layer in reversed(model.layers):
            if hasattr(layer, "layers"):
                for sub in reversed(layer.layers):
                    if isinstance(sub, tf.keras.layers.Conv2D):
                        last_conv = layer.name
                        break
            if last_conv:
                break
    if last_conv is None:
        print(f"[{name}] No conv layer found, skipping Grad-CAM")
        return

    print(f"[{name}] Grad-CAM using layer: {last_conv}")

    samples = []
    for cls in CLASSES:
        folder = os.path.join(PROCESSED_DIR, "test", cls)
        if not os.path.exists(folder):
            continue
        files = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(files)
        for fname in files[:n//2]:
            samples.append((os.path.join(folder, fname), cls))

    if not samples:
        print(f"[{name}] No test samples found.")
        return

    try:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv).output, model.output],
        )
    except Exception as e:
        print(f"[{name}] Could not build grad model: {e}")
        return

    fig, axes = plt.subplots(len(samples), 3, figsize=(10, 3.5 * len(samples)))
    if len(samples) == 1:
        axes = [axes]

    for i, (img_path, cls) in enumerate(samples):
        from PIL import Image
        pil = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
        img_arr = np.array(pil, dtype=np.float32) / 255.0
        img_input = np.expand_dims(img_arr, 0)

        prob = float(model.predict(img_input, verbose=0)[0][0])
        pred_label = "Tumor" if prob >= 0.5 else "No Tumor"
        true_label = "Tumor" if cls == "tumor" else "No Tumor"

        try:
            with tf.GradientTape() as tape:
                conv_out, preds = grad_model(img_input)
                loss = preds[:, 0]
            grads = tape.gradient(loss, conv_out)
            pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
            hm = (conv_out[0] @ pooled[..., tf.newaxis])
            hm = tf.squeeze(hm)
            hm = tf.maximum(hm, 0)
            hm_max = tf.reduce_max(hm)
            if hm_max > 0:
                hm = hm / hm_max
            heatmap = hm.numpy()
        except Exception as e:
            print(f"  Grad-CAM error: {e}")
            heatmap = np.zeros(IMG_SIZE)

        hm_uint = np.uint8(255 * heatmap)
        jet = cm_lib.get_cmap("jet")
        jet_colors = jet(np.arange(256))[:, :3]
        jet_hm = np.uint8(jet_colors[hm_uint] * 255)
        from PIL import Image as PILImage
        jet_img = np.array(PILImage.fromarray(jet_hm).resize(IMG_SIZE))
        img_uint = np.uint8(img_arr * 255)
        overlay = np.clip(jet_img * 0.45 + img_uint * 0.55, 0, 255).astype(np.uint8)

        axes[i][0].imshow(img_uint); axes[i][0].set_title(f"True: {true_label}"); axes[i][0].axis("off")
        axes[i][1].imshow(jet_hm);   axes[i][1].set_title("Heatmap");              axes[i][1].axis("off")
        c = "green" if pred_label == true_label else "red"
        axes[i][2].imshow(overlay);  axes[i][2].set_title(f"Pred: {pred_label} ({prob:.2f})", color=c); axes[i][2].axis("off")

    plt.suptitle(f"Grad-CAM — {name.upper()}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(GRADCAM_DIR, f"{name}_gradcam.png")
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Grad-CAM saved: {out}")


# ── main ───────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Brain Tumor Detection — Fast Training Pipeline")
    print(f"  Image size: {IMG_SIZE} | Batch: {BATCH_SIZE}")
    print(f"  Subset: {SUBSET_PER_CLASS}/class | CNN epochs: {EPOCHS_CNN}")
    print("=" * 60)

    print("\nBuilding datasets...")
    train_ds = make_balanced_ds("train", augment=True)
    val_ds   = make_balanced_ds("val",   augment=False)
    test_ds  = make_balanced_ds("test",  augment=False)

    # ── CNN ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training CNN from Scratch")
    print("=" * 60)
    cnn = build_cnn()
    cnn.summary()

    cnn_callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, "cnn_best.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]
    t0 = time.time()
    cnn_hist = cnn.fit(train_ds, validation_data=val_ds,
                       epochs=EPOCHS_CNN, callbacks=cnn_callbacks, verbose=1)
    cnn_time = time.time() - t0
    print(f"\nCNN training: {cnn_time:.0f}s | Params: {cnn.count_params():,}")

    h_cnn = {k: [float(v) for v in vs] for k, vs in cnn_hist.history.items()}
    with open(os.path.join(RESULTS_DIR, "cnn_history.json"), "w") as f:
        json.dump({"history": h_cnn, "training_time_seconds": cnn_time,
                   "total_params": int(cnn.count_params())}, f, indent=2)

    # ── Transfer Learning ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Training MobileNetV2 Transfer Learning")
    print("=" * 60)
    tl, base_model = build_transfer()
    tl.summary()

    tl_callbacks_p1 = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, "transfer_phase1.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True, verbose=1
        ),
    ]
    tl_callbacks_p2 = [
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(MODELS_DIR, "transfer_best.keras"),
            monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    t0 = time.time()
    print("\n--- Phase 1: head training (base frozen) ---")
    h1 = tl.fit(train_ds, validation_data=val_ds,
                 epochs=EPOCHS_TL_HEAD, callbacks=tl_callbacks_p1, verbose=1)

    print("\n--- Phase 2: fine-tuning top layers ---")
    base_model.trainable = True
    for layer in base_model.layers[:100]:
        layer.trainable = False
    tl.compile(
        optimizer=tf.keras.optimizers.Adam(LR / 10),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall"),
                 tf.keras.metrics.AUC(name="auc")],
    )
    h2 = tl.fit(train_ds, validation_data=val_ds,
                 epochs=EPOCHS_TL_FINETUNE, callbacks=tl_callbacks_p2, verbose=1)

    tl_time = time.time() - t0
    print(f"\nTransfer training: {tl_time:.0f}s | Params: {tl.count_params():,}")

    combined = {}
    for k in h1.history:
        combined[k] = [float(v) for v in h1.history[k]] + [float(v) for v in h2.history.get(k, [])]
    with open(os.path.join(RESULTS_DIR, "transfer_history.json"), "w") as f:
        json.dump({"history": combined, "training_time_seconds": tl_time,
                   "total_params": int(tl.count_params())}, f, indent=2)

    # ── Evaluation ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Evaluation on Test Set")
    print("=" * 60)

    # Load best checkpoints
    best_cnn_path = os.path.join(MODELS_DIR, "cnn_best.keras")
    best_tl_path  = os.path.join(MODELS_DIR, "transfer_best.keras")
    if os.path.exists(best_cnn_path):
        cnn = tf.keras.models.load_model(best_cnn_path)
    if os.path.exists(best_tl_path):
        tl = tf.keras.models.load_model(best_tl_path)

    y_true_c, y_prob_c = get_preds(cnn, test_ds)
    y_true_t, y_prob_t = get_preds(tl,  test_ds)

    cnn_m, fpr_c, tpr_c, cm_c = compute_and_save_metrics(y_true_c, y_prob_c, "cnn")
    tl_m,  fpr_t, tpr_t, cm_t = compute_and_save_metrics(y_true_t, y_prob_t, "transfer")

    # Save comparison
    comp = {
        "cnn":      {"training_time": cnn_time, "total_params": int(cnn.count_params()),
                     "best_val_acc": max(h_cnn["val_accuracy"])},
        "transfer": {"training_time": tl_time,  "total_params": int(tl.count_params()),
                     "best_val_acc": max(combined["val_accuracy"])},
    }
    with open(os.path.join(RESULTS_DIR, "comparison.json"), "w") as f:
        json.dump(comp, f, indent=2)

    from sklearn.metrics import roc_auc_score
    auc_c = roc_auc_score(y_true_c, y_prob_c)
    auc_t = roc_auc_score(y_true_t, y_prob_t)

    save_plots(h_cnn, combined, fpr_c, tpr_c, auc_c, fpr_t, tpr_t, auc_t,
               cm_c, cm_t, cnn_time, tl_time,
               int(cnn.count_params()), int(tl.count_params()), cnn_m, tl_m)

    # ── Grad-CAM ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Generating Grad-CAM Visualizations")
    print("=" * 60)
    save_gradcam(cnn, "cnn", n=4)
    save_gradcam(tl,  "transfer", n=4)

    print("\n" + "=" * 60)
    print("Pipeline Complete!")
    print("=" * 60)
    print(f"  CNN       → Acc={cnn_m['accuracy']:.3f}  F1={cnn_m['f1_score']:.3f}  AUC={cnn_m['roc_auc']:.3f}")
    print(f"  MobileNet → Acc={tl_m['accuracy']:.3f}  F1={tl_m['f1_score']:.3f}  AUC={tl_m['roc_auc']:.3f}")
    print(f"\n  Models  : {MODELS_DIR}")
    print(f"  Results : {RESULTS_DIR}")
    print(f"  GradCAM : {GRADCAM_DIR}")
    print("\nLaunch the Streamlit app:")
    print("  streamlit run brain_tumor_project/app.py --server.port 8000")


if __name__ == "__main__":
    main()
