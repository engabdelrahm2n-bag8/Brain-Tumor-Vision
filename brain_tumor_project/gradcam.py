import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import tensorflow as tf
from PIL import Image
from config import GRADCAM_DIR, PROCESSED_DIR, MODELS_DIR, IMG_SIZE

os.makedirs(GRADCAM_DIR, exist_ok=True)


def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    for layer in reversed(model.layers):
        if hasattr(layer, "layers"):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return layer.name
    raise ValueError("No Conv2D layer found in model.")


def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, 0]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_gradcam(img_path, heatmap, alpha=0.4):
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    img_array = np.array(img)

    heatmap_resized = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_resized]
    jet_heatmap = np.uint8(jet_heatmap * 255)
    jet_heatmap_img = Image.fromarray(jet_heatmap).resize(IMG_SIZE)
    jet_heatmap_arr = np.array(jet_heatmap_img)

    superimposed = jet_heatmap_arr * alpha + img_array * (1 - alpha)
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return img_array, jet_heatmap_arr, superimposed


def generate_gradcam_for_sample(model, model_name, n_samples=4):
    last_conv = get_last_conv_layer(model)
    print(f"[{model_name}] Using layer: {last_conv}")

    sample_paths = []
    for cls in ("tumor", "no_tumor"):
        folder = os.path.join(PROCESSED_DIR, "test", cls)
        if not os.path.exists(folder):
            continue
        files = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        sample_paths.extend([(p, cls) for p in files[: n_samples // 2]])

    if not sample_paths:
        print("No test images found for Grad-CAM.")
        return

    fig, axes = plt.subplots(len(sample_paths), 3, figsize=(12, 4 * len(sample_paths)))
    if len(sample_paths) == 1:
        axes = [axes]

    for i, (img_path, cls) in enumerate(sample_paths):
        img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
        img_arr = np.array(img, dtype=np.float32) / 255.0
        img_input = np.expand_dims(img_arr, axis=0)

        pred_prob = float(model.predict(img_input, verbose=0)[0][0])
        pred_label = "Tumor" if pred_prob >= 0.5 else "No Tumor"
        true_label = "Tumor" if cls == "tumor" else "No Tumor"

        heatmap = make_gradcam_heatmap(img_input, model, last_conv)
        original, heatmap_img, overlay = overlay_gradcam(img_path, heatmap)

        axes[i][0].imshow(original)
        axes[i][0].set_title(f"Original\nTrue: {true_label}", fontsize=10)
        axes[i][0].axis("off")

        axes[i][1].imshow(heatmap_img)
        axes[i][1].set_title("Grad-CAM Heatmap", fontsize=10)
        axes[i][1].axis("off")

        correct = pred_label == true_label
        color = "green" if correct else "red"
        axes[i][2].imshow(overlay)
        axes[i][2].set_title(
            f"Overlay\nPred: {pred_label} ({pred_prob:.2f})",
            fontsize=10, color=color
        )
        axes[i][2].axis("off")

    plt.suptitle(f"Grad-CAM Visualization — {model_name.upper()}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path = os.path.join(GRADCAM_DIR, f"{model_name}_gradcam.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grad-CAM saved: {out_path}")
    return out_path


def gradcam_on_single_image(model, img_array_normalized, model_name="model"):
    last_conv = get_last_conv_layer(model)
    img_input = np.expand_dims(img_array_normalized, axis=0)
    heatmap = make_gradcam_heatmap(img_input, model, last_conv)

    heatmap_resized = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_resized]
    jet_heatmap = np.uint8(jet_heatmap * 255)
    jet_heatmap_img = Image.fromarray(jet_heatmap).resize(IMG_SIZE)
    jet_heatmap_arr = np.array(jet_heatmap_img)

    img_uint8 = np.uint8(img_array_normalized * 255)
    superimposed = jet_heatmap_arr * 0.4 + img_uint8 * 0.6
    superimposed = np.clip(superimposed, 0, 255).astype(np.uint8)
    return superimposed, heatmap


if __name__ == "__main__":
    for model_name in ("cnn", "transfer"):
        model_path = os.path.join(MODELS_DIR, f"{model_name}_best.keras")
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            generate_gradcam_for_sample(model, model_name)
